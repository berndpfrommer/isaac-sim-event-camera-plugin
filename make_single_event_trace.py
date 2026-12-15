"""
single_cam.py
=============
Render a white square rotating counterclockwise against black. It completes one
revolution in five simulation seconds. Keyframes at ``render_hz`` are warped
``--warp``×, converted to DVS events, and written to ``--dir``:

    env0_ep0.h5        DVS events (groups DVS/cam0; x,y,t,p)
    rgb_stereo.mp4     synthesised RGB, cam0
    events.mp4         the DVS events, cam0

The whole DVS pipeline is the four ``dvs.*`` calls below — everything else is just
stepping the sim and writing videos.
"""

import argparse
import math
import os

parser = argparse.ArgumentParser(
    description="dvs_gen quickstart: sim -> warp -> events -> video"
)
parser.add_argument(
    "--render_hz", type=float, default=125, help="keyframe render rate (= sim dt)"
)
parser.add_argument(
    "--warp", type=int, default=8, help="warp multiplier K (events at render_hz*K)"
)
parser.add_argument(
    "--keyframes",
    type=int,
    default=None,
    help="number of keyframes to simulate (default: five seconds at render_hz)",
)
parser.add_argument("--dir", type=str, default="/tmp/dvs_quickstart")
parser.add_argument(
    "--margin",
    type=int,
    nargs="+",
    default=[0],
    help="over-render this many pixels per side then crop them off "
    "(1 value = all sides; 4 values = left right top bottom)",
)
parser.add_argument(
    "--event_source",
    default=None,
    choices=["ldr", "hdr"],
    help="OVERRIDE the config's camera event_source. Default: follow the config "
    "(set DVSCameraCfg.event_source='hdr' to run the whole pipeline on the "
    "linear HDR buffer; RGB video tone-mapped for display).",
)

parser.add_argument(
    "--fast_threshold",
    type=int,
    default=20,
    help="FAST corner intensity threshold",
)
parser.add_argument(
    "--corner_radius",
    type=float,
    default=6.0,
    help="px; a projected cuboid corner counts as detectable / trackable if a FAST "
    "keypoint / the LK-tracked point lies within this distance of it",
)

from isaaclab.app import AppLauncher

import torch

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not math.isfinite(args.render_hz) or args.render_hz <= 0:
    parser.error("--render_hz must be positive and finite")
if args.warp <= 0:
    parser.error("--warp must be positive")
if args.keyframes is not None and args.keyframes <= 0:
    parser.error("--keyframes must be positive")
if args.keyframes is None:
    args.keyframes = math.ceil(5.0 * args.render_hz)
# Open the Kit viewport window unless the user picked a visualizer / --headless.
if not getattr(args, "headless", False) and not getattr(args, "visualizer", None):
    args.visualizer = ["kit"]
app_launcher = AppLauncher(args, enable_cameras=True)
simulation_app = app_launcher.app

import cv2
import h5py
import numpy as np
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
import isaaclab.sim as sim_utils
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

from dvs_gen.dvs import DVSNoiseCfg
from dvs_gen.env import DVSEnvCfg
from dvs_gen.sensors import DVSCamera, parse_margin
from dvs_gen.io import H264Writer

K = args.warp  # warp multiplier
DT_KEY = 1.0 / args.render_hz
DT_FINE = DT_KEY / K
OUT_HZ = args.render_hz * K  # effective event rate (for video fps)
PLAYBACK_HZ = max(1, int(round(OUT_HZ / 20)))
ROTATION_PERIOD_S = 5.0


def _rot_from_quat(q):
    """(x, y, z, w) -> 3x3 rotation matrix (Isaac Lab 3.x quaternion order)."""
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _rot_from_rotvec(v):
    """Rodrigues: axis * angle -> 3x3 rotation matrix."""
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


class CuboidProjector:
    """Projects the 4 corners of the (rigid, freely spinning) cuboid nearest cam0 into its image.

    ``capture()`` snapshots the object and camera poses at a keyframe; ``corners``
    then gives the projected corners ``t`` seconds later, assuming the object keeps
    its position and angular velocity over the gap (no gravity / damping here).
    Pixels are in the cropped output image (the over-render margin is removed).
    """

    def __init__(self, cam, shape, size, margin):
        self.cam, self.shape = cam, shape
        self.K = cam.data.intrinsic_matrices[0].cpu().numpy().astype(np.float64)
        self.K[0, 2] -= margin[0]  # cx -= left margin
        self.K[1, 2] -= margin[2]  # cy -= top margin
        half = 0.5 * np.asarray(size, np.float64)
        self.local = (
            np.array(
                [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
            )
            * half
        )

    def capture(self):
        d, c = self.shape.data, self.cam.data
        n = lambda t: t[0].cpu().numpy().astype(np.float64)
        return dict(
            pos=n(d.root_pos_w),
            R=_rot_from_quat(n(d.root_quat_w)),
            omega=n(d.root_ang_vel_w),
            cam_pos=n(c.pos_w),
            cam_R=_rot_from_quat(n(c.quat_w_ros)),  # camera -> world, z forward
        )

    def corners(self, pose, t):
        """``(ids, pts)``: corner indices (0-7, stable over time) and (N, 2) sub-pixel
        pixel coords of the 4 cuboid corners closest to the camera at +t s (the near
        face; those in front of the camera only)."""
        R = _rot_from_rotvec(pose["omega"] * t) @ pose["R"]
        world = pose["pos"] + self.local @ R.T
        cam = (world - pose["cam_pos"]) @ pose["cam_R"]  # = R_cw @ (p - c)
        ids = np.argsort(np.linalg.norm(cam, axis=1))[:4]
        ids = ids[cam[ids, 2] > 1e-6]
        uvw = cam[ids] @ self.K.T
        return ids, (uvw[:, :2] / uvw[:, 2:3]).astype(np.float32)


PATH_LEN = 200  # frames of trail drawn behind each corner


def advance_paths(paths, ids, pts):
    """Append this frame's corner positions to ``paths`` (id -> list of (x, y));
    ids that are no longer visible are dropped."""
    live = {int(i) for i in ids}
    for i in [k for k in paths if k not in live]:
        del paths[i]
    for i, pt in zip(ids, pts):
        path = paths.setdefault(int(i), [])
        path.append((float(pt[0]), float(pt[1])))
        del path[:-PATH_LEN]


class CornerVerifier:
    """Checks that the projected cuboid corners are detectable and trackable.

    The projected corners are the ground-truth (sub-pixel) feature locations; they
    are what gets drawn. FAST + pyramidal LK only *verify* them, per corner and frame:

    * detectable: a FAST keypoint lies within ``radius`` px of the projected corner;
    * trackable: LK started at the corner's projection in the previous frame lands
      within ``radius`` px of its projection in this frame (and passes a
      forward-backward round-trip check).

    A corner is ``ok`` if it is detectable and (when it was visible in the previous
    frame) trackable. ``summary()`` reports the statistics over the whole run.
    """

    LK_PARAMS = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    MAX_FB_ERR = 0.5  # px; max forward-backward LK round-trip error

    def __init__(self, fast_threshold=20, radius=6.0):
        self.fast = cv2.FastFeatureDetector_create(
            threshold=fast_threshold, nonmaxSuppression=False
        )
        self.radius = radius
        self.prev_gray = None
        self.prev = {}  # id -> projected (x, y) in the previous frame (inside image)
        self.paths = {}  # id -> list of (x, y)
        # Per processed frame: (ids, pts, ok), so other videos can replay the overlay
        # (see ``replay_tracks``).
        self.history = []
        self.n_seen = self.n_detected = self.n_tested = self.n_tracked = 0
        self.det_err, self.trk_err = [], []  # px, projected corner vs FAST / LK

    @staticmethod
    def _dists(a, b):
        """(len(a), len(b)) pairwise distances."""
        return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)

    def update(self, bgr, ids, pts):
        """Verify the projected corners (``ids`` (N,), ``pts`` (N, 2)) on ``bgr``
        (uint8 HxWx3) and return the image with the corners drawn."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        ids = np.asarray(ids, np.int64)
        pts = np.asarray(pts, np.float32).reshape(-1, 2)
        inside = (
            (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        )

        detected = np.zeros(len(ids), bool)
        kps = self.fast.detect(gray, None) if len(ids) else None
        if kps:
            d = self._dists(pts, np.array([kp.pt for kp in kps], np.float32)).min(1)
            detected = inside & (d <= self.radius)
            self.det_err += d[detected].tolist()

        has_prev = np.array([int(i) in self.prev for i in ids], bool)
        tracked = np.zeros(len(ids), bool)
        if self.prev_gray is not None and has_prev.any():
            p0 = np.array(
                [self.prev[int(i)] for i in ids[has_prev]], np.float32
            ).reshape(-1, 1, 2)
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, p0, None, **self.LK_PARAMS
            )
            # Forward-backward check: a good track returns to where it started.
            back, st_b, _ = cv2.calcOpticalFlowPyrLK(
                gray, self.prev_gray, nxt, None, **self.LK_PARAMS
            )
            fb_err = np.linalg.norm((back - p0).reshape(-1, 2), axis=1)
            err = np.linalg.norm(nxt.reshape(-1, 2) - pts[has_prev], axis=1)
            good = (
                (st.reshape(-1) == 1)
                & (st_b.reshape(-1) == 1)
                & (fb_err < self.MAX_FB_ERR)
                & (err <= self.radius)
            )
            tracked[has_prev] = good
            self.trk_err += err[good].tolist()

        ok = inside & detected & (tracked | ~has_prev)
        self.n_seen += int(inside.sum())
        self.n_detected += int(detected.sum())
        self.n_tested += int(has_prev.sum())
        self.n_tracked += int(tracked.sum())

        self.prev_gray = gray
        self.prev = {int(i): tuple(p) for i, p in zip(ids[inside], pts[inside])}
        self.history.append((ids, pts, ok))
        advance_paths(self.paths, ids, pts)
        return draw_tracks(bgr, ids, self.paths, ok)

    def replay_tracks(self):
        """Yield ``(ids, paths, ok)`` per processed frame, as drawn into the RGB video."""
        paths = {}
        for ids, pts, ok in self.history:
            advance_paths(paths, ids, pts)
            yield ids, paths, ok

    def summary(self):
        def stat(e):
            return f"mean {np.mean(e):.2f} px, max {np.max(e):.2f} px" if e else "n/a"

        return (
            f"corner check over {len(self.history)} frames: "
            f"detectable {self.n_detected}/{self.n_seen}, "
            f"trackable {self.n_tracked}/{self.n_tested}\n"
            f"  FAST offset from projection: {stat(self.det_err)}\n"
            f"  LK   offset from projection: {stat(self.trk_err)}"
        )


def draw_tracks(bgr, ids, paths, ok):
    """Draw the projected corners onto a copy of ``bgr``: trail, dot (filled if the
    corner was verified, ring otherwise) and ID. Sub-pixel positions are kept by
    drawing with ``cv2``'s fixed-point ``shift``."""
    S = 4
    q = lambda v: int(round(float(v) * (1 << S)))
    out = np.ascontiguousarray(bgr).copy()
    for i, good in zip(ids, ok):
        path = np.array(paths[int(i)], np.float64)
        hue = int(i * 47) % 180  # spread neighbouring IDs apart
        color = tuple(
            int(c)
            for c in cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[
                0, 0
            ]
        )
        trail = np.round(path * (1 << S)).astype(np.int32)
        cv2.polylines(
            out, [trail.reshape(-1, 1, 2)], False, color, 1, cv2.LINE_AA, shift=S
        )
        x, y = path[-1]
        cv2.circle(
            out, (q(x), q(y)), 3 << S, color, -1 if good else 1, cv2.LINE_AA, shift=S
        )
        cv2.putText(
            out,
            str(int(i)),
            (int(round(x)) + 4, int(round(y)) - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
            cv2.LINE_AA,
        )
    return out


def shape_size(cfg):
    return cfg.scene.DroppedObject.spawn.size


def configure_rotating_shape(cfg):
    """Replace only the shape spawner to use another rigid geometric primitive."""
    cfg.scene.cam0.offset.pos = (0.0, -0.7, 1.8)
    cfg.scene.cam0.offset.rot = (2**-0.5, 0.0, 0.0, 2**-0.5)
    cfg.scene.cam0.offset.convention = "opengl"
    shape_spawn = sim_utils.CuboidCfg(
        size=(0.6, 0.001, 0.6),
        rigid_props=PhysxRigidBodyCfg(disable_gravity=True, angular_damping=0.0),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.4),
        # Emissive-only (no diffuse/specular response): RTX samples the dome light
        # stochastically, which shows up as speckle on a lit surface.
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.0, 0.0, 0.0),
            emissive_color=(0.8, 0.8, 0.8),
            roughness=1.0,
            metallic=0.0,
        ),
    )
    cfg.scene.DroppedObject = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/DroppedObject",
        spawn=shape_spawn,
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.8, 1.8),
            # The camera looks along +Y, so -Y is counterclockwise in its image.
            ang_vel=(0.0, -2.0 * math.pi / ROTATION_PERIOD_S, 0.0),
        ),
    )
    cfg.scene.dome_light = AssetBaseCfg(
        prim_path="/World/BackgroundDomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=1000.0, visible_in_primary_ray=False),
    )
    cfg.events.randomize_background = None
    cfg.events.drop_object = None
    cfg.terminations.object_dropped = None


def render_event_video(
    h5_path,
    out_path,
    cams=("cam0",),
    H=480,
    W=640,
    fps=50,
    sample_hz=None,
    win=None,
    tracker=None,
    t_start=None,
):
    """render events(red = ON, blue = OFF) -> mp4.

    ``tracker`` (a ``CornerVerifier`` that processed the RGB frames) = overlay its
    projected corners on cam0's pane, frame k matching RGB frame k.

    ``sample_hz`` = frame sampling rate in SIM time (default: same as ``fps`` =
    real-time playback); ``fps`` = playback rate of the mp4. Passing the RGB
    video's sampling/playback rates yields an event video frame-for-frame in
    sync with it. ``win`` = accumulation window (default: one sample period).

    ``t_start`` = time of RGB frame 0 (default: one sample period before the first
    event, since the first frame only initialises the event reference). Video frame
    k shows the events stamped at frame k, i.e. the change from frame k-1 to k, so
    it lines up with the pose of RGB frame k. The window ends half a sample period
    after frame k's time, so float rounding of timestamps can't shift an event into
    the neighbouring frame.
    """
    sample_hz = fps if sample_hz is None else sample_hz
    win = 1.0 / sample_hz if win is None else win
    with h5py.File(h5_path, "r") as f:
        data = {
            c: (
                f[f"DVS/{c}"]["x"][:],
                f[f"DVS/{c}"]["y"][:],
                f[f"DVS/{c}"]["t"][:].astype(np.float64),
                f[f"DVS/{c}"]["p"][:],
            )
            for c in cams
            if f"DVS/{c}" in f
        }
    tmin = min(d[2].min() for d in data.values())
    tmax = max(d[2].max() for d in data.values())
    print("found events in range: {} - {}".format(tmin, tmax))
    vw = H264Writer(out_path, W * len(data), H, fps)
    tracks = tracker.replay_tracks() if tracker is not None else iter(())
    t_start = tmin - 1.0 / sample_hz if t_start is None else t_start
    n_frames = (
        len(tracker.history)
        if tracker is not None
        else int(round((tmax - t_start) * sample_hz)) + 1
    )
    half = 0.5 / sample_hz
    for k in range(n_frames):
        tk = t_start + k / sample_hz
        panes = []
        for c in data:
            x, y, t, p = data[c]
            m = (t > tk + half - win) & (t <= tk + half)
            img = np.full((H, W, 3), 255, np.uint8)
            img[y[m][p[m] > 0], x[m][p[m] > 0]] = (255, 0, 0)  # ON  -> red
            img[y[m][p[m] <= 0], x[m][p[m] <= 0]] = (0, 0, 255)  # OFF -> blue
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            if c == "cam0":
                tr = next(tracks, None)
                if tr is not None:
                    img = draw_tracks(img, *tr)
            panes.append(img)
        vw.write(np.concatenate(panes, axis=1))
    vw.release()


def main():
    os.makedirs(args.dir, exist_ok=True)

    # 1. Build the single-camera env, retuned to the keyframe rate.
    cfg = DVSEnvCfg()
    configure_rotating_shape(cfg)
    cfg.scene.num_envs = 1
    cfg.sim.device = args.device
    cfg.sim.dt = DT_KEY
    cfg.sim.render_interval = 1
    # Keep the rendered primitive in sync with its physics transform.
    cfg.sim.use_fabric = False
    # Account for the prime step and avoid auto-reset at the last keyframe.
    cfg.episode_length_s = (args.keyframes + 2) * DT_KEY
    # Over-render `margin` pixels per side; they get cropped off so the saved
    # RGB/events are artifact-free at the borders (principal point is shifted so
    # the cropped W0xH0 view matches the calibration exactly).
    margin = parse_margin(args.margin)
    L, R, T, Bm = margin
    W0, H0 = cfg.scene.cam0.width, cfg.scene.cam0.height
    for f in ("cam0",):
        c = getattr(cfg.scene, f)
        c.update_period = DT_KEY
        c.width = W0 + L + R
        c.height = H0 + T + Bm
    cfg.events.reinit_dvs.params["margin"] = margin
    # config-driven: DVSCameraCfg(event_source='hdr') auto-requests rgb_hdr and
    # from_scene picks it up. --event_source overrides the config.
    if args.event_source is not None:
        for f in ("cam0",):
            getattr(cfg.scene, f).event_source = args.event_source
    if any(
        getattr(getattr(cfg.scene, f), "event_source", "ldr") == "hdr"
        for f in ("cam0",)
    ):
        for f in ("cam0",):
            c = getattr(cfg.scene, f)
            if "rgb_hdr" not in c.data_types:
                c.data_types = list(c.data_types) + ["rgb_hdr"]
    # DVSCamera.from_scene builds a DVSNoiseModel for every camera whose cfg has a
    # `noise` set. LDR intensities span ~[0, 255]; HDR is linear radiance ~[0, 1+].
    for f in ("cam0",):
        c = getattr(cfg.scene, f)
        c.noise = DVSNoiseCfg(
            intensity_scale=255.0 if getattr(c, "event_source", "ldr") == "ldr" else 1.0
        )
    env = ManagerBasedRLEnv(cfg=cfg)

    # 2. One object bundles the stereo cameras + event processors + recorder.
    dvs = DVSCamera.from_scene(
        env.scene,
        [
            "cam0",
        ],
        out_dir=args.dir,
        margin=margin,
    )

    # Stereo RGB video writer: cam0 (20x slow-mo to be watchable).
    W, H = W0, H0  # cropped (output) size
    vw_rgb = H264Writer(os.path.join(args.dir, "rgb_stereo.mp4"), W, H, PLAYBACK_HZ)

    # Tracker state persists across frame_cb() calls.
    tracker = CornerVerifier(args.fast_threshold, args.corner_radius)
    projector = None  # needs the env reset (camera pose, intrinsics); built below
    pose_prev = None  # object/camera pose at the keyframe starting the current gap

    def frame_cb(i, frames):
        panes = [
            dvs.display_u8(frames[c][0]) for c in ("cam0",)
        ]  # tone-maps HDR for display
        bgr = cv2.cvtColor(np.concatenate(panes, axis=1), cv2.COLOR_RGB2BGR)
        ids, pts = projector.corners(pose_prev, i * DT_FINE)
        vw_rgb.write(tracker.update(bgr, ids, pts))

    actions = torch.zeros((env.num_envs, 0), device=env.device)
    env.reset()
    env.scene["cam0"].set_world_poses_from_view(
        eyes=torch.tensor([[0.0, -0.7, 1.8]], device=env.device),
        targets=torch.tensor([[0.0, 0.8, 1.8]], device=env.device),
    )
    shape = env.scene["DroppedObject"]
    shape.write_root_velocity_to_sim(shape.data.default_root_state[:, 7:13].clone())
    # Headless Kit may otherwise skip its app loop, leaving RTX frames stale.
    if getattr(args, "headless", False):
        for _ in range(3):
            simulation_app.update()
    env.step(actions)  # prime step
    if getattr(args, "headless", False):
        simulation_app.update()
    prev = dvs.snapshot()
    projector = CuboidProjector(env.scene["cam0"], shape, shape_size(cfg), margin)
    pose_prev = projector.capture()
    t_prev = float(env.common_step_counter * env.step_dt)
    t_first = t_prev  # time of RGB frame 0 (the event reference frame)

    # 3. Main loop: step -> warp the gap -> emit events (all in warp_and_process).
    for _ in range(args.keyframes):
        _, _, terminated, truncated, _ = env.step(actions)
        if getattr(args, "headless", False):
            simulation_app.update()
        cur = dvs.snapshot()
        if bool(torch.logical_or(terminated, truncated).any()):
            # Never warp across an automatic reset.
            print(
                "[quickstart] episode ended — stopping recording",
                flush=True,
            )
            break
        pose_cur = projector.capture()
        dvs.warp_and_process(prev, cur, K, t_prev, DT_FINE, frame_cb=frame_cb)
        prev, pose_prev = cur, pose_cur
        t_prev = float(env.common_step_counter * env.step_dt)

    # 4. Flush this (env, episode) to HDF5.
    print("[quickstart] flushing episode to HDF5")
    dvs.flush(env_id=0, episode_idx=0)
    vw_rgb.release()

    h5_path = os.path.join(args.dir, "env0_ep0.h5")
    # Same sampling (one frame per fine frame) and playback rate as the RGB video,
    # so rgb_stereo.mp4 and events_stereo.mp4 run frame-for-frame in sync.
    render_event_video(
        h5_path,
        os.path.join(args.dir, "events.mp4"),
        H=H,
        W=W,
        fps=PLAYBACK_HZ,
        sample_hz=OUT_HZ,
        tracker=tracker,
        t_start=t_first,
    )
    print(tracker.summary(), flush=True)
    print(
        f"[quickstart] done -> {args.dir}\n"
        f"  events : {h5_path}  (groups DVS/cam0)\n"
        f"  rgb    : rgb_stereo.mp4     (cam0)\n"
        f"  events : events.mp4         (cam0)",
        flush=True,
    )
    env.close()
    os._exit(0)


if __name__ == "__main__":
    main()
