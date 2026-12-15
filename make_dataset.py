"""
make_dataset.py
===============
Generate a corner-detection dataset from a flat cuboid rotating counterclockwise
against black (one revolution in five simulation seconds). Keyframes at
``render_hz`` are warped ``--warp``x and converted to DVS events. The projected
cuboid corners (ground truth) are time-stamped on the same fine-frame clock as the
events, so trajectory and events are synchronised.

The image is partitioned into 20x20 patches. A *positive* sample is a patch that a
tracked corner passes through (the corner enters the patch and crosses its central
10x10 region before leaving it); the *negative* samples belonging to it are patches
that no corner touched during the same time window. Events are stored in patch
coordinates (0..19). Everything is written to ``--out``::

    /<shape>/                         e.g. "cuboid"; attrs describe the dataset
        sample_000000/                one positive sample + its negatives
            positive/   x y t p       events in the patch (x, y in 0..19)
                trajectory/ t xy      corner path through the patch, patch coords
            negatives/
                neg_000/ x y t p      events in a corner-free patch
                ...
        sample_000001/ ...

Sampling procedure (see ``SampleBuilder``): whenever a corner enters a patch, that
patch becomes a tentative positive and 5*K random corner-free patches become
tentative negatives; all of them record events until the corner leaves the patch
(or the simulation ends). A tentative positive that never reached the inner 10x10
region is discarded. Otherwise it is kept together with up to K of the tentative
negatives that no corner entered in the meantime.
"""

import argparse
import math
import os

parser = argparse.ArgumentParser(
    description="dvs_gen: sim -> warp -> events -> patch-based corner dataset (HDF5)"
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
parser.add_argument(
    "--out", type=str, default="/tmp/dvs_dataset/dataset.h5", help="output HDF5 file"
)
parser.add_argument(
    "--seed", type=int, default=0, help="seed for the random choice of negative patches"
)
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
    "linear HDR buffer).",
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

import h5py
import numpy as np
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
import isaaclab.sim as sim_utils
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

from dvs_gen.dvs import DVSNoiseCfg
from dvs_gen.env import DVSEnvCfg
from dvs_gen.sensors import DVSCamera, parse_margin

K = args.warp  # warp multiplier
DT_KEY = 1.0 / args.render_hz
DT_FINE = DT_KEY / K
OUT_HZ = args.render_hz * K  # effective event rate
ROTATION_PERIOD_S = 5.0

SHAPE_NAME = "cuboid"  # top-level HDF5 group; one per object shape
PATCH_SIZE = 20  # px; the image is partitioned into PATCH_SIZE x PATCH_SIZE patches
INNER_SIZE = 10  # px; central region a corner must cross for a positive sample
K_NEGATIVES = 10  # negatives kept per positive
N_CANDIDATES = 5 * K_NEGATIVES  # tentative negatives recorded per tentative positive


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


def path_hits_box(pts, lo, hi):
    """True if the polyline through ``pts`` (M, 2) touches the box ``[lo, hi]^2``.

    Points are checked directly and each segment with the slab method, so a corner
    stepping across the box between two frames still counts."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if ((pts >= lo) & (pts <= hi)).all(axis=1).any():
        return True
    if len(pts) < 2:
        return False
    a, d = pts[:-1], pts[1:] - pts[:-1]
    t_in, t_out = np.zeros(len(a)), np.ones(len(a))
    ok = np.ones(len(a), bool)
    for ax in range(2):
        par = d[:, ax] == 0  # parallel to this slab: inside it or never
        ok &= ~par | ((a[:, ax] >= lo) & (a[:, ax] <= hi))
        step = np.where(par, 1.0, d[:, ax])
        t1, t2 = (lo - a[:, ax]) / step, (hi - a[:, ax]) / step
        t_in = np.where(par, t_in, np.maximum(t_in, np.minimum(t1, t2)))
        t_out = np.where(par, t_out, np.minimum(t_out, np.maximum(t1, t2)))
    return bool((ok & (t_in <= t_out)).any())


def _stack_events(chunks):
    """``[(t, x, y, p), ...]`` per-frame chunks -> dict of flat arrays."""
    if not chunks:
        chunks = [
            (0.0, np.zeros(0, np.uint8), np.zeros(0, np.uint8), np.zeros(0, np.int8))
        ]
    return dict(
        x=np.concatenate([c[1] for c in chunks]).astype(np.uint8),
        y=np.concatenate([c[2] for c in chunks]).astype(np.uint8),
        t=np.concatenate([np.full(len(c[1]), c[0]) for c in chunks]).astype(np.float64),
        p=np.concatenate([c[3] for c in chunks]).astype(np.int8),
    )


class _Tentative:
    """One tentative positive sample plus its tentative negatives."""

    def __init__(self, corner_id, patch, t_start, negatives):
        self.corner_id = corner_id
        self.patch = patch  # (col, row) of the positive patch
        self.t_start = self.t_end = t_start
        self.traj_t = []  # time of each trajectory point
        self.traj_xy = []  # corner position relative to the patch origin
        self.pos_ev = []  # per-frame (t, x, y, p) chunks, patch coordinates
        # candidate negatives that no corner has entered yet: patch -> chunks
        self.neg_ev = {q: [] for q in negatives}


class SampleBuilder:
    """Turns a stream of fine frames (corner positions + events) into samples.

    Call :meth:`update` once per fine frame, in time order, then :meth:`finish`.
    A sample covers the frames from the one where the corner enters the patch to
    the last one where it is still inside, so events and trajectory share exactly
    the same time stamps. Corners already inside a patch on the very first frame
    did not *enter* it and start no sample.

    Corner positions are tested per frame (not interpolated between frames), which
    assumes a corner moves far less than a patch per fine frame.
    """

    def __init__(self, width, height, writer, rng):
        self.nx, self.ny = width // PATCH_SIZE, height // PATCH_SIZE
        self.writer, self.rng = writer, rng
        self.lo = 0.5 * (PATCH_SIZE - INNER_SIZE)
        self.hi = self.lo + INNER_SIZE
        self.active = {}  # corner id -> _Tentative (a corner is in one patch at a time)
        self.prev_patch = {}  # corner id -> patch at the previous frame
        self.first = True
        self.stats = dict(
            tentative=0, positive=0, discarded=0, negatives=0, negatives_dirty=0
        )

    def _patch_of(self, pt):
        i = int(math.floor(pt[0] / PATCH_SIZE))
        j = int(math.floor(pt[1] / PATCH_SIZE))
        return (i, j) if 0 <= i < self.nx and 0 <= j < self.ny else None

    def _split(self, ev):
        """Events ``(3, N)`` = x, y, p -> {patch: (x, y, p)} with x, y patch-relative."""
        x, y, p = ev
        gx, gy = x // PATCH_SIZE, y // PATCH_SIZE
        keep = (gx < self.nx) & (gy < self.ny)  # drop the ragged image border
        x, y, p, gx, gy = x[keep], y[keep], p[keep], gx[keep], gy[keep]
        if not x.size:
            return {}
        pid = gy * self.nx + gx
        order = np.argsort(pid, kind="stable")
        uniq, first = np.unique(pid[order], return_index=True)
        bounds = np.append(first, pid.size)
        out = {}
        for u, a, b in zip(uniq, bounds[:-1], bounds[1:]):
            k = order[a:b]
            out[(int(u % self.nx), int(u // self.nx))] = (
                (x[k] % PATCH_SIZE).astype(np.uint8),
                (y[k] % PATCH_SIZE).astype(np.uint8),
                p[k].astype(np.int8),
            )
        return out

    def _candidates(self, occupied):
        """Up to N_CANDIDATES unique random patches that contain no corner."""
        free = [
            (i, j)
            for j in range(self.ny)
            for i in range(self.nx)
            if (i, j) not in occupied
        ]
        n = min(N_CANDIDATES, len(free))
        return [free[k] for k in self.rng.choice(len(free), size=n, replace=False)]

    def update(self, t, ids, pts, ev):
        """Process the fine frame at time ``t``.

        ``ids``/``pts``: ids and (N, 2) pixel positions of the visible corners at
        ``t``. ``ev``: the events stamped ``t`` as an int array ``(3, N)`` of
        x, y, polarity (pixel coordinates), or None.
        """
        cur = {}  # corner id -> (patch, position)
        for i, pt in zip(ids, pts):
            patch = self._patch_of(pt)
            if patch is not None:
                cur[int(i)] = (patch, pt)
        occupied = {patch for patch, _ in cur.values()}

        # A corner that left its patch ends its sample (this frame not included).
        for cid in list(self.active):
            if cid not in cur or cur[cid][0] != self.active[cid].patch:
                self._finish_one(self.active.pop(cid))

        # A corner that entered a patch starts a tentative positive + negatives.
        if not self.first:
            for cid, (patch, _) in cur.items():
                if cid not in self.active and self.prev_patch.get(cid) != patch:
                    self.active[cid] = _Tentative(
                        cid, patch, t, self._candidates(occupied)
                    )

        if self.active:
            by_patch = self._split(ev) if ev is not None else {}
            for s in self.active.values():
                patch, pt = cur[s.corner_id]
                origin = np.array(patch, np.float64) * PATCH_SIZE
                s.t_end = t
                s.traj_t.append(t)
                s.traj_xy.append(np.asarray(pt, np.float64) - origin)
                if patch in by_patch:
                    s.pos_ev.append((t, *by_patch[patch]))
                for q in list(s.neg_ev):
                    if q in occupied:  # a corner entered it: not a negative
                        del s.neg_ev[q]
                        self.stats["negatives_dirty"] += 1
                    elif q in by_patch:
                        s.neg_ev[q].append((t, *by_patch[q]))

        self.prev_patch = {cid: patch for cid, (patch, _) in cur.items()}
        self.first = False

    def finish(self):
        """The simulation ended: close all samples still being recorded."""
        for cid in list(self.active):
            self._finish_one(self.active.pop(cid))

    def _finish_one(self, s):
        self.stats["tentative"] += 1
        traj_xy = np.asarray(s.traj_xy, np.float32)
        if not path_hits_box(traj_xy, self.lo, self.hi):
            self.stats["discarded"] += 1
            return
        clean = list(s.neg_ev)
        chosen = [clean[k] for k in self.rng.permutation(len(clean))[:K_NEGATIVES]]
        self.stats["positive"] += 1
        self.stats["negatives"] += len(chosen)
        self.writer.add(
            dict(
                corner_id=s.corner_id,
                patch=s.patch,
                t_start=s.t_start,
                t_end=s.t_end,
                traj_t=np.asarray(s.traj_t, np.float64),
                traj_xy=traj_xy,
                positive=_stack_events(s.pos_ev),
                negatives=[(q, _stack_events(s.neg_ev[q])) for q in chosen],
            )
        )

    def summary(self):
        s = self.stats
        return (
            f"tentative positives {s['tentative']}: kept {s['positive']}, "
            f"discarded {s['discarded']}; negatives kept {s['negatives']} "
            f"(dropped {s['negatives_dirty']} candidates a corner entered)"
        )


class DatasetWriter:
    """Writes samples to ``path`` as ``/<shape>/sample_NNNNNN/{positive,negatives}``."""

    def __init__(self, path, shape_name, attrs):
        self.file = h5py.File(path, "w")
        self.shape = self.file.create_group(shape_name)
        for k, v in attrs.items():
            self.shape.attrs[k] = v
        self.n = 0

    @staticmethod
    def _dataset(grp, name, arr):
        # compression needs chunked storage, which can't be empty
        grp.create_dataset(name, data=arr, compression="gzip" if arr.size else None)

    def _events(self, grp, ev, patch):
        grp.attrs["patch_x"], grp.attrs["patch_y"] = patch
        grp.attrs["origin_x"] = patch[0] * PATCH_SIZE
        grp.attrs["origin_y"] = patch[1] * PATCH_SIZE
        for k in ("x", "y", "t", "p"):
            self._dataset(grp, k, ev[k])

    def add(self, s):
        g = self.shape.create_group(f"sample_{self.n:06d}")
        g.attrs["corner_id"] = s["corner_id"]
        g.attrs["t_start"], g.attrs["t_end"] = s["t_start"], s["t_end"]
        pos = g.create_group("positive")
        self._events(pos, s["positive"], s["patch"])
        traj = pos.create_group("trajectory")
        self._dataset(traj, "t", s["traj_t"])
        self._dataset(traj, "xy", s["traj_xy"])
        negs = g.create_group("negatives")
        for k, (q, ev) in enumerate(s["negatives"]):
            self._events(negs.create_group(f"neg_{k:03d}"), ev, q)
        self.n += 1

    def close(self):
        self.shape.attrs["num_samples"] = self.n
        self.file.close()


class _NullRecorder:
    """Stands in for ``GeneralDVSRecorder``: events are consumed per frame through
    ``proc.last_masks`` instead of being buffered for a per-episode HDF5 file."""

    def record(self, *args, **kwargs):
        pass


def frame_events(proc):
    """Events of the frame ``proc`` just processed (env 0) as an int ``(3, N)``
    array of x, y, polarity (+1 ON / -1 OFF), or None if it emitted nothing yet."""
    if proc.last_masks is None:
        return None
    pos, neg = (m[0] for m in proc.last_masks)
    ys_p, xs_p = torch.nonzero(pos, as_tuple=True)
    ys_n, xs_n = torch.nonzero(neg, as_tuple=True)
    p = torch.cat([torch.ones_like(xs_p), -torch.ones_like(xs_n)])
    return torch.stack([torch.cat([xs_p, xs_n]), torch.cat([ys_p, ys_n]), p]).cpu().numpy()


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


def main():
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)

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
    # events are artifact-free at the borders (principal point is shifted so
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

    # 2. One object bundles the camera + event processor.
    dvs = DVSCamera.from_scene(env.scene, ["cam0"], out_dir=out_dir, margin=margin)
    proc = dvs.procs[0]
    proc.stash_events = True  # keep each frame's event masks for frame_cb
    proc.recorder = _NullRecorder()  # the per-episode recorder is not used here

    writer = DatasetWriter(
        args.out,
        SHAPE_NAME,
        dict(
            patch_size=PATCH_SIZE,
            inner_size=INNER_SIZE,
            k_negatives=K_NEGATIVES,
            image_width=W0,
            image_height=H0,
            render_hz=args.render_hz,
            warp=K,
            event_rate_hz=OUT_HZ,
            shape_size=np.asarray(shape_size(cfg), np.float64),
            seed=args.seed,
        ),
    )
    builder = SampleBuilder(W0, H0, writer, np.random.default_rng(args.seed))

    projector = None  # needs the env reset (camera pose, intrinsics); built below
    pose_prev = None  # object/camera pose at the keyframe starting the current gap
    t_prev = None  # time of that keyframe

    def frame_cb(i, frames):
        # Fine frame i of the gap: the events were just emitted for time t, and the
        # corners are projected for the same instant.
        ids, pts = projector.corners(pose_prev, i * DT_FINE)
        builder.update(t_prev + i * DT_FINE, ids, pts, frame_events(proc))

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

    # 3. Main loop: step -> warp the gap -> emit events (all in warp_and_process),
    # feeding the sample builder from frame_cb for every fine frame.
    for _ in range(args.keyframes):
        _, _, terminated, truncated, _ = env.step(actions)
        if getattr(args, "headless", False):
            simulation_app.update()
        cur = dvs.snapshot()
        if bool(torch.logical_or(terminated, truncated).any()):
            # Never warp across an automatic reset.
            print("[dataset] episode ended — stopping recording", flush=True)
            break
        pose_cur = projector.capture()
        dvs.warp_and_process(prev, cur, K, t_prev, DT_FINE, frame_cb=frame_cb)
        prev, pose_prev = cur, pose_cur
        t_prev = float(env.common_step_counter * env.step_dt)

    # 4. Close the samples still recording and finish the file.
    builder.finish()
    writer.close()
    print(f"[dataset] {builder.summary()}", flush=True)
    print(f"[dataset] done -> {args.out}  ({writer.n} samples)", flush=True)
    env.close()
    os._exit(0)


if __name__ == "__main__":
    main()
