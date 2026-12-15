"""
view_dataset.py
===============
Render one sample of a dataset written by ``make_dataset.py`` to an H.264 video::

    python view_dataset.py dataset.h5 /cuboid/sample_000008/positive
    python view_dataset.py dataset.h5 /cuboid/sample_000008/negatives/neg_007 -o neg.mp4

Events are drawn as in ``make_single_event_trace.py`` (red = ON, blue = OFF on white);
a positive sample additionally gets the corner trajectory drawn on top (trail, dot, ID).
The 20x20 patch is magnified ``--scale`` times so it is watchable.

The video frame rate is the dataset's ``event_rate_hz`` attribute (the rate at
which events are time-stamped), so the video plays back in real time. A negative
sample covers the same time window as the positive of its ``sample_NNNNNN`` group.

With ``--slow_motion`` (the default) the frames are unchanged but the frame rate is
lowered so that the video lasts ``SLOW_MOTION_S`` seconds; ``--no-slow_motion`` plays
it in real time.
"""

import argparse
import os

import cv2
import h5py
import numpy as np

from dvs_gen.io import H264Writer

SLOW_MOTION_S = 10.0  # s; video duration with --slow_motion


def draw_tracks(bgr, path, color, scale):
    """Draw the corner trail, dot and ID onto a copy of ``bgr``. ``path`` is a list of
    (x, y) in patch pixels; pixel i is centred at i + 0.5 in the magnified image.
    Sub-pixel positions are kept by drawing with ``cv2``'s fixed-point ``shift``."""
    S = 4
    q = lambda v: int(round(float(v) * (1 << S)))
    out = np.ascontiguousarray(bgr).copy()
    pts = (np.asarray(path, np.float64) + 0.5) * scale
    trail = np.round(pts * (1 << S)).astype(np.int32)
    cv2.polylines(out, [trail.reshape(-1, 1, 2)], False, color, 1, cv2.LINE_AA, shift=S)
    x, y = pts[-1]
    cv2.circle(out, (q(x), q(y)), 3 << S, color, -1, cv2.LINE_AA, shift=S)
    return out


def id_color(corner_id):
    """BGR colour for a corner ID, spread like in make_single_event_trace.py."""
    hue = int(corner_id * 47) % 180
    c = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(v) for v in c)


def events_frame(ev, size, lo, hi):
    """White ``size``x``size`` BGR image with the events whose time is in ``(lo, hi]``."""
    x, y, t, p = ev
    m = (t > lo) & (t <= hi)
    img = np.full((size, size, 3), 255, np.uint8)
    on = p[m] > 0
    img[y[m][on], x[m][on]] = (255, 0, 0)  # ON  -> red (RGB)
    img[y[m][~on], x[m][~on]] = (0, 0, 255)  # OFF -> blue (RGB)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def load_events(grp):
    return tuple(grp[k][:] for k in ("x", "y", "t", "p"))


def render(h5_path, sample_path, out_path, scale, slow_motion):
    with h5py.File(h5_path, "r") as f:
        grp = f[sample_path]
        if "x" not in grp:
            raise SystemExit(f"{sample_path} is not an event group (no x/y/t/p datasets)")
        sample = grp
        while "positive" not in sample:
            if sample.parent == sample:
                raise SystemExit(f"{sample_path} is not inside a sample_NNNNNN group")
            sample = sample.parent
        pos = sample["positive"]
        patch = int(sample.parent.attrs["patch_size"])
        fps = float(sample.parent.attrs["event_rate_hz"])
        ev = load_events(grp)
        traj = pos["trajectory"] if grp == pos else None
        traj_t = traj["t"][:].astype(np.float64) if traj is not None else None
        traj_xy = traj["xy"][:].astype(np.float64) if traj is not None else None
        corner_id = int(sample.attrs["corner_id"])
        t_start, t_end = float(sample.attrs["t_start"]), float(sample.attrs["t_end"])

    dt = 1.0 / fps
    n_frames = int(round((t_end - t_start) / dt)) + 1
    half = 0.5 * dt
    size = patch * scale
    color = id_color(corner_id)
    video_fps = n_frames / SLOW_MOTION_S if slow_motion else fps
    print(
        f"{sample_path}: {len(ev[0])} events, dt {dt * 1e3:.3f} ms, "
        f"{n_frames} frames ({t_start:.4f}-{t_end:.4f} s) -> {video_fps:.2f} fps, "
        f"{n_frames / video_fps:.2f} s video"
    )

    vw = H264Writer(out_path, size, size, video_fps)
    for k in range(n_frames):
        tk = t_start + k * dt
        # Frame k shows the events stamped in (tk - dt/2, tk + dt/2], i.e. the change
        # that produced the pose at tk; half a period of slack absorbs float rounding.
        img = events_frame(ev, patch, tk - half, tk + half)
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)
        if traj is not None:
            n = int(np.searchsorted(traj_t, tk + half, side="right"))
            if n:
                img = draw_tracks(img, traj_xy[:n], color, scale)
        vw.write(img)
    vw.release()
    print(f"wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("h5", help="HDF5 file written by make_dataset.py")
    parser.add_argument(
        "sample",
        help="path of a positive or negative event group in the file, e.g. "
        "/cuboid/sample_000008/negatives/neg_007 or /cuboid/sample_000008/positive",
    )
    parser.add_argument(
        "-o",
        "--out",
        default=None,
        help="output mp4 (default: <h5 name>_<sample path>.mp4 in the current dir)",
    )
    parser.add_argument(
        "--scale", type=int, default=20, help="magnification of the patch (default 20)"
    )
    parser.add_argument(
        "--slow_motion",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=f"lower the frame rate so the video lasts {SLOW_MOTION_S:g} s "
        "(default on; --no-slow_motion = real time)",
    )
    args = parser.parse_args()
    if args.scale <= 0:
        parser.error("--scale must be positive")
    sample = "/" + args.sample.strip("/")
    out = args.out or (
        os.path.splitext(os.path.basename(args.h5))[0]
        + sample.replace("/", "_")
        + ".mp4"
    )
    render(args.h5, sample, out, args.scale, args.slow_motion)


if __name__ == "__main__":
    main()
