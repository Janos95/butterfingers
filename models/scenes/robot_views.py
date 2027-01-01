"""Sims from DROID recordings: a person moves a real Franka with a Robotiq 2F-85, three calibrated cameras watch. (DROID raw 1.0.1, CC-BY 4.0)

sims/NAME/NAME.npz contains the recorded joint angles, 100 per second, and the cameras. The world is the arm's base,
x forward, z up, but level where the arm's table is not: base(NAME) is the arm's pose in it. The scene says arm=arm(...) and views=views(NAME).

    $PB -m models.scenes.robot_views NAME OUT.jpg 5 60 120 [--cam 1] [--start]     real, simulated and both over each other, at these recorded frames
"""
import argparse
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

SIMS = Path(__file__).resolve().parents[2]/'sims'
DATA = Path(os.environ.get('SIM_DATA', Path(__file__).resolve().parents[2]/'data'))/'crosslab'
# The ZED mini at the hand, left eye, fitted to the finger pins in wrist frames: pose in the hand frame, focal length at a width of 640, no fisheye.
TRI = [.0366, -.0746, .1346, -.01467, .98283, .18245, -.02337], 366.6, 0.
IRIS = [.0344, -.0715, .1368, -.00548, .98724, .15815, -.01798], 366.8, 0.
AUTOLAB = [.0315, -.0690, .1248, -.00175, -.98517, -.17138, .00779], 356.5, 0.


def clear(r, body):
    """From the hand to the nearest point of a body, m."""
    return np.linalg.norm(r.points(body)-r.frame('hand')[1], axis=1).min()


def arm(grip=0., wrist=TRI):
    """grip: width in m of what is held; there the straight jaws are exactly as deep as the real ones."""
    return dict(hand=('robotiq_hand', dict(grip=grip)) if grip else 'robotiq_hand', wrist=wrist)


def base(name):
    """Rotation and place of the arm's base in the sim's level world, for things measured in the recording's frame, and to put its table under it."""
    m = np.load(SIMS/name/f'{name}.npz')['base']
    return m[:3, :3], m[:3, 3]


def views(name):
    """The two real cameras in the room."""
    z = np.load(SIMS/name/f'{name}.npz')
    return [dict(pose=[float(x) for x in z['pose'][i]], fov_px=float(z['lens'][i][0]), width=1280, off=(float(z['lens'][i][1])-640, float(z['lens'][i][3])-360))
            for i in (1, 2)]


def video(name, i, size):
    """All frames of one real camera: 0 wrist, 1 and 2 in the room. One black frame where the recording is not on this machine (few siblings are)."""
    z = np.load(SIMS/name/f'{name}.npz')
    f = next((DATA/str(z['folder'])/'recordings/MP4').glob(f'{z["cams"][i]}*.mp4'), None)
    if not f:
        print(f'{name}: no video of camera {i} here ({z["folder"]}), its picture stays black', flush=True)
        return np.zeros((1, size[1], size[0], 3), np.uint8)
    crop = 'crop=iw/2:ih:0:0,' if 'stereo' in f.name else ''
    from tools.run import ffmpeg
    raw = subprocess.run([ffmpeg(), '-v', 'error', '-i', str(f), '-vf', f'{crop}scale={size[0]}:{size[1]}', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, size[1], size[0], 3)


def film(e, name, goals, t, out, size=None):
    """Real on the left, simulated on the right, from the same place: both room cameras and the wrist. Also a sheet of six moments."""
    from engine.gpu import cpu
    from tools.run import record
    size = size or ((320, 256) if cpu() else (640, 360))
    # These cameras were calibrated at 16:9. Keep the scale of the real footage.
    height = size[0]*9//16
    pad = (size[1]-height)//2
    real = [video(name, i, (size[0], height)) for i in (1, 2, 0)]
    at = np.load(SIMS/name/f'{name}.npz')['frame_t']
    look = [*views(name), dict(wrist=1)]
    keep = []

    def frame(i, marked):
        k = int(np.abs(at-t[i]).argmin())
        images = [r[min(k, len(r)-1)] for r in real]
        if pad:
            images = [np.pad(x, ((pad, size[1]-height-pad), (0, 0), (0, 0))) for x in images]
        y = np.vstack([np.hstack([r, s]) for r, s in zip(images, e.render(look, size, gather=4))])
        if marked:
            keep.append(y)
        return y

    r = record(e, goals, out/f'{name}.mp4', size, (2, 3), frame)
    keep = [keep[i] for i in np.linspace(0, len(keep)-1, 6).astype(int)]
    sheet = np.vstack([np.hstack(keep[:3]), np.hstack(keep[3:])])
    Image.fromarray(sheet).resize((sheet.shape[1]//2, sheet.shape[0]//2), Image.LANCZOS).save(out/f'{name}.png')
    return r


def compare(name, out, frames, cams=(1, 2, 0), start=False, size=(1280, 720)):
    from engine import patient
    from tools.run import demo, play
    t, g = demo(name)
    e = patient(name, bake=(128, 2))
    at = np.load(SIMS/name/f'{name}.npz')['frame_t']
    states = None if start else play(e, g)[0]
    look, rows = [dict(wrist=1), *views(name)], []
    real = {c: video(name, c, size) for c in cams}
    for k in frames:
        if k >= len(at):
            print(f'{name}: the recording has no frame {k}, this is its last, {len(at)-1}')
            k = len(at)-1
        i = min(round(at[k]*100), len(t)-1)
        if start:
            e.reset(g[i])
        else:
            e.set_state(states[i])
        for c, im in zip(cams, e.render([look[c] for c in cams], size)):
            r = real[c][min(k, len(real[c])-1)]
            rows.append(np.hstack([r, im, (r//2+im//2)]))
    e.close()
    Image.fromarray(np.vstack(rows)).save(out)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('sim'); a.add_argument('out'); a.add_argument('frames', nargs='+', type=int); a.add_argument('--cam', type=int, nargs='*'); a.add_argument('--start', action='store_true')
    a = a.parse_args()
    compare(a.sim, a.out, a.frames, a.cam or (1, 2, 0), a.start)
