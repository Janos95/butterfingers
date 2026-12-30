"""Source: https://holoassist.github.io/ (dataset) | 64–68.5 s | Licence: CDLA-Permissive-2.0

Take exactly one washer out of the clear bin.

Recording: HoloAssist R123-15Aug-ATV, 64-68.5 s (CDLA-Permissive-2.0). A person reaches into a clear shelf bin on a louvred panel, picks one of 22 washers off its floor and brings it out on the hand.
Measured: 22 washers and their places from the frame at 64.8 s, by the four corners of the bin's floor (+-5 mm); three small heaps overlap. Bin: Akro-Mils 30235, 279 x 276 x 127 mm outside.
Smallest gap: the washer is 1.6 mm thick and lies flat on the floor, so the finger tips must come within 1 mm of it without pushing it away; neighbours 5 to 20 mm away.
Assumed: M8 washers 16 x 8.4 x 1.6 mm (+-10 %), how the heaps lie on each other, the lip of 45 mm, friction. The person ends with the washer on the palm; here it stays between the fingers.
What decides: the pads' edges are bevelled by .5 mm, so they must stand on the floor, and the washer must be pressed gently (jaws told to go to 15.2 mm); pressed with full force it jumps out, tips up or is pushed down.
"""
from pathlib import Path

import numpy as np

from engine.materials import loose

T, WIDE = .0016, .016
PLACES = [(-.076, .061), (-.022, .098), (.036, .082), (.102, .095), (.078, .020), (-.033, -.015), (.078, -.060), (.055, -.037), (.030, -.066), (-.001, -.080), (0, -.101), (.044, -.104), (.063, -.109), (-.096, -.048), (-.069, -.051),
          (-.077, -.060), (-.089, -.090), (-.047, -.109), (-.033, -.108), (.001, -.115), (.011, -.114), (-.066, -.047)]
rest = Path(__file__).with_name('one_washer_out.npz')               # where they came to rest in the engine


def _starts():
    if rest.exists():
        return np.load(rest)['start'].tolist()
    out = []
    for x, y in PLACES:
        z = max([.0001]+[o[2]+T+.0004 for o in out if np.hypot(1.04*x-o[0], 1.04*y-o[1]) < WIDE+.0004]); out.append([1.04*x, 1.04*y, z, 0, 0, 0, 1])
    return out


scene = dict(
    title='Take exactly one washer out of the clear plastic bin with the loose washers and hold it in the air in front of that bin; all the other washers stay in it',
    task='one_washer_out', exposure=1., floor=-1.05,
    objects=[
        *[dict(name=f'washer_{i+1}', model='loose_washer', at=p[:3], quat=p[3:], **loose('metal', .0018)) for i, p in enumerate(_starts())],
        dict(name='bin', model='shelf_bin', at=[0, 0, 0]),
        *[dict(name=f'bin_{i}', model='shelf_bin', at=p) for i, p in enumerate(([0, 0, -.225], [-.36, 0, -.02], [-.36, 0, -.245], [0, 0, .380], [-.36, 0, .360]))],
        dict(name='tools', model='bin_tools', at=[0, 0, -.225]), dict(name='panel', model='louvred_panel', at=[0, 0, 0]), dict(name='shop', model='workshop', at=[0, 0, 0])],
    views=[dict(eye=(.10, -.45, .42), target=(.01, -.02, 0), fov=42), dict(eye=(-.25, -.40, .20), target=(.03, -.05, .02), fov=42)],
)
N = len(PLACES)


def success(r):
    p = np.array([r.track(f'washer_{i+1}')[-1] for i in range(N)]); h = r.frame('hand')[1]
    inside = (abs(p[:, 0]) < .137) & (abs(p[:, 1]) < .136) & (p[:, 2] > -.005) & (p[:, 2] < .10)
    out = np.flatnonzero(~inside); held = [i for i in out if np.linalg.norm(p[i]-h) < .025]
    return dict(one_out=len(out) == 1, held=len(held) == 1, clear_of_bin=bool(len(held) == 1 and p[held[0], 1] < -.145), still=bool(len(held) == 1 and np.ptp(r.track(f'washer_{held[0]+1}')[-50:], 0).max() < .01), out=float(len(out)))
