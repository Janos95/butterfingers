"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0053/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=161.200,187.840 | 161.200–187.840 s | Licence: CC BY 4.0

Spread the folded end of the knitted throw over the sofa seat, up to the armrest.

Recording: hifi4_smooth_out_the_cushions_of_the_sofa__0053_12, 1.6-27 s (HiFi-UMI-2K, CC BY 4.0). A striped knitted throw lies on the seat, its right end folded back over itself to the left, askew. The right hand takes the
fringed end (3 to 8 s), carries it to the right and lays it along the armrest (12 s), then draws the front corner down and smooth (to 27 s). The other hand does nothing.

Built: the right 1.3 m of the sofa; the part of the throw that moves, 95 x 71 cm. The cover under it, which has the same stripes, is part of the seat.
STAND-INS: the throw's left border and the back border under the backrest are held by `pins` (really: 60 cm more of it lie under two pillows, and it is tucked in behind); the stripes follow the net (25 mm); no fringe,
only a grey row at the end; the seat is hard. Weight, thickness and stiffness of the knit are guesses.
Sizes by eye from the fisheye head video against the glove's cube (6 cm) and the jaws: +-10 %.
"""
from pathlib import Path

import numpy as np

from engine import materials
from engine.materials import loose
from engine.soft import grid

# Acrylic knit of a sofa throw, a guess: heavier and thicker than terry, softer to pull (a knit gives by its loops), bending as thick terry.
materials.SHEETS.setdefault('blender_knit', dict(materials.SHEETS['terry'], weight=.45, along=900., across=900., half=.0030, core=.0002, bend=(8e-6, 8e-6), fold=4.5e-4))

LONG, DEEP, NET = .950, .700, .025                       # along the sofa from the armrest, from the backrest over the front edge; the net
DROP = .1935                                             # of its depth hangs down in front
HALF = materials.SHEETS['blender_knit']['half']
FOLD, SLANT = -.250, .16                                 # the fold crosses the seat's middle here (x), and goes this much to the right for every m towards the back
SEAT, ROUND, LEAN = .52, .04, .025                                   # as in models/sofa_cushions.py


def on_sofa(x, y, up):
    """A place on the throw (y from the seat's front edge, negative: hanging down in front) `up` over the sofa, in the room."""
    r = ROUND+up; a = np.clip((ROUND-y)/ROUND, 0, np.pi/2)
    c = SEAT-LEAN-up; b = np.clip((y-c)/LEAN, 0, np.pi/2); beyond = np.maximum(y-c-LEAN*np.pi/2, 0)       # what goes past the seat stands up against the backrest
    return np.stack([x, np.where(y > c, c+LEAN*np.sin(b), np.where(y > ROUND, y, ROUND-r*np.sin(a))), np.where(y > c, up+LEAN*(1-np.cos(b))+beyond, np.where(y > ROUND, up, np.where(a < np.pi/2, -ROUND+r*np.cos(a), -ROUND-(ROUND*(1-np.pi/2)-y))))], -1)


def folded():
    p, tri = grid((LONG, DEEP), NET)
    x, y = p[:, 0]-LONG/2-.004, p[:, 1]+DEEP/2-DROP
    n = np.array([1, -SLANT])/np.hypot(1, SLANT); d = (x-FOLD)*n[0]+(y-SEAT/2)*n[1]      # how far beyond the fold
    r = HALF*1.7; way = np.pi*r; t = np.clip(d/r, 0, np.pi)
    e = np.where(d > 0, np.where(d < way, r*np.sin(t), way-d), d); up = HALF*1.05+np.where(d > 0, r*(1-np.cos(t)), 0)      # a half circle, then back over itself
    return on_sofa(x+(e-d)*n[0], y+(e-d)*n[1], up), p, tri, x, y


START, FLAT, TRI, X, Y = folded()
REST = np.load(Path(__file__).with_suffix('.npz'))['start']             # START, settled for 2.5 s


def _colours():
    x, y = X[TRI].mean(1), Y[TRI].mean(1)
    c = np.where((np.floor((y+DROP)/NET).astype(int) % 2 == 0)[:, None] & (x > -.60+.05*np.abs(np.floor((y+DROP)/NET/2) % 11-5))[:, None], [.84, .84, .85], [.050, .052, .062])
    return np.where((x > -.03)[:, None], [.42, .42, .44], c)


scene = dict(
    title='Spread the striped throw flat with its whole grey end along the orange armrest and its front edge hanging over the seat. Leave the pillows in place.', task='throw_to_armrest', exposure=.3, start_over='path first', floor=-.43,
    objects=[
        dict(name='star', model='star_pillow', at=[-1.10, .17, .0005], yaw=20., **loose('cloth', .18)),
        dict(name='egg', model='egg_pillow', at=[-.86, .345, .0060], yaw=-15., **loose('cloth', .16)),
        dict(name='sofa', model='small_sofa', at=[0, 0, 0]),
        dict(name='room', model='flat_room', at=[0, 0, 0]),
    ],
    sheets=[dict(name='throw', stuff='blender_knit', size=(LONG, DEEP), grid=NET, start=REST, colour=_colours(), pins=np.flatnonzero((X < -LONG+.01) | ((Y > DEEP-DROP-.01) & (X < FOLD-.10))).tolist())],
    views=[dict(eye=(.45, -.95, .85), target=(-.35, .15, .0), fov=48), dict(eye=(-.9, -.95, .75), target=(-.30, .15, .0), fov=48)],
)


def spread(p):
    """What the end of the throw looks like: p, places of its nodes (n x 3). Grey end: how far each node of the last row is from the armrest (m), and how much of the part that should be flat lies over another part."""
    end = X > -.01
    seat = (Y > 0) & (X > -.70)
    across = p[seat][:, None, :2]-p[seat][None, :, :2]
    apart = np.linalg.norm(np.stack([X[seat], Y[seat]], -1)[:, None]-np.stack([X[seat], Y[seat]], -1)[None], axis=-1)
    double = ((np.linalg.norm(across, axis=-1) < .6*NET) & (apart > 3*NET)).any(1).mean()
    return -p[end & (Y > 0), 0], float(double)


def success(r):
    sheet = r.sheet('throw')
    gap, double = spread(sheet.p)
    return dict(end_at_armrest=bool((gap < .06).all() and (gap > -.03).all()), nothing_double=double < .03, pillows_stay=max(np.linalg.norm(r.track(n)[-1][:3]-r.track(n)[0][:3]) for n in ('star', 'egg')) < .08,
                front_hangs=bool(sheet.p[(X > -.35) & (Y < -.12), 2].max() < -.05), released=sheet.let_go(), worst_gap_mm=1e3*float(gap.max()), double=double)
