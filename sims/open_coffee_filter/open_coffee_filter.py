"""Source: https://huggingface.co/datasets/Voxel51/ABC-130k/resolve/main/data/val/place_the_coffee_filter_in_the_dripper/episode_d1a409ed-e662-4bd4-8b00-4500fed7f07f/episode.fo.mcap | 15–22 s | Licence: Apache 2.0

XDOF ABC-130k, place_the_coffee_filter_in_the_dripper, top and wrist cameras.
Opening and seating only, after pickup. Start with the point resting inside the
dripper. One gripper spreads the two sides where the recording uses two arms.
Scale assumed from a 116 mm cone. Estimates: 120 mm paper slant, initial fold,
dry porous paper properties, friction, jug and dripper mass. Background simplified.
The finished filter in the wrist view nearly fills the rim. Allow some ovality
but check each side too, since one side can cave in below a wide opening.
"""
import numpy as np

from engine.materials import SHEETS, loose
from tools.run import path

# Unbleached filter stock, lighter and more porous than copier paper.
SHEETS.setdefault('coffee paper', dict(SHEETS['paper'], weight=.055, along=65000.,
    across=45000., both=12000., shear=18000., bend=(6e-5, 5e-5),
    half=.00010, core=.000065, crease=45.))

N = 16


def folded_cone():
    """Two bowed halves of a semicircle joined along their radial edges.
    The rays of each half trace a small circle on the unit sphere. Its arc
    spans a quarter of the pattern, preserving paper lengths along the rim.
    """
    b = .72
    a = np.pi/4
    for _ in range(20):
        h = np.tan(b)*np.cos(a)
        radius = 1/np.hypot(1, h)
        a = np.pi/(4*radius)
    t = np.linspace(-a, a, N//2, endpoint=False)
    half = radius*np.column_stack((np.sin(t), np.sin(b)*(np.cos(t)-np.cos(a)),
                                   np.cos(b)*np.cos(t)+h*np.sin(b)))
    rays = np.vstack((half, half*[-1, -1, 1]))
    levels = [.040, .065, .092, .120]
    points = np.vstack([np.zeros(3), *(d*rays for d in levels)])
    faces = []
    for j in range(N):
        lo, hi = j+1, (j+1) % N+1
        faces.append((0, hi, lo))
        for _ in levels[1:]:
            faces.extend([(lo, hi, hi+N), (lo, hi+N, lo+N)])
            lo, hi = lo+N, hi+N
    return points, np.array(faces)


scene = dict(
    task='open_coffee_filter', exposure=.65,
    title='Spread the brown paper coffee filter open and seat it inside the dripper on the glass jug. The point should reach the drain and the mouth should stay wide open all around the rim after you let go.',
    objects=[
        dict(name='jug', model='small_jug', at=[0, 0, .0001], **loose('glass', .24)),
        dict(name='cone', model='dripper', at=[0, 0, .0953], **loose('plastic', .095)),
        dict(name='soap', model='flat_soap', at=[-.16, .25, .0001], **loose('plastic', .32)),
        dict(name='table', model='coffee_table', at=[0, 0, 0]),
    ],
    sheets=[dict(name='filter', stuff='coffee paper', net=folded_cone(),
                 at=(0, 0, .122), colour=(.60, .32, .115))],
    views=[dict(eye=(.18, -.37, .45), target=(0, 0, .12), fov=37)],
)


def demo():
    turn = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    return path([(t, (0, 0, z), turn, gap) for t, z, gap in [
        (0, .28, .002), (.39, .203, .002),
        (.86, .177, .065), (1.18, .161, .050), (1.44, .166, .013),
        (1.85, .28, .015), (2.15, .28, .015)]])


def success(r):
    paper = r.sheet('filter')
    rot, centre = r.frame('cone')
    p = (paper.p-centre) @ rot
    rim = p[-N:]
    a = rim[:, :2]
    b = np.roll(a, -1, axis=0)
    area = abs(np.sum(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]))/2
    return dict(open_mouth=area > .80*np.pi*.058**2,
                sides_out=np.linalg.norm(a, axis=1).min() > .040,
                seated=np.linalg.norm(p[0]) < .022 and rim[:, 2].min() > .069,
                upright=rot[2, 2] > .97 and np.linalg.norm(centre-r.frame('jug')[1]-[0, 0, .095]) < .012,
                released=paper.let_go(), still=paper.still() < .005,
                tip_mm=1000*p[0, 2], opening_cm2=1e4*area)
