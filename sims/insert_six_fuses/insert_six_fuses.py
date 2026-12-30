"""Source: https://huggingface.co/datasets/unitreerobotics/G1_Dex1_Insert_Electronic_Components (dataset) | 0–194 s | Licence: Apache-2.0

Plug six blade fuses into a loose fuse block with two hands.

Recording: unitreerobotics/G1_Dex1_Insert_Electronic_Components, episode 0, 0 to 194 s (Apache-2.0): the left hand takes a fuse off the mat, stands it up in the air, the right one takes it over and presses it into the
block; six times. World: the yellow mat, z = 0; the block's rows run along y, the person is at -y.
Measured (+-10 %) against a fuse in two wrist pictures: rows 15 apart, six of them, block 93 x 36 x 22 and collars, two ears with holes; the fuse is a usual ATO blade fuse (19.1 x 18.5 x 5.1, tabs 5.2 x .65).
GUESSED: slits 2.0 wide (the contacts, unseen, sit .35 off their middle), .57 of play between fuse and collar to each side, weights, friction.
STAND-IN, contacts: the brass arms do not bend, in each slot one of the pair sits on a spring. 27 N/mm and the .19 mm gap give about 12 N on each side of a fuse, so some 10 N to pull it out, as computed for two arms of
.4 mm brass; 24 elastic arms on a loose block (1,056 nodes) are expensive to simulate.
THE PATH IS OURS, in the film's order: left takes the body by its ends below the thick cap and turns it upright, right takes it over by the thin faces of the cap, stands it in the slit, lets go and presses it home
with closed fingers. The fingers let go above the caps of the neighbours: lower down they push the loose block away.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import MU, loose

PITCH, TAB, FLOOR = .015, .00485, .022                      # as in models/fuse_block.py
BLOCK, YAW = np.array([.090, -.005, .0001]), 0.
FUSES = [('green', (.03, .62, .25), -.102, -.018, -22), ('clear', (.82, .85, .88), -.056, -.008, 15), ('blue', (.02, .38, .80), -.088, .025, -31), ('red', (.78, .03, .06), -.013, .004, -36),
         ('violet', (.42, .16, .66), -.046, .031, -20), ('amber', (.90, .50, .06), -.074, .064, 24)]      # in the film's order


def flat(deg):
    """Lying on the mat as it comes to rest: the thick end and the body's lower edge touch it."""
    return mat_quat(quat_mat(np.array([0, 0, np.sin(np.radians(deg/2)), np.cos(np.radians(deg/2))])) @ quat_mat(np.array([np.sin(np.radians(43.29)), 0, 0, np.cos(np.radians(43.29))]))).tolist()


SPRING = dict(mass=.003, friction=.2, damping=9., stiffness=2.7e4, rest=0., mu=MU['metal'])

scene = dict(
    title='Plug the six small fuses that lie on the yellow mat into the six slots of the black fuse block, one in each slot and pressed all the way in, and take both hands away',
    task='insert_six_fuses', hands=2, head=[0, -.5, .6], exposure=.5, clearance=.5,
    physics=dict(substeps=20),                              # at the usual 10 a tab .65 thin that is pushed past its spring now and then came 2 mm into the contact within one tick, and the block was thrown aside (one push in three)
    objects=[dict(name=n, model=('blade_fuse', dict(rgb=rgb)), at=[x, y, .0022], quat=flat(a), **loose('plastic', .0014)) for n, rgb, x, y, a in FUSES] + [
        dict(name='block', model='fuse_block', at=BLOCK.tolist(), yaw=YAW, joints={f'spring{i}': SPRING for i in range(6)}, **loose('plastic', .055)),
        dict(name='bench', model='yellow_mat', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-2.4, x1=2.2, y0=-2.6, y1=1.6, floor='grey', back='white', left='white')), at=[0, 0, -.76])],
    views=[dict(eye=(.02, -.42, .34), target=(.02, .015, .03), fov=44), dict(eye=(-.02, .30, .26), target=(.03, .01, .02), fov=44)])


def success(r):
    used = set()
    for name, *_ in FUSES:
        R, t = r.frame(name)
        p = r.local(np.array([[x, 0, 0] for x in (-TAB, TAB)]) @ R.T+t, 'block')
        i = round(p[:, 1].mean()/PITCH+2.5)
        if 0 <= i < 6 and p[0, 0]*p[1, 0] < 0 and np.max(abs(p[:, 1]-(i-2.5)*PITCH)) < .0015 and np.max(abs(p[:, 2]-FLOOR)) < .0012:
            used.add(i)
    return dict(all_six=len(used) == 6, fuses_in=len(used), upright=r.tilt('block') < 10, still=max(r.speed(n) for n, *_ in FUSES) < .02,
                released=min(np.linalg.norm(r.points(n, h), axis=1).min() for n, *_ in FUSES for h in ('hand', 'hand2')) > .01)
