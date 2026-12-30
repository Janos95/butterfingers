"""Source: https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment (dataset) | 0–11.1 s (episode 3), 0–11.5 s (episode 7) | Licence: CC BY 4.0

Thread the white cord through the next two metal eyes. Open-H-Embodiment, Obuda University, needlethreading_1, episodes 3 and 7 (CC BY 4.0).

THE BOARD IS 2.5 TIMES AS LARGE AS THE REAL ONE: there the eyes stand 16 to 20 mm apart, less than one Franka finger is wide (21 mm). Everything is enlarged alike: cord 9 mm, eyes 12 mm wide inside, so 1.5 mm of play.
Measured in the pictures against the tools' shafts (8 mm, da Vinci): real cord 3.6 mm (+-.4), eyes about 4.8 mm inside, wire 1.3 mm. Places and directions of the eyes: from the pictures, 2 mm and 10 degrees.
Guesses: weight (50 g/m) and stiffness of the cord (it keeps its line over the 5 cm between two eyes, as in the film), friction. In the film two tools work together; here one hand lets go and takes the end on the other side.
Hard: 1.5 mm of play around a bendy cord; the end has to be pulled out about 5 cm first, led in from 2 cm behind it, then taken again on the far side, where only 1 cm sticks out. Grip it at the middle of the pads:
gripped with the finger tips the cord squirts out of the jaws.
"""
import numpy as np

EYES = np.array([(-.041, .056, 28.), (-.004, .064, -4.), (.033, .054, -32.), (.049, .021, -78.), (.041, -.030, -118.), (-.002, -.058, 180.), (-.049, -.036, 137.)])        # as in models/eye_board.py
HOLE, UP, BOARD, R = .0060, .0170, .022, .0045
A = np.radians(EYES[:, 2])
MID, DIR = np.column_stack([EYES[:, :2], np.full(7, UP)]), np.column_stack([np.cos(A), np.sin(A), 0*A])


def line():
    """The cord at the start: through the first five eyes, its tip 24 mm past the fifth."""
    out = []
    keys = [((-.150, -.12, -BOARD+R), (-.2, 1., 0)), ((-.150, .010, -BOARD+R), (.1, 1., .15)), *[(MID[k], DIR[k]) for k in range(5)], (MID[4]+.024*np.array([-.60, -.80, 0]), (-.60, -.80, 0))]
    for (a, u), (b, v) in zip(keys, keys[1:]):
        a, b, L = np.array(a, float), np.array(b, float), np.linalg.norm(np.subtract(b, a)); u, v = (np.array(w, float)/np.linalg.norm(w)*L for w in (u, v))
        for s in np.arange(0, 1, .1):
            out.append((2*s**3-3*s*s+1)*a+(s**3-2*s*s+s)*u+(3*s*s-2*s**3)*b+(s**3-s*s)*v)
    return [*out, b]


scene = dict(
    title='Thread the end of the white cord through the two metal eyes that are still empty, first the one next to the end, then the last one. In the end the cord runs through all seven eyes, its end sticks out of the last one, and the gripper has let go', task='openh_obuda_needlethreading_1', exposure=.3, start_over='path first',
    objects=[
        dict(name='board', model='eye_board', at=[0, 0, 0]),
        dict(name='table', model='eye_blue_table', at=[0, 0, -BOARD]),
    ],
    cables=[dict(name='cord', radius=R, density=.05, EI=1e-3, friction=.35, step=.005, damping=.02, rgb=(.88, .87, .83), points=[p.tolist() for p in line()])],
    views=[dict(eye=(-.05, -.42, .36), target=(0, -.01, .0), fov=36), dict(eye=(-.40, -.20, .22), target=(-.01, -.02, .01), fov=34)],
)


def through(x, k):
    """Where along the cord (in nodes, from its tail) it goes through eye k, or None."""
    d = (x-MID[k]) @ DIR[k]
    for i in range(len(x)-1):
        if d[i]*d[i+1] <= 0 and d[i] != d[i+1]:
            p = x[i]+(x[i+1]-x[i])*d[i]/(d[i]-d[i+1])-MID[k]
            if np.linalg.norm(p) < HOLE:
                return i+d[i]/(d[i]-d[i+1])
    return None


def success(r):
    x = r.nodes[-1].astype(float)
    at = [through(x, k) for k in range(7)]
    out = (x[-1]-MID[6]) @ DIR[6]
    return dict(through_front_eye=at[5] is not None and at[4] is not None and at[5] > at[4], through_left_eye=at[6] is not None and at[5] is not None and at[6] > at[5], end_sticks_out=out > .006,
                released=np.linalg.norm(x-r.frame('hand')[1], axis=1).min() > .018, still=np.linalg.norm(r.nodes[-1]-r.nodes[-30], axis=1).max() < .003, out_mm=1e3*out, eyes=sum(a is not None for a in at))
