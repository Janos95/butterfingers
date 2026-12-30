"""Source: https://archive.org/details/youtube-pY76a4BazkQ | 372–625 s | Licence: CC BY-SA 4.0

Snap a small robot arm together from white balls, a long limb and a head. ClicBot video, 372 to 625 s, CC BY-SA 4.0 (share alike), https://archive.org/details/youtube-pY76a4BazkQ ; one hand.

In the film: 372 to 393 s the first ball joint goes on the head; 395 to 405 s the second one, turned by a quarter; 420 to 428 s the long limb; 469 s "This orientation is wrong"; 474 to 510 s the limb comes off, is turned and pushed on
again; 518 to 535 s the third ball joint; 545 to 566 s the white base is stuck to the table; 570 to 600 s the arm goes on it. The app shows how it must look (609 to 625 s): the slot of the limb and the side connector of the joint above it look
the same way, the connector of the topmost joint to the left of that, the screen to the opposite side of that one. How the lowest joint is turned cannot be read; here it looks the same way as the slot.

Every connector fits in four turns and clicks in each of them. A part that is a quarter wrong sits as flush and as firm as a right one, and the next part covers its connector.
Different from the film: the arm grows upwards from the base, for one hand cannot join two parts in the air; the red mark on the base is ours, it says which side is meant; the joints are stiff and straight, their slanted seam is left out.
Guessed: weights (joint 90 g, limb 60 g, head 180 g), shape and force of the two sprung catches (about 18 N to push a part on; the real ones are under the rubber of the connector), play of .75 mm to each side.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

BASE, JOINT, LIMB = .035, .0394, .130
CATCH = dict(mass=.0040, friction=.05, damping=4., mu=.15, stiffness=4000., rest=.0009)
CATCHES = dict(right=CATCH, left=CATCH)
# height of the lower face when seated, and where its +x looks, degrees; the red mark looks to -90
STACK = dict(low=(BASE, -90.), limb=(BASE+JOINT, -90.), middle=(BASE+JOINT+LIMB, -90.), high=(BASE+2*JOINT+LIMB, 180.), head=(BASE+3*JOINT+LIMB, 0.))


def lying(yaw):
    """Limb on its broad side, its upper end towards yaw, slot to the right of that."""
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    return [float(v) for v in mat_quat(np.array([[s, 0, c], [-c, 0, s], [0, -1, 0]]))]


def part(name, model, x, y, yaw, kg, z=.0067, **more):
    return dict(name=name, model=model, at=[x, y, z], yaw=yaw, joints=CATCHES, **loose('plastic', kg), **more)


scene = dict(
    title='Build the robot arm on the white base. In the end there stand on it, from below to above, one ball joint, the long limb, the two other ball joints and the head. Every part is pushed on until it has '
          'clicked and no gap is left. The black side connectors of the ball joints below and above the limb and the black slot of the limb look to the side of the red mark. For somebody who looks at the red mark, the '
          'side connector of the topmost ball joint looks to the left and the screen of the head to the right',
    task='robot_arm_snapped', physics=dict(iterations=8), objects=[
        part('joint1', 'robot_joint', -.10, -.17, -35., .09), part('joint2', 'robot_joint', .04, -.20, -155., .09), part('joint3', 'robot_joint', -.13, .10, -140., .09),
        dict(name='limb', model='robot_limb', at=[-.05, .17, .0171], quat=lying(15.), joints=CATCHES, **loose('plastic', .06)),
        part('head', 'robot_head', .17, -.10, 50., .18),
        dict(name='base', model='robot_base', at=[0, 0, 0]), dict(name='desk', model='robot_desk', at=[0, 0, 0])],
    views=[dict(eye=(-.06, -.62, .42), target=(0, 0, .13), fov=52), dict(eye=(-.45, -.45, .30), target=(0, 0, .15), fov=50)])


def seat(r, name, place):
    """Gap below the part and how far it is beside its place (mm), lean and wrong turn (degrees)."""
    (R, p), (z, yaw) = r.frame(name), STACK[place]
    a = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return 1e3*(p[2]-z), 1e3*float(np.hypot(p[0], p[1])), float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))), abs((a-yaw+180) % 360-180)


def success(r):
    """Each part at its height without a gap (the catch pulls it in from .45 mm on), upright, turned as asked. Which of the three equal balls stands where does not matter."""
    names = [o['name'] for o in scene['objects'][:5]]
    who = {q: min(names[:3], key=lambda n: np.linalg.norm(r.frame(n)[1]-[0, 0, STACK[q][0]])) for q in ('low', 'middle', 'high')} | dict(limb='limb', head='head')
    s = {q: seat(r, who[q], q) for q in STACK}
    there = {q: v[1] < 3 and abs(v[0]) < 6 and v[2] < 8 for q, v in s.items()}
    out = {f'{q}_on': bool(there[q] and v[0] < .3 and v[2] < 1.) for q, v in s.items()} | {f'{q}_turned': bool(there[q] and v[3] < 8) for q, v in s.items()}
    return out | dict(still=all(r.speed(n) < .02 for n in names), released=all(np.linalg.norm(r.points(n, 'hand'), axis=1).min() > .018 for n in names),
                      gaps_mm=float(max(v[0] for v in s.values())), turn_deg=float(max(v[3] for v in s.values())))
