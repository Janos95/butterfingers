"""Source: https://holoassist.github.io/ (dataset) | 627.5–638.5 s | Licence: CDLA-Permissive-2.0

Screw a castor into the free front right corner of an upside-down trolley until it sits on the tube.

Recording: HoloAssist z161-aug-29-22-rashult_assemble, 627.5 to 638.5 s (CDLA-Permissive-2.0). One hand sets the castor's stem on the bore and turns its base with the fingertips, the fork swivels as it likes.

Sizes by proportion in frames at 626, 630, 634 and 641 s, scale by the finger's width: wheel 49 mm, base disc 24, stem about 12 mm long and 7 to 8 thick (M8 x 1.25 taken), tubes 20. The thread, its play (.1 mm at the crests), weights (75 g; trolley 3.5 kg) and friction are guesses.
Assumed: hexagon and disc are one with the stem, only the fork above swivels. The baskets approximate expanded metal with crossing strips. The original square frame and wheel profiles stay.
Tools, chair, curtain, carpet and pale worktop follow the frames. Packaging, off-camera walls, positions and lighting are estimates.
THE PATH IS OURS: one hand, fingers coming down at 42 degrees from outside the corner, 260 degrees a stroke, twelve strokes, let go and gripped anew in between. The person turns with the fingertips.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.threads import seat
from engine.materials import loose
from tools.run import SIMS

LOW = .57                                                # the table under the bore's face
C, S, TURN = np.cos(np.radians(42)), np.sin(np.radians(42)), np.radians(-152.)      # the fingers come down at 42 degrees; the stem's thread against the fork
SPOT = np.array([0., -.013*C+.002*S, -.013*S-.002*C])    # where the middle of the hexagon's face lies in the hand, which holds the disc with the lower part of its pads
IN_HAND = np.array([[1., 0, 0], [0, S, C], [0, -C, S]]) @ np.array([[np.cos(TURN), -np.sin(TURN), 0], [np.sin(TURN), np.cos(TURN), 0], [0, 0, 1.]])      # its axes in the hand: upright, the wheel away from the palm
hand = np.load(SIMS/'castor_in_trolley/castor_in_trolley.npz')['initial_hand']
H = quat_mat(hand[3:7])
turning = dict(friction=.001, damping=.0001)

scene = dict(
    title='The trolley stands upside down and one castor is already fitted. Screw the castor in the gripper into the threaded hole at the other end of the same foot bar, until its base sits flat on the tube, and let go of it',
    task='castor_in_trolley', exposure=.7, holding=.0240, clearance=.1, metric_contacts=True,
    objects=[
        dict(name='castor', model=('castor', dict(turn=152)), at=(hand[:3]+H @ SPOT).tolist(), quat=mat_quat(H @ IN_HAND).tolist(), joints=dict(fork=dict(mass=.030, **turning), wheel=dict(mass=.027, **turning)), **loose('metal', .018), **seat(.0065, 1e7, .15)),
        dict(name='trolley', model='upturned_trolley', at=[-.164, .108, 0], **loose('metal', 3.5)),
        dict(name='table', model='rashult_table', at=[-.164, .108, -LOW]),
        dict(name='room', model='rashult_room', at=[0, 0, -LOW-.70]),
    ],
    views=[dict(eye=(.22, -.42, .36), target=(-.05, .02, -.03), fov=45), dict(eye=(.30, -.20, .10), target=(0, 0, .01), fov=40)],
)


def success(r):
    R, p = r.frame('castor')
    T, _ = r.frame('trolley')
    x, y, z = r.local(p, 'trolley')
    lean = np.degrees(np.arccos(np.clip(R[:, 2] @ T[:, 2], -1, 1)))
    return dict(in_the_corner=np.hypot(x-.164, y+.108) < .0008, down_on_the_tube=abs(z) < .0006, straight=lean < 1.5, still=max(r.speed('castor'), r.speed('trolley')) < .02,
                released=min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n in ('castor', 'castor/fork', 'castor/wheel')) > .02, high_mm=1e3*z, lean=lean)
