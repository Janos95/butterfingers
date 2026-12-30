"""Source: https://commons.wikimedia.org/wiki/File:Threadripper_CPU_Installation_Guide!_How_Socket_TR4_Works.webm | 170.5–189 s | Licence: CC BY 3.0

Slide a processor in its orange carrier frame into the two rails of the raised rail frame of its socket, and fold the frame down until it catches.

Recording: Wikimedia Commons, "Threadripper CPU Installation Guide! How Socket TR4 Works" (Paul's Hardware, CC BY 3.0), 170.5 to 189 s. Nothing of the video is in here but sizes.
The orange frame has a flange along both long edges that runs in the black rails; at the rails' mouths its edge has to pass between the steel bar (behind) and two blue tabs (in front). The grip tab ends right before
the bar, so the fingers cannot stay on it to the end: the last centimetre it is let go or pushed. The rail frame stands up by a weak spring and gives way to any push.

Sizes: the processor's package is 58.5 x 75.4 mm (data sheet), all others by proportion in frames at 170.5, 173, 177 and 184.5 s: orange frame 67.5 x 80 mm, tab 14.5 mm long and 25 mm wide at its end, cover frame 80 x 98 mm.
Guesses: room in the rails (.5 mm to either side, .6 mm in thickness), rail walls 1 to 1.1 mm, weight 130 g, friction, the springs (at the bar .3 N hold the empty frame up, 1 N at the end), the frame's angle (75 degrees).
STAND-IN: the catch at the end holds from 1 degree on, without a snap to be overcome; the cover frame and the rail frame do not touch each other or the board, only their limits stop them.
THE PATH IS OURS. In the video a second hand steadies the rail frame.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import MU, catch, loose
from tools.run import SIMS

PIVOT, SEAT, FOOT = .0050, .0022, .0060                  # as in models/computer_and_blender.py
IN_HAND = np.array([[0, 0, 1.], [1, 0, 0], [0, 1, 0]])   # the frame's axes in the hand: x along the hand's y, y away from the fingers, its face to the hand's x
SPOT = np.array([-.0021, 0., -.0929])                    # where the frame's origin (middle of its lower edge, back) lies in the hand
hand = np.load(SIMS/'cpu_in_rails/cpu_in_rails.npz')['initial_hand']
H = quat_mat(hand[3:7])

scene = dict(
    title='Slide the processor in its orange frame all the way down into the two black rails of the raised holder, then fold the holder down flat onto the socket until it catches, and let go of it',
    task='cpu_in_rails', exposure=.6, holding=.0036, clearance=.5,
    objects=[
        dict(name='processor', model='cpu', at=(hand[:3]+H @ SPOT).tolist(), quat=mat_quat(H @ IN_HAND).tolist(), **loose('plastic', .13)),
        dict(name='board', model='round_board', at=[0, 0, 0], joints=dict(
            rails=dict(mass=.035, friction=.004, damping=.0008, mu=MU['plastic'], stiffness=.05, rest=np.radians(110), **catch(8., .095, near=.0175)),
            cover=dict(mass=.095, friction=.02, damping=.002, mu=MU['metal'], stiffness=.15, rest=np.radians(150)))),
        dict(name='room', model=('loft', dict(x0=-2.4, x1=2.2, y0=-2.6, y1=1.6, floor='grey', back='white', left='white')), at=[0, 0, -.76]),
    ],
    views=[dict(eye=(.22, -.34, .36), target=(0, .03, .05), fov=45), dict(eye=(-.30, .10, .25), target=(0, .03, .05), fov=40)],
)


def success(r):
    x, y, z = r.track('processor')[-1]
    up = r.frame('processor')[0][:, 2][2]
    return dict(holder_down=r.angle('board/rails') < 1.5, all_the_way_in=abs(y-FOOT) < .0015 and abs(x) < .0015, flat_on_the_socket=abs(z-PIVOT-SEAT) < .001 and up > np.cos(np.radians(1.5)),
                still=r.speed('processor') < .02, released=np.linalg.norm(r.points('processor', 'hand'), axis=1).min() > .03,
                angle=r.angle('board/rails'), y_mm=1e3*(y-FOOT), z_mm=1e3*(z-PIVOT-SEAT))
