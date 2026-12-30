"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0021/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=15299.400,15310.800 | 15299.400–15310.800 s | Licence: CC BY 4.0

Put a file box upright into an open magazine rack. Recording: hifi4_put_the_file_box_into_the_file_rack__0021_1122, left hand, 11.4 s, TABLE_Z .6147.

0 to 1.5 s   the hand already holds the yellow A4 box by its spine, 18.6 cm above its lower end, away from the desk
to 5 s       it carries the box over the desk, behind the blue rack's low front
to 6.9 s     it lowers the box between the side walls down to the floor of the rack; the box swings upright in the grip
7.6 s        it lets go and goes back towards the person

Measured by a fit of 90 clicks in 4 head and 8 wrist frames, about 2 px: rack 80.7 (+-1.2) x 256 (+-5.5) x 295 mm (+-5), its front 121 mm high; box 35.8 (+-.9) x 233.6 (+-6) x 318 mm (+-4), taken 235.5 deep
(A4); so about 20 mm of air on each side and 16 mm lengthwise. Desk 73.5 cm high. The walls of the rack (2.2 mm frame, 1.4 mm mesh) and all weights are guesses: box .35 kg with a few sheets, rack .33 kg.

NOT FINISHED: the real box is hollow and its broad walls give 5 to 7 mm in all under the jaws (recorded gap 28 mm), and it swings in the soft grip. Here it is one stiff body of the true outside size.
Until then the recorded path does not pass: the box keeps its tilt of the start in the jaws.
The Franka's path is worked out by hand, not recorded: lift, turn the box upright, over the rack, down, open, back. It passes three times of three, 32 of 32 with the hand up to 3 mm off, and with eight rests of 10 s.
Left out: people, and what stands in the room beyond 2 m. The rack stands loose on the desk and may be nudged; it must stay on its foot.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import loose
from tools.run import SIMS

GROUND, YAW = -.735, -13.9                               # floor; the rack's turn on the desk
RACK, DESK_YAW = np.array([-.0492, .3708, .0002]), -9.4
WIDE, DEEP, TALL = .0358, .2355, .3180                   # the box
UP, BACK = .186, .052                                    # the hand holds it so far above its lower end, its spine so far behind the middle of the pads
hand = np.load(SIMS/'file_box_in_rack/file_box_in_rack.npz')['initial_hand'].astype(float)
R = quat_mat(hand[3:7])
TURN = R @ np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])  # the box's own axes (across, away from the spine, up) in the world
BOX = hand[:3]+R @ [0, -UP, BACK]

scene = dict(
    title='Put the yellow file box upright into the blue file rack', task='hifi4_put_the_file_box_into_the_file_rack__0021_1122', exposure=.9, holding=WIDE, back=.018,
    objects=[
        dict(name='box', model=('pale_file_box', dict(width=WIDE, depth=DEEP, height=TALL)), at=BOX.tolist(), quat=mat_quat(TURN).tolist(), **loose('plastic', .35)),
        dict(name='rack', model='file_rack', at=RACK.tolist(), yaw=YAW, **loose('plastic', .33)),
        dict(name='desk', model='file_white_desk', at=[-.388, .390, 0], yaw=DESK_YAW),
        dict(name='notebook', model='grey_notebook', at=[-.640, .605, .0002], yaw=-60),
        dict(name='book', model='newspaper_book', at=[-.470, .776, .0002], yaw=-1),
        dict(name='sunflower', model='sunflower_pot', at=[-.655, 1.150, .0002], yaw=20),
        dict(name='plant', model=('leafy_plant', dict(r=.022, height=.040, leaves=14)), at=[.034, 1.03, .0002]),
        dict(name='chair', model=('shell_chair', dict(rgb=(.020, .050, .170))), at=[.545, .93, GROUND], yaw=100),
        dict(name='chair2', model='office_chair', at=[-1.17, 1.18, GROUND], yaw=62),
        dict(name='chair3', model='office_chair', at=[-1.36, .44, GROUND], yaw=78),
        dict(name='room', model='blinds_office_turned', at=[-.10, 1.47, GROUND], yaw=DESK_YAW),
    ],
    views=[dict(eye=(.75, -.35, .75), target=(-.05, .35, .10), fov=55), dict(eye=(-.75, -.15, .65), target=(-.05, .35, .10), fov=55)],
)


def success(r):
    p, q = r.points('box', 'rack'), r.points('rack')
    return dict(in_rack=bool(np.abs(p[:, 0]).max() < .0405 and p[:, 1].min() > 0 and p[:, 1].max() < .256), on_its_floor=p[:, 2].min() < .012, upright=abs(r.frame('box')[0][2, 2]) > .97,
                rack_stands=r.tilt('rack') < 5 and -.003 < q[:, 2].min() < .012, still=r.speed('box') < .02, released=np.linalg.norm(r.points('box')-r.frame('hand')[1], axis=1).min() > .05)
