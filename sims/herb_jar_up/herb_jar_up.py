"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-09/Thu_Nov__9_13%3A46%3A44_2023/recordings/MP4/20252535.mp4 | 0–3 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Stand up the lying jar of herbs on the cutting board. Recording: DROID TRI+52ca9b6a+2023-11-09-13h-46m-44s (13 s, a person teleoperates a Franka, CC-BY 4.0).

What happens: a glass jar of bay leaves lies on a white cutting board that bridges the right grate of a gas range. The jaws close on its steel cap at 4.9 s (45 mm), tip it up by 93 degrees and let go at 10.9 s, 7 cm nearer to the robot; it stands.

Measured in both room cameras: the board's corners, the jar's cap and bottom, the right grate; the cap's width from the closed gripper. The range is white_gas_range (the same white range as in steel_bowls_spoon), its place fitted to the grates.
Guessed: weight (170 g), the paper carton and the bottle on the left grate (within 2 cm), the masher at the back is left out. Glass and leaves are drawn as one solid body.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

DECK, YAW, MID = .0425, -13.5, (.5370, .1430)               # the enamel between the grates: its height, the turn of the range, the point in the middle
C, S = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
BOARD = DECK+.0318+.0080                                    # the cutting board's top
CAP, FOOT = np.array([.4480, -.0032]), np.array([.5350, -.0430])
RIM, END = np.array([.5690, -.1320]), np.array([.6350, -.0480])          # the paper cup that lies there


def on(u, v, z):
    """Point given in the frame of the range."""
    return [float(MID[0]+C*u-S*v), float(MID[1]+S*u+C*v), z]


def lying(cap, foot, thick, thin, length):
    """Quaternion (xyzw) of a thing with its axis z along foot -> cap on a flat top, its cap thicker than its body."""
    d = (cap-foot)/np.linalg.norm(cap-foot); up = (thick-thin)/length
    z = np.array([*(d*np.sqrt(1-up*up)), up]); q = np.array([-z[1], z[0], 0, 1+z[2]])      # shortest turn from (0, 0, 1) to z
    return [float(x) for x in q/np.linalg.norm(q)]


scene = dict(
    title='Stand the lying jar of herbs upright on the white cutting board', task='herb_jar_up', exposure=-.2,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0450, full=True, points=.005))), then=dict(seconds=1., move=(0, 0, 0)),
    objects=[
        dict(name='jar', model='herb_jar', at=[*(float(x) for x in CAP-(CAP-FOOT)/np.linalg.norm(CAP-FOOT)*.100), BOARD+.0207], quat=lying(CAP, FOOT, .0225, .0205, .080), **loose('glass', .17)),
        dict(name='board', model='cutting_board', at=on(.0256, -.1735, DECK+.0318), yaw=YAW),
        dict(name='cup', model='dotted_cup', at=[.6350, -.0480, BOARD+.0310], quat=lying(RIM, END, .0450, .0290, .114)),
        dict(name='carton', model='cup_carton', at=on(.085, .170, DECK+.0318), yaw=YAW),
        dict(name='bottle', model='clear_water_bottle', at=on(.085, .222, DECK+.0318+.0162), yaw=20),
        dict(name='bowl', model=('wide_bowl', dict(r=.0625, foot=.0420, height=.0520, rgb=(.14, .60, .80))), at=on(-.080, .098, DECK+.0318)),
        dict(name='range', model=('white_gas_range', dict(finger_top=.0312, tip_top=.0300)), at=[*MID, DECK], yaw=YAW),
        dict(name='room', model='stove_room', at=[*MID, DECK], yaw=YAW),
        dict(name='shelves', model='spice_shelves', at=[*MID, DECK], yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=DECK-.905)), at=[0, 0, 0]),
    ],
    views=views('herb_jar_up'),
)


def success(r):
    x, y, z = r.frame('jar')[1]
    u, v = C*(x-MID[0])+S*(y-MID[1])-.0256, -S*(x-MID[0])+C*(y-MID[1])+.1735
    hand = np.linalg.norm(r.points('jar')-r.frame('hand')[1], axis=1).min()
    return dict(upright=r.tilt('jar') < 5, on_the_board=abs(u) < .2035 and abs(v) < .138 and abs(z-BOARD) < .004, put_down=r.falls('jar') < 1.3, still=r.speed('jar') < .03, released=hand > .03,
                tilt=r.tilt('jar'), u_mm=1e3*u, v_mm=1e3*v, low_mm=1e3*(z-BOARD), falls=r.falls('jar'), hand_mm=1e3*hand)
