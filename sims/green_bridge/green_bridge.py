"""Source: https://huggingface.co/datasets/robot-lev/fmb_multi | episode 800, 0.1–29.8 s | Licence: CC BY 4.0

FMB, Luo et al. A Franka lays the bridge on the black stand and takes it again
from above its crown to fit it over the yellow rail. The film ends with the grip
still closed. Here it lets go and withdraws.

Estimates from both side views against the 120 mm stand of regrip_red_peg:
bridge 160 x 110 x 30 mm, neck 60, opening 40, board 210 x 270 mm.
Slot depth 45 mm and play 2 mm per side estimated by analogy with FMB board 2.
Printed plastic masses, friction, layout and hand path estimated. The bolted
stand, bin and lab come from regrip_red_peg. The other pieces are loose.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose
from tools.run import path


def pitch(degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


X, Y = .500, -.166
FLAT = np.array([.495, .152, .0152])
STAND = np.array([.652, .052, 0.])

scene = dict(
    title='Stand the green bridge upright over the yellow bar and seat both feet all the way into the middle slot of the red board. Leave the yellow bar in the blue and purple forks and let go. You can use the black stand to change grip.',
    task='green_bridge', exposure=.9,
    objects=[
        dict(name='bridge', model='fmb_green_bridge', at=FLAT.tolist(), quat=mat_quat(pitch(90)), **loose('plastic', .085)),
        dict(name='board', model='fmb_red_board', at=[X, Y, .0001], **loose('plastic', 1.0)),
        dict(name='purple', model='fmb_fork', at=[X, Y-.080, .0053], **loose('plastic', .080)),
        dict(name='blue', model=('fmb_fork', dict(blue=True)), at=[X, Y+.080, .0053], **loose('plastic', .080)),
        dict(name='bar', model='fmb_rail', at=[X, Y, .0505], **loose('plastic', .066)),
        dict(name='stand', model='black_stand', at=(STAND+[.060, 0, 0]).tolist(), yaw=90),
        dict(name='bin', model='grey_bin', at=[0, 0, 0]),
        dict(name='lab', model='peg_assembly_lab', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.50, -.575, .40), target=(.524, -.046, .030), fov=52),
           dict(eye=(.548, .49, .36), target=(.542, -.008, .015), fov=52)],
)


def demo():
    down = pitch(0)
    # Carry the flat piece by the sides of its neck and lower its toes
    # between the two walls of the stand.
    take = np.array([.495, .077, .0155])
    lean = pitch(50.8)
    put = pitch(-39.2)
    foot = STAND+[0, .06673, .01862]
    lay = foot+lean[:, 2]*.075+[0, 0, .002]
    # Take it along its own vertical axis so the fingers clear the board.
    lean = pitch(49.7)  # measured after the feet settle on their bevels
    grip = STAND+[0, .0655, .018]+lean[:, 2]*.087
    over = np.array([X, Y, .087])
    lift = np.array([0, 0, .104])
    return path([
        (0, take+lift, down, .079), (.4, take+lift, down, .079),
        (1.2, take, down, .079), (1.5, take, down, .079),
        (1.85, take, down, .056), (2.15, take, down, .056),
        (3., take+lift, down, .056), (4.3, lay+lift, put, .056),
        (5.2, lay, put, .056), (5.5, lay, put, .056),
        (5.9, lay, put, .079), (6.2, lay, put, .079),
        (7., lay+.105*put[:, 2], put, .079),
        (8., STAND+[0, .015, .225], down, .079),
        (9., grip+.092*lean[:, 2], lean, .079),
        (9.9, grip, lean, .079), (10.2, grip, lean, .079),
        (10.55, grip, lean, .056), (10.85, grip, lean, .056),
        (11.7, grip+lift, lean, .056),
        (13.3, over+[0, 0, .145], down, .056),
        (14., over+[0, 0, .064], down, .056),
        (15., over+[0, 0, .006], down, .056),
        (15.3, over+[0, 0, .006], down, .056),
        (15.7, over+[0, 0, .006], down, .079),
        (16., over+[0, 0, .006], down, .079),
        (17., over+[0, 0, .140], down, .079),
    ])


def success(r):
    R, t = r.frame('bridge')
    feet = r.local(np.array([[-.05, 0, 0], [.05, 0, 0]]) @ R.T+t, 'board')
    B, b = r.frame('bar')
    ends = r.local(np.array([[0, -.080, .015], [0, .080, .015]]) @ B.T+b, 'board')
    return dict(seated=np.max(np.abs(feet[:, 2]-.005)) < .005,
                in_slot=np.max(np.abs(feet[:, 1])) < .005 and abs(feet[:, 0].mean()) < .005,
                upright=r.tilt('bridge') < 8,
                bar_in_place=np.max(np.abs(ends-[[0, -.080, .065], [0, .080, .065]])) < .010,
                released=r.released('bridge'), still=r.speed('bridge') < .025,
                feet_mm=float(feet[:, 2].max()*1000))
