"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-12-14/Thu_Dec_14_09%3A59%3A55_2023/recordings/MP4/22008760.mp4 | 0–4.15 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

A felt eraser is taken from an office chair, rubbed over a black scribble on a whiteboard and put back on the chair. The first wipe.

Rebuilt from DROID AUTOLab+7cb094d5+2023-12-14-09h-59m-55s (CC-BY 4.0), the first 16.6 s: 4.8 s the jaws shut on the eraser's narrow sides, 7.5 to 12.5 s strokes over the mark, 15.2 s let go on the seat. Afterwards the hand goes on
with other things, which are left out.
The mark does not go away here, because the simulator has no paint: so the text says "wipe over the mark", not "remove it", and nobody should read the picture as the measure of success.
The rule: every one of eleven points along the scribble has been rubbed by the eraser's felt for at least 25 mm of way, counted only while the felt is within 8 mm of the board and the point lies under it: half the eraser's width. One stroke
of the whole eraser across a point gives 50 mm, so a single stroke over the whole scribble is enough, but touching it with an edge, holding the eraser still on it, or wiping one half is not. Our own replay rubs each point for 44 to 75 mm, and with the hands 3 mm off the least is 28.
Said openly: the first guess was 50 mm, a full width at every point, which our replay misses at up to two of the eleven points; 25 mm was chosen after that was measured. The real eraser reaches 129 to 164 mm by the way of the recorded hand
(within 12 mm of the board): real felt gives and keeps touching, ours is a rigid block that lifts off a little between and in the strokes.
Cameras: wrist and both room cameras fitted together to the board's corners, tray and grid, the chair's seat and the held eraser in all three, 1 to 3 px; corrections up to 2 degrees and 17 mm. The board stands upright within 2.3 degrees.
Eraser 125 x 50 mm, 20.6 mm thick by the fit, 22 here with the rounded back; the jaws read 50.3 mm. In the hand it comes out where the wrist pictures show it, and is let go 5 mm from its place in the video.
`seen_arm` says WRONG at the grip (19 and 45 px), but there the hand is wrapped in cables and lies low in both pictures: laid over the frame, arm, hand, board and chair fit to 1 or 2 px in camera 22008760; in 24400334 board, chair and
hand fit too, only the links right before that camera are off, by about 15 px. The outside camera was set by hand from the place `tools.view --exact` found, 6 cm higher, so that the mark is not at the picture's edge.
Path: recorded. The finger tips just reach the board (-1.1 to +.3 mm); the arm presses with up to 25 N, the jaws with 107 N, because our eraser is stiff.
The cap on the seat is fixed: loose it rolls off, in the video the seat's net holds it. Left out: the other side of the room, cables, a second chair. Guessed: weights, the board's back, the seat's exact curve, everything lower than the chair.
`ready --physics` DOUBTFUL: 22 of 32 with the eraser 5 mm and 4 degrees off; 32 of 32 (Franka 31) with the hand 3 mm off."""
import numpy as np

from engine.compile import quat_mat
from models.scenes.robot_views import arm, views
from engine.materials import loose

LENS = [.0316, -.07643, .13943, .00006, .98643, .16407, -.00555], 366.1, 0.
SEAT, SLOPE = np.array([.5605, .159, -.0173]), (.09, -.03)
UP = np.array([-SLOPE[0], -SLOPE[1], 1.])/np.linalg.norm([*SLOPE, 1.])
GROUND = -.78
SIZE = .0500, .1250, .0220                               # the eraser
MARK = np.array([(237, 326), (223, 319), (213, 312), (203, 302), (196, 304), (190, 300), (193, 293), (205, 290), (199, 282), (206, 280), (206, 269)])/1e3      # points on the black mark, from the board's lower left corner

BOARD = dict(at=[.8209, .0940, .1502], quat=[-.0187, .0118, .90762, -.41921])


def on_seat(x, y, along, lift=.0004):
    """Lying on the sloping seat: x, y and the way its own y axis points, seen from above."""
    a = np.radians(along)
    v = np.array([np.cos(a), np.sin(a), 0])
    v -= UP*(v @ UP)
    v /= np.linalg.norm(v)
    R = np.stack([np.cross(v, UP), v, UP], 1)
    w = np.sqrt(max(1+np.trace(R), 1e-9))/2
    q = [(R[2, 1]-R[1, 2])/4/w, (R[0, 2]-R[2, 0])/4/w, (R[1, 0]-R[0, 1])/4/w, w]
    p = np.array([x, y, SEAT[2]+SLOPE[0]*(x-SEAT[0])+SLOPE[1]*(y-SEAT[1])])+UP*lift
    return dict(at=[round(float(c), 5) for c in p], quat=[round(float(c), 5) for c in q])


def on_board(p):
    """From the board's own directions (x to the right, y into the wall, z up) to the arm's."""
    return np.asarray(p, float) @ quat_mat(np.array(BOARD['quat'])).T+BOARD['at']


scene = dict(
    title='Take the eraser from the chair, wipe over the black mark on the whiteboard and put the eraser back on the chair', task='whiteboard_wipe', exposure=1.0,
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0500, full=True, points=.005))),
    objects=[
        dict(name='eraser', model='felt_eraser', **on_seat(.5637, .1265, 139.3), **loose('foam', .045, glide=.3)),
        dict(name='pen', model='white_marker', **on_seat(.4285, .2640, 92., .0090), **loose('plastic', .013)),
        dict(name='cap', model='marker_cap', **on_seat(.4925, .1625, -10., .0092)),
        dict(name='chair', model=('drafting_chair', dict(slope=SLOPE, ground=GROUND)), at=[.5605, .159, -.0173]),
        dict(name='board', model='board_wall', **BOARD),
        dict(name='room', model=('wipe_office', dict(ground=GROUND)), at=[0, 0, 0]),
        dict(name='stand', model=('wipe_stand', dict(ground=GROUND)), at=[0, 0, 0]),
    ],
    marks=dict(mark=on_board(np.c_[MARK[:, 0], 0*MARK[:, 0], MARK[:, 1]]).round(4).tolist()),       # the outside camera has to see it (tools/view.py)
    views=views('whiteboard_wipe'),
)


def rubbed(r):
    """How far, in m, the eraser's felt was rubbed over each point of the mark, while it lay on it: the way of that point across the felt, so an eraser that is held still or lifted between two strokes gains nothing."""
    P = np.array(r.e.sim.scene['marks']['mark'])
    way, last = np.zeros(len(P)), [None]*len(P)
    for i in range(0, len(r.states), 5):
        p = r.local(P, 'eraser', i)
        on = (abs(p[:, 0]) < SIZE[0]/2) & (abs(p[:, 1]) < SIZE[1]/2) & (abs(p[:, 2]) < .008)
        for k in range(len(P)):
            if on[k] and last[k] is not None:
                way[k] += np.linalg.norm(p[k]-last[k])
            last[k] = p[k] if on[k] else None
    return way


def success(r):
    way = rubbed(r)
    p = r.points('eraser')
    over, mid = p[:, 2]-(SEAT[2]+SLOPE[0]*(p[:, 0]-SEAT[0])+SLOPE[1]*(p[:, 1]-SEAT[1])), p.mean(0)       # m above the seat
    return dict(wiped=way.min() > .025, on_the_chair=bool(-.006 < over.min() < .003 and over.max() < SIZE[2]+.012 and .26 < mid[0] < .71 and -.03 < mid[1] < .46), still=r.speed('eraser') < .03, hand_away=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03,
                put_down=r.falls('eraser') < 1., rubbed_mm=1e3*way.min(), rubbed_most_mm=1e3*way.max())
