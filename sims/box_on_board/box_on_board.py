"""Source: https://huggingface.co/datasets/OpenDriveLab/FreeTacMan (dataset) | 0.6–7.5 s | Licence: MIT

Hang the small white box by the hook on its back on the black perforated board. FreeTacMan (OpenDriveLab, MIT), Mount_10.

A person with a gripper takes the box from the white table by its two sides (1.9 s), lifts it before the board (3.5 s), feels with it for a slot, pushes it in and lets it down (4.4 s), opens (4.9 s) and draws back.

Measured in the wrist film (a fisheye camera fitted on 1,700 slots in 19 pictures, .3 pixels): 15 slots in a row, rows 2.01 times as far apart as the slots of a row, slot .27 of that wide and .81 high, box
2.14 x 3.3 x 2.79 of it, its rim 12 mm above the middle of the slot it hangs in; feet, start of the box. The scale (18.5 mm from slot to slot, +-1.5) from the jaws' width on the box less what they show when shut
(39 mm) and from the way of the hand (17 to 18.3 mm). THE HOOK IS SEEN in pictures 122 to 128, over the rim, just before it goes in: one, in the middle of the back, .78 to .83 of the slot's width.
So .45 mm to spare on either side of it. NOT SEEN, guessed: its height (11.5 mm in a slot of 15, so 1.7 mm to spare above and below) and that it goes down 7 mm behind the board; the board's thickness (3 mm); how far
the board leans (10 degrees: by so much the hand turns between grip and slot); rows above the ninth; weights, friction. The board stands loose on its two feet, as in the film.

THE PATH IS OURS: same grip and same order; the hand leans over by 40 degrees at the grip and by 30 at the board, as in the film. Free hand: passes 0 to .5 mm beside the slot's middle and 1 mm too low to 2 mm too high, never 1 mm beside.
Checks with the Franka: 3 of 3, with six rests of 10 s, random moves near the goal 0 of 32, 25 mm off in any direction fails, no lost contacts.
"""
import numpy as np

LEAN, EDGE, LOW, PZ, PX, T, H = np.radians(10.), .0052, .0205, .0372, .0185, .003, .015      # as in models/slot_board.py
NECK, TIP = .0318, .0248                                 # on the box: underside of the hook's neck and its lower end
BOARD = (0., .300)

scene = dict(
    title='Hang the small white box upright with its back flat against the black perforated board and its hook seated in any slot. Let go.', task='ftm_mount_10', exposure=.7, clearance=.45,
    objects=[
        dict(name='box', model='hook_box', at=[-.006, .187, .0001], mass=.022, friction=.25, roll=.0005),
        dict(name='board', model='slot_board', at=[*BOARD, .0001], mass=.52, friction=.35, roll=.0005),
        dict(name='table', model='slot_white_table', at=[0, .17, 0]),
        dict(name='room', model=('loft', dict(x0=-2.2, x1=2.4, y0=-2.6, y1=1.6, floor='grey', back='white', left='white')), at=[0, 0, -.74]),
    ],
    views=[dict(eye=(.42, -.38, .55), target=(0, .24, .16), fov=50), dict(eye=(-.50, .12, .30), target=(0, .28, .16), fov=45)],
)


def on_board(p):
    """Points in the board's frame -> along its row, out behind its front face, up its face."""
    c, s = np.cos(LEAN), np.sin(LEAN)
    y, z = p[:, 1], p[:, 2]-EDGE
    return np.stack([p[:, 0], c*y-s*z, s*y+c*z], 1)


def success(r):
    R, t = r.frame('box')
    q = on_board(r.local(np.array([[0, T+.002, TIP+.002], [0, .0, NECK], [0, 0, 0], [0, -.05, 0]]) @ R.T+t, 'board'))
    tip, neck, foot, front = q
    k = round(float((neck[2]-(LOW-H/2+.0005))/PZ))
    col = tip[0]/PX
    return dict(hook_behind=tip[1] > T, in_a_slot=abs(col-round(col))*PX < .0015 and abs(col) < 7.5, let_down=0 <= k <= 10 and -.001 < neck[2]-(LOW-H/2+k*PZ) < .0025, back_on_board=abs(foot[1]) < .003,
                upright=np.degrees(np.arcsin(min(1., abs(front[2]-foot[2])/.05))) < 5 and abs(neck[0]-foot[0]) < .004, board_stands=r.tilt('board') < 3, still=r.speed('box') < .03,
                released=np.linalg.norm(r.points('box', 'hand'), axis=1).min() > .03, row=k, column=col, neck_mm=1e3*(neck[2]-(LOW-H/2+k*PZ)), tip_mm=1e3*tip[1])
