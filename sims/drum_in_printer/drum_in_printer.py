"""Source: https://www.youtube.com/watch?v=AFn9aAriTJQ | 140–199 s | Licence: CC BY

Make an open laser printer ready: drum unit, toner cartridge, lid. a chain of three parts.

Recording: film AFn9aAriTJQ on YouTube, 140 to 199 s, licence field Creative Commons Attribution. The right hand alone turns the green drum down and lets the unit in from the back of the opening until it lies (152.6 to 159.4 s), then
sets the toner cartridge over it (160 to 163.5 s); around 197 s the lid closes. The paper feed, outlet and control panel are estimated from the closed view.

What makes it hard: the drum unit is 29 cm long and held at its middle; both end pins (8 mm) must meet their slots (10 mm) in the black side walls at once, with 1.5 mm to spare at each end, black on black and under the hand. The slots start at
the back of the opening and slant to the front, and the unit has to be turned by a quarter first. Then the cartridge, held at its middle too, goes in before the drum's handle: the rail at each end (6 mm) into its groove (8.4 mm), both ends at once. The printer is loose: whoever
bumps it moves the slots. The lid shuts flat only if both lie all the way down; one end too high looks nearly the same.

Sizes: printer 365 x 247 x 190 mm (data sheet, M102 class), the unit's length and the opening from the width of the printer in the film (within about 5 mm), drum 24 mm. Weight of unit 400 g, cartridge 300 g, printer 4.7 kg (data sheet) with its lid.
STAND-IN: slots, studs, grooves, rails and their play are ours, also the section of the cartridge and that it lies in front of the drum: the film shows the way of the parts and their ends, not the slots. No springs or contacts that push back, drum and
rollers do not turn, no catch holds the lid. The start is in the hand as in the film; the cartridge stands on the table and not in its box.
Checks on the original printer before the feed and cover changes: doing nothing 0, the path (46 s) passes, 2.5 cm aside 0 of 8, 1 mm aside 8 of 8, 2 mm 6, 3 mm 2, 5 mm 0; it passes with 13 rests of 10 s and with five of 60 s (over the slot, half in, cartridge in the air, half in, lid half shut), nothing creeps in the grip; no contact
lost; 24 of 24 paths within .5 mm pass. The path is ours.
The initial grip on the drum starts with 1.74 mm peak overlap and settles below 1 mm in 0.03 s.
The outside camera looks into the open printer from the front corner so the raised lid leaves the slots visible.
"""
import numpy as np
from engine.compile import mat_quat, quat_mat
from engine.materials import hinge, loose

SEAT, TONER = .140, (-.0750, .1202)                      # the drum's axis when the unit is home; where the middle of the cartridge's underside is then (y, z). The printer stands with its middle at the origin
START = [0., -.12, .42], 85.                             # where the drum's axis is at the start, how far the unit is turned about it
BLACK = [.318, -.09], 84.                                # the toner cartridge on the table and how it is turned


def turned(a):
    a = np.radians(a)
    return mat_quat(np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])).tolist()


scene = dict(
    title='Make the open printer ready. In the end the drum unit you are holding lies level inside with the green drum at the bottom and both ends all the way down in the slots of the black side walls, the black toner cartridge from the table lies level in front of it with both ends all the way down in their grooves, and the lid of the printer is shut flat', task='drum_in_printer', start_over='path first', exposure=.9, clearance=1.,
    holding=.0060,
    objects=[
        dict(name='unit', model=('drum_unit', dict(tilt=90.)), at=START[0], quat=turned(START[1]), **loose('plastic', .40)),
        dict(name='toner', model='black_toner', at=[*BLACK[0], .0005], yaw=BLACK[1], **loose('plastic', .30)),
        dict(name='printer', model=('drum_printer', dict(toner=True)), at=[0, 0, .0001], **loose('plastic', 4.4), joints={'lid': hinge(.30, .23, 'soft')}),
        dict(name='table', model='toast_counter', at=[0, -.02, 0]),
        dict(name='room', model='piggy_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.66, -.66, .74), target=(.05, -.02, .15), fov=47)],
)


def success(r):
    R, t = r.frame('unit'); Q, q = r.frame('printer'); S, s = r.frame('toner')
    ends = np.array([(Q.T @ (R @ np.array([x, 0, 0])+t-q)) for x in (-.147, .147)])
    M = Q.T @ R
    roll = np.degrees(np.arctan2(M[2, 1], M[1, 1]))
    low, back = 1e3*(ends[:, 2]-SEAT), 1e3*ends[:, 1]
    tips = np.array([(Q.T @ (S @ np.array([x, 0, 0])+s-q)) for x in (-.139, .139)])
    over, off, lean = 1e3*(tips[:, 2]-TONER[1]), 1e3*(tips[:, 1]-TONER[0]), np.degrees(np.arccos(np.clip((Q.T @ S)[2, 2], -1, 1)))
    lid = np.degrees(r.states[-1, r.index('printer/lid'), 13])
    return dict(drum_down=low.max() < 1.6, drum_home=np.abs(back).max() < 2.2 and abs(roll) < 4, toner_down=over.max() < 1.5 and np.abs(off).max() < 3 and lean < 3, lid_shut=lid < 1., printer_stands=r.tilt('printer') < 2, still=max(r.speed('unit'), r.speed('toner')) < .03,
                left_low_mm=low[0], right_low_mm=low[1], left_back_mm=back[0], right_back_mm=back[1], roll_deg=roll, toner_left_mm=over[0], toner_right_mm=over[1], toner_lean=lean, lid_deg=lid)
