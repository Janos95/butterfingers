"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-12/Thu_Oct_12_16%3A41%3A50_2023/recordings/MP4/28451778.mp4 | 0–2.08 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the yellow block into the wooden crate. Recording: DROID TRI+30510ef3+2023-10-12-16h-41m-50s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

8.3 s: the jaws close on the two ends of the lying block (59 mm apart), it goes up by 10 cm and 20 cm back to the crate; 11.4 s: it is let go 3 cm above the floor of the crate, falls and lies.
Measured with both room cameras (their lines of sight pass 1 to 3 mm from each other): block 27 x 59 x 29 mm, crate 127 x 123 x 63 mm, yellow peg, two cubes, paper cup, bowl, plate, table's edges.
Guesses: walls of the crate (6 mm), all weights, table's underside, room (that of flap_open, filmed 4 hours before in the same place). Left out: a third cube with letters far behind, a paper napkin, clear lids and a tape beside the
crate, small things at the far ends; the window wall and the dark glass wall of the borrowed room stand at swapped ends; the gravel in the bowl is one solid heap.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = .0130
THINGS = [                                               # what only stands there: model, options, place, turn
    ('crate_orange_bowl', {}, (.7628, .3578, .0002), 0), ('bean_plate', {}, (.5207, -.2527, .0002), 0), ('crate_small_pot', {}, (.7187, -.1400, .0002), -10),
    ('crate_sheet', dict(size=(.076, .076), thick=.007), (.6936, -.2350, .0002), 12), ('crate_sheet', dict(size=(.085, .054), thick=.0005, rgb=(.62, .58, .56)), (.5640, .1500, .0002), 112),
    ('heart', {}, (.5407, .2403, .0002), 200), ('dark_pen', {}, (.8050, .2140, .0062), -5)]


def scene_of(task, title, **more):
    """The desk of the recording, for this sim and its sisters."""
    on = lambda x, y, up=.0002: [x, y, round(TOP+up, 4)]
    return dict(
        title=title, task=task, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.059, full=True, points=.005))),
        objects=[
            dict(name='block', model='crate_block', at=on(.7379, .0958), yaw=56.4, **loose('wood', .030)),
            dict(name='crate', model='crate', at=on(.5640, .0237), yaw=12.5, **loose('wood', .16)),
            dict(name='peg', model='painted_peg', at=on(.6900, -.0050), **loose('wood', .022)),
            dict(name='green', model=('crate_block', dict(size=(.028, .028, .028), rgb=(.0, .42, .27))), at=on(.6047, .2938), yaw=25.8, **loose('wood', .014)),
            dict(name='red', model=('crate_block', dict(size=(.028, .028, .029), rgb=(.74, .05, .03))), at=on(.4167, -.2289), yaw=20.3, **loose('wood', .014)),
            dict(name='cup', model='swirl_cup', at=on(.4470, .0880), **loose('paper', .012)),
            dict(name='table', model=('sorter_table', dict(x0=.190, x1=.955, y0=-1.20, y1=.905)), at=[0, 0, TOP]),
            dict(name='things', model=('crate_desk_things', dict(items=THINGS)), at=[0, 0, TOP]),
            dict(name='stand', model=('robot_stand', dict(ground=-.727)), at=[0, 0, 0]),
        ],
        views=views(task), **more)


scene = scene_of('yellow_block_in_crate', 'Put the yellow block into the wooden crate')


def success(r):
    R, p = r.frame('crate')
    q = (r.points('block')-p) @ R
    return dict(in_crate=np.abs(q[:, 0]).max() < .0615 and np.abs(q[:, 1]).max() < .0600 and q[:, 2].min() > .002, on_its_floor=q[:, 2].min() < .012, crate_stays=np.linalg.norm(p-r.frame('crate', 0)[1]) < .06 and r.tilt('crate') < 30,
                others_stay=max(np.linalg.norm(r.frame(n)[1]-r.frame(n, 0)[1]) for n in ('peg', 'cup')) < .06 and r.tilt('peg') < 30 and r.tilt('cup') < 30,
                put_down=r.falls('block') < 1.3, still=r.speed('block') < .05, let_go=np.linalg.norm(r.points('block')-r.frame('hand')[1], axis=1).min() > .02)
