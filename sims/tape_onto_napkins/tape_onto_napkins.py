"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-12-04/Mon_Dec__4_11%3A47%3A04_2023/recordings/MP4/28451778.mp4 | 0–2.483 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put a large roll of tape, which lies near the arm, on a pile of napkins. Recording: DROID TRI+52ca9b6a+2023-12-04-11h-47m-04s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. The hand looks for the roll, closes on its wall from inside and outside (5.0 s), lifts it, carries it 35 cm over punnet and bottle, sets it on the pile and lets go (9.6 s).
Ten minutes before tape_off_napkins; the room cameras did not move by a pixel between the two, so that recording's fit is used, which is the better one (rays 1 to 5 mm apart here; the own fit put the table 1 cm
too high). Measured: roll at the start, at 7.5 s (21 cm over the table) and at the end, pile, carton with its three bottles, bottle, can, tins, punnet, cards, box with the eyes.
Not as in the recording: the pile is 9 mm lower, since the real one gives way under the roll and ours is rigid; the white paper lay as a crumpled heap left of the punnet and is here a smooth sheet on the free side of
the table, for the pair with tape_onto_paper; the card that lay there is left out; no sunlight on the table. Guesses: the roll's weight (.45 kg), undersides, print, the room around.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

T = -.0885                                               # the table against the arm's foot
PILE = .0879                                             # box and napkins together
NAPKINS, PAPER = (.628, -.184), (.550, -.490)


def table_with_tape(name, title):
    return dict(
        title=title, task=name, exposure=-.2, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.041, full=True, points=.005))),
        objects=[
            dict(name='tape', model=('dark_duct_tape', dict(height=.047)), at=[.2735, -.182, T+.0003], **loose('cloth', .45)),
            dict(name='pile', model=('white_napkin_pile', dict(step=.0066)), at=[*NAPKINS, T], yaw=-28.),
            dict(name='paper', model='paper_sheet', at=[*PAPER, T], yaw=-12.),
            dict(name='tray', model=('oat_tray', dict(shut=True)), at=[.383, -.047, T], yaw=-14.),
            dict(name='bottle', model='small_green_bottle', at=[.519, -.083, T+.0002]),
            dict(name='carton', model='green_carrier', at=[.671, .044, T], yaw=129.),
            dict(name='can', model='counter_yellow_can', at=[.755, .226, T+.0002], yaw=60.),
            dict(name='cards', model='cards', at=[.394, .102, T], yaw=27.6),
            dict(name='card', model='blue_playing_card', at=[.582, .3145, T], yaw=62.),
            dict(name='green_tin', model='lidded_tin', at=[.780, .325, T], yaw=140.),
            dict(name='orange_tin', model='orange_tin', at=[.690, .322, T], yaw=-60.),
            dict(name='eye_box', model='eye_box', at=[.852, -.065, T], yaw=0.),
            dict(name='room', model=('sun_room', dict(table=(.187, -1.240, .947, .562), turn=-10.95, window=1.20, right=-1.95)), at=[0, 0, T]),
            dict(name='stand', model='robot_stand', at=[0, 0, 0]),
        ],
        work=[[.274, -.182, T+.03], [*NAPKINS, T+PILE+.03], [*PAPER, T+.03]],
        **(dict(real={'tape': .21}) if name == 'tape_onto_napkins' else {}), views=views('tape_onto_napkins'),
    )


def laid(r, at, high):
    """The roll lies flat on what is `high` over the table, its middle within 5 cm of `at`."""
    p = r.track('tape')
    off = float(np.linalg.norm(p[-1][:2]-np.asarray(at)))
    return dict(there=off < .05, on_it=abs(p[-1][2]-(T+high)) < .006, flat=r.tilt('tape') < 5, still=r.speed('tape') < .02, put_down=r.falls('tape') < 1.3, hand_off=r.distance('hand', 'tape') > .05, off_mm=round(1e3*off, 1),
                high_mm=round(1e3*float(p[-1][2]-T), 1))


scene = table_with_tape('tape_onto_napkins', 'Put the roll of tape on the pile of napkins')


def success(r):
    return laid(r, NAPKINS, PILE+.0003)
