"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-29/Mon_Jan_29_14%3A25%3A55_2024/recordings/MP4/28451778.mp4 | 0–2.883 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID TRI+52ca9b6a+2024-01-29-14h-25m-55s: a square glass spice jar with a steel lid is lifted out of a small steel saucepan, swung over the table and stood beside the towel.

4.5 s the jaws shut on the jar's lid, 5 to 9.4 s carried, up to 14 degrees crooked, 9.5 s it touches the table, is pushed 6 cm along it and stands at 11.3 s, the jaws open and the hand goes up.
Measured in both room cameras (those of 13h38, the same places, its fit): jar (lid 43 mm wide, 101 mm high, 40 mm square), pan, big lid, table, all other things; the jar ends 1 cm from where the video shows it.
DROID reads 44 mm in the jaws, the jar's lid is 43. Guessed: weights (jar .16 kg with some powder, pan .55 kg), the jar's turn at the start (from the end and the hand's turning), what the big lid lies on
(it floats 37 mm over the table in both cameras; a small bowl is put under it). The glass is drawn pale and solid.
Tuned: `back`. The recording holds the jar's lid 13 to 30 mm above the finger tips; the Franka's pads end at 21 mm, so its hand stays 4 mm back (with 8 the jar fell over when let go). No physics value was tuned."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from models.scenes.dining_room import TOP, cloth, room

PAN, JAR = (.4696, -.0333), (.4879, -.0400)

scene = dict(
    title='Take the spice jar out of the saucepan and stand it on the table', task='spice_from_pan', exposure=.5, back=.004,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0432, full=True, points=.005))),
    objects=[
        dict(name='pan', model='dining_saucepan', at=[*PAN, TOP+.0002], yaw=-68.4, **loose('metal', .55)),
        dict(name='jar', model='square_glass_jar', at=[*JAR, TOP+.0038], yaw=20., **loose('metal', .16)),
        dict(name='under', model=('yellow_small_bowl', dict(r=.045, height=.0310)), at=[.599, .2007, TOP+.0002]),
        dict(name='lid', model='steel_pan_lid', at=[.5991, .2007, TOP+.0368], yaw=35),
        dict(name='cup', model='plastic_cup', at=[.659, -.218, TOP+.0002]),
        dict(name='straw', model='dining_straw', at=[.655, -.222, TOP+.0032]),
        dict(name='bottle', model='clear_water_bottle', at=[.832, .238, TOP+.0002]),
        dict(name='key', model='brass_key', at=[.803, -.057, TOP], yaw=20),
        dict(name='tongs', model='black_tongs', at=[.397, -.540, TOP], yaw=48.3),
        dict(name='roll', model='white_tape_roll', at=[.377, -.405, TOP+.0002], yaw=-40),
        dict(name='napkin', model='napkin_fork', at=[.470, -.790, TOP], yaw=116),
        cloth(((.715, -.250), (.630, -.302), (.560, -.396), (.549, -.460), (.612, -.538), (.690, -.545), (.752, -.572), (.800, -.575), (.862, -.540), (.850, -.430), (.800, -.350), (.760, -.280)), (.700, -.410), h=.085, seed=4),
        *room(),
    ],
    views=views('spice_from_pan'),
)


def success(r):
    jar, turn = r.points('jar'), r.frame('jar')[1]
    low = jar[:, 2].min()
    side = np.hypot(*(jar[:, :2]-r.frame('pan')[1][:2]).T).min()
    hand = np.linalg.norm(jar-r.frame('hand')[1], axis=1).min()
    return dict(on_the_table=TOP-.003 < low < TOP+.003, upright=r.tilt('jar') < 4, out_of_the_pan=side > .0775, pan_stands=r.tilt('pan') < 30, put_down=r.falls('jar') < 1., still=r.speed('jar') < .02 and r.speed('pan') < .02, released=hand > .02,
                side_mm=1e3*side, hand_mm=1e3*hand, x_mm=1e3*turn[0], y_mm=1e3*turn[1])
