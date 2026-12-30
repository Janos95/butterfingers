"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/REAL/success/2023-06-10/Sat_Jun_10_13%3A23%3A45_2023/recordings/MP4/20540549.mp4 | 0–5.2 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the red cup by its rim from in front of the black pot and put it down on the other side, between the pot and the pale grey dish.
Recording: DROID REAL+de601749+2023-06-10-13h-23m-45s (22 s; a person teleoperates a Franka, CC-BY 4.0).
Measured: counter, pot, pan, cup at both ends, dish and white bowl as circles in both room cameras (1 to 3 px); the direction of the cup's ear in the wrist pictures; the kitchen is grey_kitchen of
wide_pan_pull, laid on by the counter's front edge.
Guessed: weights (cup 250 g, dish 160 g, pot 1.2 kg, lid .55 kg, pan 1.15 kg), the cup's inside, glass drawn as pale plastic, towels as stiff flat pieces.
Do not run
tools.retarget on it."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP = -.148

scene = dict(
    title='Put the red cup between the black pot and the large clear glass dish', task='red_cup_between_pot_and_dish', exposure=.4,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.007, full=True, points=.005))),
    objects=[
        dict(name='kitchen', model='grey_kitchen', at=[-.2917, -.1569, TOP-.098], yaw=-4.2),
        dict(name='back', model='vitamins_back', at=[-.2917, -.1569, TOP], yaw=-4.2),
        dict(name='stand', model=('black_cart', dict(ground=TOP-.908)), at=[0, 0, 0]),
        dict(name='things', model='counter_cup', at=[0, 0, TOP]),
        dict(name='pot', model='black_pot', at=[.4331, -.0421, TOP+.0002], yaw=47.7, **loose('metal', 1.2)),
        dict(name='lid', model='pot_towels_lid', at=[.4331, -.0421, TOP+.1059], **loose('plastic', .55)),
        dict(name='pan', model='wide_frying_pan', at=[.5735, -.2972, TOP+.0002], yaw=-158.2, **loose('metal', 1.15)),
        dict(name='dish', model='clear_dish', at=[.7950, -.0320, TOP+.0002], **loose('plastic', .16)),
        dict(name='cup', model='vitamins_red_cup', at=[.3430, -.2620, TOP+.0002], yaw=-130.5, **loose('glaze', .25)),
    ],
    views=views('red_cup_between_pot_and_dish'), then=dict(seconds=1., move=[0, 0, .03]),
)


def success(r):
    cup, pot, dish, start = r.frame('cup')[1], r.frame('pot')[1], r.frame('dish')[1], r.frame('cup', 0)[1]
    way = (dish-pot)[:2]
    t = (cup-pot)[:2] @ way/(way @ way)
    aside = abs(way[0]*(cup-pot)[1]-way[1]*(cup-pot)[0])/np.linalg.norm(way)
    return dict(between=.2 < t < .8 and aside < .06, on_counter=abs(r.points('cup')[:, 2].min()-TOP) < .004 and settled(r, 'cup'), was_elsewhere=np.linalg.norm((cup-start)[:2]) > .15,
                others_stand=max(r.tilt(x) for x in ('pot', 'dish', 'pan')) < 30 and max(np.linalg.norm(r.track(x)[-1]-r.track(x)[0]) for x in ('pot', 'dish')) < .06,
                put_down=r.falls('cup') < 1.3, still=r.speed('cup') < .02, released=np.linalg.norm(r.points('cup')-r.frame('hand')[1], axis=1).min() > .03,
                cup_x=cup[0], cup_y=cup[1], dish_moved_mm=1e3*np.linalg.norm(r.track('dish')[-1]-r.track('dish')[0]))
