"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-11-22/Wed_Nov_22_17%3A19%3A21_2023/recordings/MP4/23804457.mp4 | 0–2.52 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Carry the hand soap across the sink and stand it in front of the sponge.
Recording: DROID WEIRD+5a211037+2023-11-22-17h-19m-21s (a person teleoperates a Franka, CC-BY 4.0).

10.1 s: the fingers shut on the pump of the soap bottle (30 mm) at the right of the sink, lift it 5 cm, carry it 64 cm to the left over the sink and stand it on the counter in front of the dish rack at 23.5 s, 18 cm from the sponge.
Measured with both room cameras (outline on the arm within 1 to 2 px): foot and top of the soap bottle at the start, its foot at the end, the big bottle's foot and the sink's front corners (rays within 0.4 to 6 mm); what lies on the counter then on its plane.
The counter falls by 22 mm a metre to the left as the arm sees it (the arm leans): foot of the bottle at start and end, same grip, 17 mm lower.
Path and cameras are turned level by that much.
Sponge: 5 to 9 mm lower than the rays say.
Which way the pump's nozzle points is read from its width in both pictures (along the bottle's wide side, across the jaws).
Counter, sink, taps, stove: drawn anew after the pictures (1 to 3 cm); rack, sponge, rice box and kettle are the models of box_side, filmed 4 minutes earlier.
Rack, rice box and kettle are fixed.
Guesses: the weights (soap 280 g, big bottle 500 g, sponge 20 g), friction by material, the rack's contents.
Left out: the fork, the box and paper on the stove, sockets, the room behind."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP, O, YAW = .071, (.3658, -.1545), -5.6                 # the counter's top; the middle of the sink's front edge; the way along the counter


def at(x, y, z=0.):
    """x to the wall, y to the left along the counter, both from the middle of the sink's front edge."""
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    return [float(O[0]+c*x-s*y), float(O[1]+s*x+c*y), TOP+z]


SPONGE = at(.0975, .485)

scene = dict(
    title='Carry the pump soap bottle across the sink and stand it next to the sponge', task='soap_bottle_by_sponge', exposure=.55, start_over='path first',
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.029, full=True, points=.005))),
    objects=[
        dict(name='soap', model='flat_soap_bottle', at=[.6153, -.4931, TOP+.0002], yaw=115, **loose('plastic', .28)),
        dict(name='sponge', model='wicker_sponge', at=[SPONGE[0], SPONGE[1], TOP+.0002], yaw=34.4+YAW, **loose('foam', .02)),
        dict(name='dish_soap', model='flat_dish_soap', at=at(.150, -.405, .0002), yaw=20, **loose('plastic', .50)),
        dict(name='rack', model=('wicker_dish_rack', dict(with_props=False, full=True)), at=at(.410, .376, .0049), yaw=YAW),
        dict(name='rice_box', model='rice_box', at=at(.030, .650, .0517), quat=[-.7071, 0., 0., .7071]),
        dict(name='kettle', model='wicker_kettle', at=at(.385, .840, .0002), yaw=-60),
        dict(name='counter', model='dark_counter', at=at(0, 0), yaw=YAW),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('soap_bottle_by_sponge'),
)


def success(r):
    p, q = r.frame('soap')[1], r.frame('sponge')[1]
    return dict(beside=np.linalg.norm((p-q)[:2]) < .25, on_counter=abs(p[2]-TOP) < .004, stands=r.tilt('soap') < 4, others_stay=all(np.linalg.norm((r.track(n)[-1]-r.track(n)[0])[:2]) < .06 for n in ('sponge', 'dish_soap')),
                put_down=r.falls('soap') < 1.3, still=r.speed('soap') < .05, let_go=np.linalg.norm(r.points('soap')-r.frame('hand')[1], axis=1).min() > .02)
