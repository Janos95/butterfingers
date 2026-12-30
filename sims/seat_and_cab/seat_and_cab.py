"""Source: https://assembly-101.github.io/ (dataset) | 249–262 s | Licence: CC BY-NC 4.0

Put the seat block of a toy backhoe onto the studs of its chassis and the yellow cab over it.

Recording: Assembly101 (CC BY-NC 4.0), toy c04a, nusar-2021_action_both_9015-c04a_9015_user_id_2021-02-02_164257, 249 to 262 s: the block goes onto the front studs, is taken off again,
goes onto the rear ones, then the cab goes over it. In nusar-2021_action_both_9073-c04a_9073_user_id_2021-02-11_142611 another person puts the same block in the wrong place ten times, 185 to 922 s, before it is right.

World: chassis at the origin, x to its slotted front end (turned by CHASSIS degrees), table at z = 0. The chassis has two equal groups of four hollow studs; four pins inside the hollow block go into one group. The block fits on both
groups and both ways round and looks finished each time. Only on the rear group, looking forward, does the cab go down over it with its bonnet at the closed end: the windscreen slopes, the back of a seat that looks backward is in its way.
Pins and studs are out of sight as soon as the block is over them. Half a stud beside its place (6 mm) the block lies flat too, with the pins between the studs: that is wrong.

Measured in the films (1280 x 720, about 1.2 mm a pixel; ruler: width of the fingers, so +-10 %): chassis 125 x 44 x 40, groups 32.5 apart, studs 13 apart and 4.5 high, block 44 x 48 x 38, cab with bonnet 84 x 56 x 52.
Assumed, never seen: pins 3.4 in holes of 4.0 (.3 mm of play all round), cab around block with .5 mm. Plainer than in reality: shapes of cab and seat. Left out: tools, screws, the drawing on the table. THE PATH IS OURS.
"""
import numpy as np

from engine.materials import loose

CHASSIS, SEAT, CAB = (.0, .0, -17.), (-.135, -.055, 38.), (-.110, .115, 64.)          # x, y, direction on the table
REAR = -.030                                                                          # the rear group on the chassis
put = lambda name, model, p, z=0., **kw: dict(name=name, model=model, at=[p[0], p[1], z], yaw=p[2], **kw)

scene = dict(
    title='Put the grey seat onto four studs of the black toy chassis and the yellow cab over it, both all the way down. The seat looks towards the four studs that stay free, at the slotted end', task='seat_and_cab', exposure=.9,
    objects=[
        put('chassis', 'truck_chassis', CHASSIS, **loose('plastic', .070)),
        put('seat', 'truck_seat', SEAT, **loose('plastic', .022)),
        put('cab', 'yellow_cab', CAB, **loose('plastic', .035)),
        put('boom', 'truck_boom', (.155, -.055, 35.), **loose('plastic', .030)),
        put('wheel_1', 'truck_wheel', (.200, .055, 0.), **loose('rubber', .020)), put('wheel_2', 'truck_wheel', (.245, .035, 0.), **loose('rubber', .020)),
        put('bumper', 'truck_bumper', (.085, .115, 25.), **loose('plastic', .010)),
        dict(name='table', model='truck_table', at=[0, 0, 0]), dict(name='light', model='bobbin_lamps', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.10, -.42, .34), target=(-.02, .01, .02), fov=44), dict(eye=(-.02, -.10, .52), target=(-.02, .02, 0), fov=46)],
)


def success(r):
    R, p = r.frame('chassis')
    out = {}
    for n, z, near in (('seat', .040, .0007), ('cab', .040, .0016)):
        A, q = r.frame(n)
        d, B = R.T @ (q-p)-np.array([REAR, 0, z]), R.T @ A
        out[f'{n}_in_its_place'] = bool(np.hypot(d[0], d[1]) < near and B[0, 0] > .995)
        out[f'{n}_all_the_way_down'] = bool(abs(d[2]) < .0012 and B[2, 2] > .9994)
        out[f'{n}_up_mm'] = 1e3*float(d[2])
    return dict(**out, chassis_flat=bool(R[2, 2] > .999), still=max(r.speed(n) for n in ('seat', 'cab', 'chassis')) < .02, released=bool(r.distance('hand', 'cab') > .05))
