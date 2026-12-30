"""Rooms of (DROID)."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge, loose, slide

TOP, YAW = .0932, -47.                                   # the slate kitchen: height of its counter, direction of its back wall


def slate_scene(name, title, things=(), **more):
    """The dark corner kitchen with the toaster of DROID TRI+52ca9b6a+2023-12-06-10h-43m-30s."""
    at = lambda x, y, z=.0003: [x, y, round(TOP+z, 5)]
    cup = lambda rgb: ('slate_party_cup', dict(rgb=rgb))
    return dict(dict(title=title, task=name, exposure=1.0, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.024, full=True, points=.005))), objects=[
        dict(name='toaster', model='lever_toaster', at=at(.5373, -.1271), yaw=21.7, joints={'lever': dict(slide(.035), friction=4., mu=.25)}),
        dict(name='yellow_cup', model=cup((.80, .92, .12)), at=at(.083, .444), **loose('plastic', .035)),
        dict(name='purple_cup', model=cup((.50, .12, .62)), at=at(.240, .506), **loose('plastic', .035)),
        dict(name='orange_cup', model=cup((.93, .33, .04)), at=at(.308, .415), **loose('plastic', .035)),
        *things,
        dict(name='brita', model='brita', at=at(.432, .275), yaw=-120),
        dict(name='towels', model='slate_towel_roll', at=at(.630, .375)),
        dict(name='napkin', model=('block', dict(size=(.155, .150, .0006), r=.0002, rgb=(.90, .85, .76), rough=.9)), at=at(.436, -.020), yaw=3.),
        dict(name='kitchen', model='slate_kitchen', at=[0, 0, TOP], yaw=YAW),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ], views=views(name)), **more)


O, SINK_YAW = np.array([.5426, -.3943, .0950]), 21.8     # the white tiled kitchen (white_sink_room): where the front edges of both counters meet, and its direction


def sink(x, y, z=.0003):
    """A point of the kitchen's frame, seen by the arm: x to the window, y to the left along the sink, z above the tiles."""
    c, s = np.cos(np.radians(SINK_YAW)), np.sin(np.radians(SINK_YAW))
    return [round(float(v), 5) for v in O+[c*x-s*y, s*x+c*y, z]]


def sink_scene(name, title, things=(), **more):
    """The double sink with the lever tap of DROID TRI+52ca9b6a+2023-10-17-13h-55m-37s."""
    return dict(dict(title=title, task=name, exposure=0., arm=dict(arm(), hand=('robotiq_hand', dict(grip=.014, full=True, points=.005))), objects=[
        dict(name='tap', model='slate_lever_tap', at=sink(.540, .361, .0122), yaw=185., joints={'lever': dict(hinge(.15, .13, 'stiff'), mu=.4)}),
        *things,
        dict(name='bottle', model='violet_bottle', at=sink(.520, .552, .0048), yaw=150., **loose('plastic', .55)),
        dict(name='soap', model='white_pump', at=sink(.500, .702, .0048), yaw=-150., **loose('plastic', .45)),
        dict(name='scrubber', model='scrubber', at=sink(.010, .800), **loose('foam', .02)),
        dict(name='sponge', model='flat_sponge', at=sink(.225, .797), yaw=40., **loose('foam', .010)),
        dict(name='stuff', model='sink_stuff', at=sink(0, 0, 0), yaw=SINK_YAW),
        dict(name='kitchen', model=('white_sink_room', dict(drain=.317)), at=sink(0, 0, 0), yaw=SINK_YAW),
        dict(name='stand', model=('robot_stand', dict(ground=-.826)), at=[0, 0, 0]),
    ], views=views(name)), **more)


GREY = -.030                                              # height of the grey dining table (ILIAD, Lyman)


def grey_scene(name, title, things=(), **more):
    """The grey dining table of DROID ILIAD+50aee79f+2023-08-15-23h-30m-58s: clear box with yellow curls, its white lid, tea, a tin."""
    at = lambda x, y, z=.0003: [x, y, round(GREY+z, 5)]
    return dict(dict(title=title, task=name, exposure=1.6, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.049, full=True, points=.005))), objects=[
        dict(name='box', model='snack_box', at=at(.586, -.119), yaw=-2., **loose('plastic', .32)),
        dict(name='lid', model='pop_lid', at=at(.6225, .0755), yaw=-6., **loose('plastic', .15)),
        dict(name='tea', model='blue_tea_box', at=at(.985, .122), yaw=51., **loose('paper', .09)),
        dict(name='tin', model='silver_tin', at=at(.700, .462), **loose('metal', .16)),
        *things,
        dict(name='towel', model='slate_yellow_cloth', at=at(.838, .578), yaw=-8.),
        dict(name='jar', model='spoon_jar', at=at(.985, .455), yaw=8.),
        dict(name='room', model='slate_grey_table', at=[0, 0, GREY]),
        dict(name='stand', model=('robot_stand', dict(ground=GREY-.74)), at=[0, 0, 0]),
    ], views=views(name)), **more)


BIRCH = -.040                                             # height of the birch dining table (IPRL, EVGR C)


def birch_scene(name, title, things=(), **more):
    """The birch dining table of DROID IPRL+2fe9715d+2023-08-21-17h-16m-44s: a pot's glass lid over a small packet and a sleeve of cutlery, a dessert cup, a pink case."""
    at = lambda x, y, z=.0003: [x, y, round(BIRCH+z, 5)]
    return dict(dict(title=title, task=name, exposure=1.2, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.054, full=True, points=.005))), objects=[
        dict(name='lid', model='tall_glass_lid', at=at(.4630, .1040), yaw=60., **loose('metal', .38)),
        dict(name='packet', model='cheese_packet', at=at(.4730, .0675), yaw=-20., **loose('plastic', .055)),
        dict(name='cutlery', model='cutlery_sleeve', at=at(.4685, .1220), yaw=-11., **loose('plastic', .018)),
        dict(name='cup', model='dessert_cup', at=at(.332, -.180), yaw=70., **loose('paper', .11)),
        dict(name='case', model='pink_case', at=at(.7080, -.2560), yaw=-8., **loose('plastic', .09)),
        *things,
        dict(name='room', model='birch_dining_room', at=[0, 0, BIRCH]),
        dict(name='stand', model=('robot_stand', dict(ground=BIRCH-.735)), at=[0, 0, 0]),
    ], views=views(name)), **more)
