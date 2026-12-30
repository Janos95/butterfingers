"""Scenes of that several sims share."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import hinge, loose, slide
from models.scenes.press_and_knife import SHELF, Laundry, knife_scene

# ---- the wall cupboards of the WEIRD kitchen, 29 November 2023 (cup_door_*)
WEIRD, WEIRD_YAW = np.array([.283, -.140, .029]), -91.7  # the counter's front edge below the kitchen's x = 0


def weird(x, y, z=0.):
    """x to the right along the kitchen's front, y to the wall, z above the counter."""
    c, s = np.cos(np.radians(WEIRD_YAW)), np.sin(np.radians(WEIRD_YAW))
    return [round(float(v), 4) for v in WEIRD+[c*x-s*y, s*x+c*y, z]]


def cupboard_scene(name, title, *moves):
    width = dict(door_1=.42, door_2=.45, door_3=.27, door_4=.31)
    return dict(
        title=title, task=name, exposure=.7, real={f'kitchen/{moves[0]}': 104.}, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0132, full=True, points=.005))),
        objects=[
            dict(name='kitchen', model=('brush_kitchen', dict(moves=moves)), at=weird(0, 0), yaw=WEIRD_YAW, joints={d: hinge(mass=round(width[d]*.778*.019*650, 2), width=width[d]) for d in moves}),
            dict(name='toaster', model='sponge_toaster', at=weird(-.175, .335, .0002), yaw=WEIRD_YAW-3),
            dict(name='rack', model='wooden_rack', at=weird(.038, .305, .0002), yaw=WEIRD_YAW),
            dict(name='sugar', model='round_shaker', at=weird(.078, .365, .0065)),
            dict(name='creamer', model=('round_shaker', dict(kind='blue')), at=weird(.165, .375, .0065)),
            dict(name='brush', model='dish_brush', at=weird(-.440, .420, .0002), yaw=WEIRD_YAW),
            dict(name='soap', model=('clear_bottle', dict(kind='soap')), at=weird(-.620, .585, .0033), yaw=WEIRD_YAW),
            dict(name='stand', model=('robot_stand', dict(ground=-.885)), at=[0, 0, 0]),
        ],
        views=views(name), start_over='path start')


def door_open(name, *others):
    """This door stands open by 75 degrees or more (104 in the recording) and rests, the others are shut."""
    def success(r):
        q, stay = r.angle(f'kitchen/{name}'), [abs(r.angle(f'kitchen/{n}')) for n in others]
        return dict(open=q > 75, still=abs(q-r.angle(f'kitchen/{name}', -min(30, len(r.states)))) < 2, was_shut=r.angle(f'kitchen/{name}', 0) < 5, **({'others_shut': max(stay) < 5} if stay else {}), open_deg=q)
    return success


# ---- the white kitchen of IRIS, 31 May 2023 (straw_drawer_*)
STRAW, STRAW_YAW = np.array([.578, .000, .022]), -88.74  # on the shut fronts' face, at the height of the counter
AJAR = .0525


def straw_scene(name, title, moves=(3,), at={3: AJAR}):
    return dict(
        title=title, task=name, exposure=.5, real={'kitchen/drawer_3': .258}, arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0094, full=True, points=.005))),
        objects=[
            dict(name='kitchen', model=('straw_kitchen', dict(moves=moves)), at=STRAW.tolist(), yaw=STRAW_YAW, joints={f'drawer_{i}': slide(3.2, 'bearing', **({'q0': at[i]} if i in at else {})) for i in moves}),
            dict(name='stand', model=('robot_stand', dict(ground=-.878)), at=[0, 0, 0]),
        ],
        views=views(name), start_over='path start')


# ---- AUTOLab's workshop table, 23 July 2023 (kettle_lid_on*)
BENCH = -.032                                            # its top; its four screw holes, seen in both room cameras, say where it stands
AUTO_LENS = [.0315, -.0690, .1248, -.00175, -.98517, -.17138, .00779], 356.5, 0.       # as in models/scenes/stacking_cups.py
KETTLE_SEAT = .0695                                      # the lid's foot above the kettle's when it is shut


def kettle_scene(name, title, lid=(.4383, -.0249), kettle=(.6255, -.0700), kettle_yaw=0., wrist=AUTO_LENS):
    return dict(
        title=title, task=name, exposure=.6, arm=dict(arm(wrist=wrist), hand=('robotiq_hand', dict(grip=.0259, full=True, points=.005))),
        objects=[
            dict(name='lid', model='kettle_lid', at=[*lid, BENCH+.0002], yaw=0., **loose('metal', .070)),
            dict(name='kettle', model='small_kettle', at=[*kettle, BENCH+.0002], yaw=kettle_yaw, **loose('metal', .260)),
            dict(name='pepper', model='lying_pepper', at=[.4085, .2622, BENCH+.0002], yaw=165., **loose('food', .16)),
            dict(name='jar', model='small_spice_jar', at=[.3712, -.1580, BENCH+.0002], yaw=60., **loose('plastic', .055)),
            dict(name='box', model='cracker_box', at=[.6831, .3099, BENCH+.0002], yaw=74.7, **loose('paper', .24)),
            dict(name='bench', model=('ring_sorting_bench', dict(ground=-.70-BENCH)), at=[.2436, -.6460, BENCH]),
            dict(name='stand', model='ring_sorting_stand', at=[0, 0, 0]),
            dict(name='room', model=('ring_sorting_room', dict(stool=None, fringe=None, cabinet=(1.45, 1.05, 60.), chairs=((1.25, -1.35, 100), (1.75, -.65, 160), (1.6, .35, 180)))), at=[0, 0, 0]),
        ],
        views=views(name), start_over='path start')


def seated(lid, pot, seat, near, apart=.12, pushed=.06):
    """The lid lies level on the pot's mouth, let go and at rest; it lay beside it, and the pot stands and was not pushed far."""
    def rule(r):
        a, b = r.track(lid), r.track(pot)
        return dict(lid_on=np.linalg.norm((a[-1]-b[-1])[:2]) < near and abs(a[-1][2]-b[-1][2]-seat) < .003 and r.tilt(lid) < 3, was_beside=np.linalg.norm((a[0]-b[0])[:2]) > apart,
                    pot_stands=r.tilt(pot) < 2 and np.linalg.norm(b[-1]-b[0]) < pushed, let_go=np.linalg.norm(r.points(lid)-r.frame('hand')[1], axis=1).min() > .03, put_down=r.falls(lid) < 1.,
                    still=max(r.speed(lid), r.speed(pot)) < .03, off_mm=1e3*np.linalg.norm((a[-1]-b[-1])[:2]), pot_moved_mm=1e3*np.linalg.norm(b[-1]-b[0]))
    return rule


# ---- pots on the dryer of TRI's laundry, 11 December 2023 (green_lid_*); the machines and what stands on the shelf are those of models/scenes/press_and_knife.py
WASH = Laundry((.1037, -.4497, .1215), 10.5)
POT = .665, -.201, 64.7                                  # middle and the handle's direction
GREEN = .6047, -.4267, -72., 10.1                         # the lid: middle, the way it rises, by how many degrees
GREEN_SEAT = .1190-.0060                                 # its edge above the pot's foot when it lies on the pot


def pots_scene(name, title):
    top = WASH.at[2]
    keep = 'orange_knife', 'sweet', 'folex', 'jar', 'tube', 'black', 'filters'
    shelf = []
    for o in knife_scene(name, title)['objects']:
        if o['name'] in keep:                             # there in the frame of the machines, which stood square before the arm
            x, y = o['at'][0]+.012, o['at'][1]+.252
            shelf.append(dict({k: v for k, v in o.items() if k in ('name', 'model', 'quat')}, at=WASH(x, y, SHELF+.0002), yaw=round(o.get('yaw', 0)+WASH.yaw, 1)))  # never moves here
    a, tilt = np.radians(GREEN[2]), np.radians(GREEN[3])
    up = np.array([np.cos(a), np.sin(a)])
    q = [up[1]*np.sin(tilt/2), -up[0]*np.sin(tilt/2), 0., np.cos(tilt/2)]
    ledge = np.array(GREEN[:2])+.108*up
    return dict(
        title=title, task=name, exposure=1.0, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0530, full=True, points=.005))),
        objects=[
            dict(name='lid', model='dark_green_lid', at=[*GREEN[:2], round(float(top+.1196*np.sin(tilt)+.0006), 4)], quat=[round(float(v), 5) for v in q], **loose('plastic', .62)),
            dict(name='pot', model='dark_pot', at=[*POT[:2], round(float(top+.0002), 4)], yaw=POT[2], **loose('metal', .95)),
            dict(name='pan', model='black_pan', at=[.6462, .1031, round(float(top+.0002), 4)], yaw=187., **loose('metal', .55)),
            dict(name='knife', model='butter_knife', at=[.4882, -.3415, round(float(top+.0030), 4)], yaw=62., **loose('metal', .060)),
            dict(name='spoon', model='tablespoon', at=[.6250, -.0700, round(float(top+.0002), 4)], yaw=200., **loose('metal', .045)),
            dict(name='fork', model='loose_fork', at=[.4700, -.0350, round(float(top+.0002), 4)], yaw=10., **loose('metal', .045)),
            dict(name='ledge', model=('wire_ledge', dict(height=.0350)), at=[*map(lambda v: round(float(v), 4), ledge), round(float(top+.0042), 4)], yaw=round(GREEN[2]-90+180, 1)),
            dict(name='basket', model='bottle_basket', at=[.7380, -.6590, round(float(top+.0042), 4)], yaw=21.),
            *shelf, *WASH.fixed(keys=False),
        ],
        views=views(name), start_over='path start')


# ---- REAL's round table with a white tray, 19 May 2023 (tray_lid_*)
TABLE, TRAY = -.2357, -.2322                             # the table, the tray's floor
TOY_LID, TOY_POT, TOY_PAN = (.6390, -.2757), (.5181, -.1903), (.4291, -.2426)


def tray_scene(name, title, lid=TOY_LID, pot=TOY_POT):
    z = TRAY+.0002
    return dict(
        title=title, task=name, exposure=.6, clearance=2.3, arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0176, full=True, points=.005))),
        objects=[
            dict(name='lid', model=('folding_knob_lid', dict(r=.0470, top=.0250)), at=[*lid, z], **loose('metal', .045)),
            dict(name='pot', model=('low_pot', dict(lip=.0506)), at=[*pot, z], yaw=158., **loose('metal', .11)),
            dict(name='pan', model='lidded_pan', at=[*TOY_PAN, z], yaw=114., **loose('metal', .16)),
            dict(name='soap', model=('green_soap', dict(length=.114, wide=.048)), at=[.6500, -.1580, z], yaw=-35., **loose('plastic', .12)),
            dict(name='salt', model=('small_shaker', dict(r=.0205, height=.070, rgb=(.82, .82, .80))), at=[.7030, -.2240, z], **loose('plastic', .06)),
            dict(name='mug', model=('folding_red_mug', dict(r=.0452, height=.0776)), at=[.3587, .0600, z], yaw=-62., **loose('glaze', .15)),
            dict(name='plate', model=('folding_deep_plate', dict(r=.1254, height=.024)), at=[.5363, -.0113, TRAY]),
            dict(name='grey_salt', model=('small_shaker', dict(r=.0205, height=.070, rgb=(.50, .50, .50))), at=[.3530, -.0620, TRAY]),
            dict(name='white_mug', model=('cafe_white_mug', dict(r=.040, height=.092)), at=[.4330, .1230, TRAY], yaw=20.),
            dict(name='spoon', model='vegetable_spoon', at=[.6700, .1380, TRAY+.0056], yaw=177.),
            dict(name='towel_a', model=('white_towel', dict(size=(.200, .110), low=.012, high=.024)), at=[.4720, -.3620, TRAY], yaw=2.),
            dict(name='towel_b', model=('white_towel', dict(size=(.165, .080), low=.012, high=.026)), at=[.6680, -.3830, TRAY], yaw=2.),
            dict(name='tray', model=('cafe_white_tray', dict(size=(.644, .478), rim=.0240, thick=TRAY-TABLE)), at=[.5270, -.1300, TABLE], yaw=95.7),
            dict(name='big_pan', model=('wide_frying_pan', dict(r=.1585, height=.0525)), at=[1.0250, -.1650, TABLE], yaw=242.),
            dict(name='strainer', model='small_strainer', at=[1.0330, -.1400, TABLE+.0060], yaw=30.),
            dict(name='pot_3', model='silver_pot', at=[1.0000, .0520, TABLE], yaw=-50.),
            dict(name='bowl', model=('cafe_red_bowl', dict(r=.0826, height=.065)), at=[.9550, .2080, TABLE]),
            dict(name='egg_1', model='hen_egg', at=[.7900, .1950, TABLE], yaw=30.), dict(name='egg_2', model='hen_egg', at=[.8220, .2620, TABLE], yaw=100.), dict(name='egg_3', model='hen_egg', at=[.8450, .1990, TABLE], yaw=-20.),
            dict(name='board', model='switchboard', at=[.6650, .3150, TABLE], yaw=-14.),
            dict(name='sponge', model=('yellow_sponge', dict(size=(.075, .050, .0235))), at=[.8390, -.3720, TABLE], yaw=20.),
            dict(name='tools', model='wire_tools', at=[.8530, -.0590, TABLE+.0010], yaw=-60.),
            dict(name='table', model=('cafe_table', dict(r=.4650, ground=-.85-TABLE)), at=[.7200, -.0550, TABLE]),
            dict(name='chair', model=('white_folding_chair', dict(ground=-.85)), at=[1.35, -.55, 0], yaw=205),
            dict(name='stand', model=('cafe_stand', dict(ground=-.85, x_front=.200)), at=[0, 0, 0]),
            dict(name='room', model=('cafe_room', dict(ground=-.85)), at=[0, 0, 0]),
        ],
        views=views(name), start_over='path start', then=dict(seconds=1.2, move=(0, 0, .06)))      # the recording ends as the jaws have opened


def toy_seated(lid, pot, near=.009, apart=.10, pushed=.05):
    """As in knob_lid_on_pot: the lid lies in the pot's lip, which is a funnel, let go; the pot stands and was not pushed far."""
    def rule(r):
        a, b = r.track(lid), r.track(pot)
        high = a[-1][2]-b[-1][2]
        return dict(lid_on=np.linalg.norm((a[-1]-b[-1])[:2]) < near and .0301 < high < .0431, flat=r.tilt(lid) < 7, was_beside=np.linalg.norm((a[0]-b[0])[:2]) > apart,
                    pot_stands=r.tilt(pot) < 4 and abs(b[-1][2]-b[0][2]) < .004 and np.linalg.norm(b[-1]-b[0]) < pushed, let_go=np.linalg.norm(r.points(lid)-r.frame('hand')[1], axis=1).min() > .03,
                    put_down=r.falls(lid) < 1., still=max(r.speed(lid), r.speed(pot)) < .03, off_mm=1e3*np.linalg.norm((a[-1]-b[-1])[:2]), height_mm=1e3*high, pot_moved_mm=1e3*np.linalg.norm(b[-1]-b[0]))
    return rule
