"""Cups that go into each other. First three DROID recordings of one bench at AUTOLab, 7 July 2023, 16h10 to 16h20: coloured cups that go into each other. The bench can be raised: 16h15 and 16h20 have the same holes of its top
at the same x, y (within .4 mm in both room cameras), but 44 mm apart in height."""
from engine.materials import loose

LENS = [.0315, -.0690, .1248, -.00175, -.98517, -.17138, .00779], 356.5, 0.       # AUTOLab's wrist camera, fitted on five recordings
YELLOW, ORANGE, BLUE = (.80, .66, .025), (.93, .40, .04), (.13, .50, .74)
CUP = .045                                               # kg, a guess: 86 mm high, 2.5 mm thick plastic
STEP = .0205                                             # so much higher stands a cup inside another (38 to 40 mm for two, both recordings)


def cup(name, rgb, x, y, z, takes=True):
    """takes: another cup goes into this one, so it has a ledge. One that stays empty has its true thin floor, or the jaws press on the ledge."""
    return dict(name=name, model=('stacking_cup', dict(rgb=rgb) if takes else dict(rgb=rgb, step=.0035)), at=[x, y, z], **loose('plastic', CUP))


def block(name, model, x, y, z, yaw=0., mass=.018):
    return dict(name=name, model=model, at=[x, y, z], yaw=yaw, **loose('wood', mass))


def room(top):
    return [dict(name='bench', model=('ring_sorting_bench', dict(ground=round(-.70-top, 4))), at=[.317, -.7675, top], yaw=5.2),
            dict(name='near_stick', model='dowel', at=[.4298, -.0507, top]), dict(name='far_stick', model='dowel', at=[.422, -.3087, top]),
            dict(name='stand', model='ring_sorting_stand', at=[0, 0, 0]),
            dict(name='room', model=('ring_sorting_room', dict(fringe=None, stool=None, cabinet=(2.2, -.85, -35.), chairs=((1.75, .30, 0), (.90, 1.35, 60), (1.5, 2.1, 60)))), at=[0, 0, 0])]


def nested(r, up, low):
    """Is one cup in the other: middle over middle, and as much higher as it can only be when its foot stands in it."""
    d = r.frame(up)[1]-r.frame(low)[1]
    return bool((d[0]**2+d[1]**2)**.5 < .006 and .015 < d[2] < .027)


# WEIRD, 18 January 2024: a pile of tall tumblers on a maple bench in a lab kitchen
BENCH, PILE_STEP, LAST = -.0135, .0257, .0310           # a tumbler stands so much higher in the next one; the orange one was not pushed down as far
TUMBLERS = dict(light_blue=(.06, .42, .62), navy=(.050, .048, .30), green=(.22, .62, .06), orange=(.95, .62, .05))


def tumbler(name, x, y, up=0., step=PILE_STEP):
    return dict(name=name, model=('tall_tumbler', dict(rgb=TUMBLERS[name], step=step)), at=[x, y, BENCH+up], **loose('plastic', .06))


def lab_kitchen():
    z = BENCH+.0002
    return [dict(name='lab', model='kitchen_lab', at=[.0988, .5928, BENCH], yaw=9.), dict(name='pile', model='tumbler_pile', at=[.459, -.4337, z]),
            dict(name='book', model=('stacking_block', dict(size=(.17, .23, .020), rgb=(.02, .02, .025))), at=[.820, -.470, BENCH], yaw=20), dict(name='bowl', model=('small_bowl', dict(r=.075, h=.06, rgb=(.50, .02, .02))), at=[.820, -.470, z+.020]),
            dict(name='red_bowl', model=('small_bowl', dict(r=.075, h=.06, rgb=(.50, .02, .02))), at=[.360, .680, z]), dict(name='white_bowl', model=('small_bowl', dict(r=.070, h=.06)), at=[.400, .840, z]),
            dict(name='laptop', model='grey_laptop', at=[.620, 1.080, z], yaw=-150), dict(name='stand', model='robot_stand', at=[0, 0, 0])]


def alone(r, name, others):
    """Does this tumbler stand upright on the bench, clear of the others."""
    p = r.frame(name)[1]
    return bool(abs(p[2]-BENCH) < .003 and r.tilt(name) < 5 and min(sum((p-r.frame(n)[1])[:2]**2)**.5 for n in others) > .088)
