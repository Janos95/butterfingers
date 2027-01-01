"""AgiBotWorld task 6673. Dimensions in mm."""
from models import kit as K
from models.computer_and_scales import palette


def _orange():
    return K.material('citrus', (.92, .152, .009), .46)


@K.model
def shaver_handle():
    black, steel, _, _, _, _ = palette()
    o = _orange()
    specs = (('grip', (-137, -8, -7), (-27, 8, 7), black, 3), ('inlay', (-132, -6, 6.5), (-35, 6, 7.5), steel, .4),
             ('heel', (-142, -7, -6), (-118, 7, 7.8), steel, 2), ('neck', (-32, -8, -6), (-10, 8, 6), black, 1),
             ('collar', (-23, -10, -6), (-9, 10, 6), o, 1))
    tip = (('plug', (-9, -5, -3), (-.25, 5, 1.4), black, .2), ('lip', (-3.7, -5, 1.4), (-.25, 5, 3), black, .2),
           ('root', (-9, -5, 1.4), (-7.2, 5, 3), black, .1))
    parts = ([K.box(n, K.mm(lo), K.mm(hi), m, r*.001, 2) for n, lo, hi, m, r in specs]
             + [K.disc('button', .005, .006, .008, steel, 48, (-.016, 0, 0), bevel=.0005, segments=2)]
             + [K.box(n, K.mm(lo), K.mm(hi), m, r*.001, 2) for n, lo, hi, m, r in tip]
             + [K.box('tread', K.mm((x, -5, 7.5)), K.mm((x+2, 5, 7.9)), black, .00018, 2) for x in range(-105, -40, 6)])
    return parts


def _blade():
    black, steel, _, _, white, _ = palette()
    a = [K.box('body', (0, -.021, -.007), (.014, .021, .006), black, .001, 2),
         K.box('strip', (.011, -.019, .006), (.013, .019, .0065), white, .0002, 2),
         K.box('guard', (.001, -.019, .006), (.003, .019, .0065), _orange(), .0002, 2)]
    a += [K.box('edge', K.mm((4+1.35*x, -18, 6)), K.mm((4.7+1.35*x, 18, 6.45)), steel, .00013, 2) for x in range(5)]
    a.append(K.box('sole', (-.009, -.007, -.0055), (0, .007, -.00355), black))
    a += [K.box('side', K.mm((-9, s-.75, -3.55)), K.mm((0, s+.75, 5.5)), black) for s in (-6.25, 6.25)]
    a += [K.box('bridge', K.mm((lo, -5.5, 3.55)), K.mm((hi, 5.5, 5.5)), black) for lo, hi in ((-9, -7.2), (-3.7, 0))]
    return a


@K.model
def shaver_blades():
    parts, joints = _blade(), {}
    profile = K.mm([(5.55, -7.05), (3.55, -7.05), (2.25, -5.2), (2.25, -4.35), (5.55, -4.35)])
    for y, name in ((-4.5, 'one'), (.25, 'two')):
        # Entry ramp flexes clear of the lip; vertical inside face bears on withdrawal.
        parts.append(K.extrude(name, profile, y*.001, (y+4.25)*.001, _orange(), axes='zxy'))
        joints[name] = dict(joint='slide', axis=[0, 0, 1], limits=[0, .0016], q0=0.)
    return parts, joints


@K.model
def shaver_magazine():
    ice = K.material('frosted', (.72, .84, .83), .25)
    parts = [K.box('floor', (-.011, -.023, -.002), (.092, .023, 0), ice, .00075, 2)]
    parts += [K.box('partition', K.mm((x-.5, -22, 0)), K.mm((x+.5, 22, 10)), ice, .0002, 2) for x in (-10.5, 15, 40.5, 66, 91.5)]
    parts += [K.box('rail', K.mm((-11, y-.5, 0)), K.mm((92, y+.5, 3)), ice) for y in (-22.5, 22.5)]
    parts += [K.box('shelf', K.mm((x, y, 0)), K.mm((x+14, y+2, 4)), ice) for x in (0, 25.5, 51, 76.5) for y in (-16, 14)]
    return parts


@K.model
def shaver_mat():
    _, steel, _, _, white, _ = palette()
    green, light = K.material('sea_green', (.015, .315, .27), .63), K.material('softbox', (1, .985, .96), .5, emit=7.)
    a = [K.box('ceiling', (-.88, -.73, 1.1), (.88, .7, 1.11), light),
         K.box('desk', (-.442, -.395, -.032), (.442, .398, -.002), white, .004, 2),
         K.box('cover', (-.44, -.39, -.002), (.44, .39, 0), green),
         K.box('floor', (-1.7, -1.4, -.81), (1.7, 1.4, -.75), steel),
         K.box('wall', (-1.3, .586, -.8), (1.3, .63, 1.46), white),
         K.box('lid', (.225, -.125, 0), (.285, -.012, .002), white, .001, 2)]
    a += [K.box('lip', K.mm((x, -125, 2)), K.mm((x+2, -12, 9)), white, .0008, 2) for x in (225, 283)]
    a += [K.box('lip', K.mm((227, y, 2)), K.mm((283, y+2, 9)), white, .0008, 2) for y in (-125, -14)]
    return a
