"""Small cantilever tool box, dimensions in mm."""
from models import kit as K
from models.computer_and_scales import lamp


def _paints():
    return [K.material('kit_'+n, c, .37, m) for n, c, m in (
        ('blue', (.16, .69, .9), 0), ('grip', (.12, .13, .14), 0), ('steel', (.78, .8, .84), .68),
        ('sun', (.99, .77, .08), 0), ('orange', (.99, .3, .06), 0), ('teal', (.05, .43, .28), 0),
        ('table', (.87, .86, .82), 0), ('panel', (.06, .31, .55), 0), ('ruby', (.74, .08, .07), 0))]


def _frost():
    return K.material('kit_translucent', (.88, .94, .98), .33, clear=.75)


def _rim(x, y, z, h, t, c):
    return [p for s in (-1, 1) for p in (
        K.box('side', K.mm((s*(x-t/2)-t/2, -y, z)), K.mm((s*(x-t/2)+t/2, y, z+h)), c, .00045, 2),
        K.box('end', K.mm((-x+t, s*(y-t/2)-t/2, z)), K.mm((x-t, s*(y-t/2)+t/2, z+h)), c, .00045, 2))]


@K.model
def toolkit_base():
    b, _, m, y, *_ = _paints()
    p = [K.box('bin', (-.069, -.090, 0), (.069, .090, .003), b, .001, 2), *_rim(69, 90, 3, 20, 4, b),
         K.box('shelf', (-.069, -.090, .023), (.069, .090, .026), _frost()), *_rim(69, 90, 26, 23, 4, _frost())]
    for s in (-1, 1):
        p += [K.box('link', K.mm((s*70-1, -21, 6)), K.mm((s*70+1, 21, 42)), b, .001, 2),
              K.box('handle', K.mm((s*18-6, -69, 3)), K.mm((s*18+6, 0, 17)), y, .002, 2),
              K.box('jaw', K.mm((s*5-4, 0, 4)), K.mm((s*5+4, 65, 16)), m, .001, 2)]
    return p + [K.disc('pin', .015, .003, .018, m, 48)]


@K.model
def toolkit_tray():
    c = _frost()
    return [K.box('tray', (-.069, -.090, .003), (.069, .090, .006), c), *_rim(69, 90, 6, 20, 4, c),
            *_rim(63.8, 84.8, 0, 3, 2, c), K.box('partition', (-.0025, -.086, .006), (.0025, .086, .026), c, .0006, 2)]


@K.model
def toolkit_lid():
    b = _paints()[0]
    return [K.box('cap', (-.073, -.094, .006), (.073, .094, .009), _frost(), .001, 2), *_rim(73, 94, 0, 6, 2.8, _frost()),
            K.box('grip', (-.006, -.039, .018), (.006, .039, .029), b, .002, 2),
            *[K.box('post', K.mm((-6, s*35-4, 9)), K.mm((6, s*35+4, 19)), b, .001, 2) for s in (-1, 1)]]


def _ratchet(col):
    _, k, m, *_ = _paints()
    return [K.box('rubber', (-.010, -.079, 0), (.010, -.008, .020), k, .003, 2),
            K.box('inlay', (-.006, -.072, .019), (.006, -.015, .0204), _paints()[col], .0006, 2),
            K.box('neck', (-.006, -.008, .005), (.006, .062, .015), m, .002, 2),
            K.disc('head', .016, 0, .018, m, 48, (0, .063, 0), bevel=.001, segments=2),
            K.disc('selector', .012, .018, .020, k, 48, (0, .063, 0)),
            K.disc('button', .004, .020, .021, m, 48, (0, .063, 0))]


@K.model
def toolkit_red():
    return _ratchet(8)


@K.model
def toolkit_green():
    return _ratchet(5)


@K.model
def toolkit_black():
    return _ratchet(1)


@K.model
def toolkit_file():
    _, k, m, y, *_ = _paints()
    return [K.box('grip', (-.008, -.081, 0), (.008, -.019, .016), k, .0018, 2),
            K.box('inlay', (-.005, -.077, .015), (.005, -.026, .0165), y, .001, 2),
            K.box('guard', (-.009, -.023, 0), (.009, -.019, .017), y, .001, 2),
            K.box('blade', (-.005, -.019, .005), (.005, .081, .011), m, .0007, 2)]


@K.model
def toolkit_driver():
    _, k, m, _, o, *_ = _paints()
    return [K.box('grip', (-.007, -.040, 0), (.007, .002, .014), k, .002, 2),
            K.box('barrel', (-.006, -.067, .001), (.006, -.040, .013), o, .001, 2),
            K.box('butt', (-.007, -.072, 0), (.007, -.067, .014), k, .001, 2),
            K.box('nose', (-.006, .002, .001), (.006, .008, .013), o, .001, 2),
            K.box('shank', (-.002, .008, .005), (.002, .072, .009), m, .0008, 2)]


@K.model
def toolkit_bench():
    _, _, _, y, _, _, w, d, _ = _paints()
    p = [lamp(), K.box('desk', (-.65, -.42, -.035), (.65, .42, 0), w, .003, 2),
         K.box('wall', (-1.3, .425, -.9), (1.3, .445, 1.3), w)]
    for x in range(-600, 601, 300):
        p += [K.box('panel', K.mm((x-135, 421, 0)), K.mm((x+135, 425, 570)), d),
              K.disc('sun', .059, 0, .001, y, 48, (x*.001, .421, .22), (90, 0, 0))]
    return p
