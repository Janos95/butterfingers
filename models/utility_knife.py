"""A snap-off cutter with its blade change. IndEgo (FraunhoferIPK, CC BY 4.0), Mistake_Detection Task 4, User_14_411_3010_4c_1. All sizes are estimates from an 18 mm cutter of common make."""
from models import kit as K

FLOOR, RAIL, LIP, LONG = .0044, .0066, .0079, .134       # knife: floor of its groove, what the blade slides on, underside of the lips, length of the metal
HOLE, THICK, TAIL, NOSE = .0026, .0010, .007, .093       # blade: radius of its hole, thickness (real .5 mm), hole to its rear edge, hole to its tip
STOP = .025                                              # the end piece's pin lies so far in front of its shoulder


def _bar(name, mat, sections):
    """Bar along x through rectangles (x, y0, y1, z0, z1)."""
    return K.loft(name, [[(x, a, c), (x, b, c), (x, b, d), (x, a, d)] for x, a, b, c, d in sections], mat)


@K.model
def snap_off_knife():
    """Cutter without blade and end piece, lying on its flat side. Origin: table, middle of its rear opening; x to its front. Open above by a slot of 13.6 mm between two lips; the mouth is flared by 1 mm over the last 4 mm."""
    steel, orange = K.material('utility_steel', (.62, .63, .64), .32, .85), K.material('utility_orange', (.90, .17, .03), .42)
    black = K.material('utility_black', (.035, .035, .04), .6)
    L = LONG
    parts = [_bar('floor', steel, [(0, -.012, .012, 0, FLOOR-.0006), (.004, -.012, .012, 0, FLOOR), (L, -.012, .012, 0, FLOOR)])]
    for s in (-1, 1):
        o = lambda a, b: (min(s*a, s*b), max(s*a, s*b))
        parts += [_bar(f'rail{s}', steel, [(0, *o(.0076, .012), .0036, RAIL-.0006), (.004, *o(.0066, .012), .0036, RAIL), (L, *o(.0066, .012), .0036, RAIL)]),
                  _bar(f'wall{s}', steel, [(0, *o(.0102, .0121), .0050, .0091), (.004, *o(.0093, .0121), .0050, .0091), (L, *o(.0093, .0121), .0050, .0091)]),
                  _bar(f'lip{s}', steel, [(0, *o(.0078, .0119), .0084, .0092), (.004, *o(.0068, .0119), LIP, .0092), (L, *o(.0068, .0119), LIP, .0092)])]
    # hand grips on both sides: a straight black one with ribs, and an orange one that swells towards the rear
    parts += [_bar('spine', orange,
                   [(.024, .0119, .0165, 0, .0125), (.030, .0119, .0185, 0, .0135), (.120, .0119, .0185, 0, .0135), (.126, .0119, .0165, 0, .0125)])]
    parts += [K.box(f'rib{i}', (.034+.0052*i, .0150, .0012), (.0368+.0052*i, .0197, .0143), black, .0004, 1) for i in range(16)]
    parts += [_bar('belly', orange, [(.020, -.0290, -.0119, 0, .0115), (.027, -.0325, -.0119, 0, .0135),
            (.045, -.0290, -.0119, 0, .0140), (.070, -.0225, -.0119, 0, .0138), (.117, -.0185, -.0119, 0, .0135),
            (.126, -.0165, -.0119, 0, .0120)]),
              _bar('pad', black, [(.036, -.0318, -.0170, .0012, .0147), (.055, -.0278, -.0165, .0012, .0150),
                                  (.080, -.0222, -.0150, .0012, .0146), (.092, -.0204, -.0145, .0012, .0142)])]
    return parts


def _blade(tag, steel, edge, line):
    a, b = -TAIL, NOSE
    out = K.extrude('blade', K.subdivide([(a, -.009), (b, -.009), (b-.0085, .009), (a, .009)], .010), 0, THICK, steel)
    K.cut(out, K.extrude('hole', K.circle(HOLE, 24), -.001, .002, steel))
    return [out]+[_bar(f'score{i}', line,
                       [(x, -.0088, -.0085, THICK-.0002, THICK+.00003), (x+.0003, -.0088, -.0085, THICK-.0002, THICK+.00003)]) for i, x in enumerate(())]


@K.model
def fresh_blade():
    """Bright new blade 18 x 100 x 1 mm. Origin: underside, middle of its hole; x to its tip."""
    return _blade('new', K.material('utility_bright', (.80, .82, .84), .22, .9), None, None)


@K.model
def worn_blade():
    """The same, used: dark with stains."""
    return _blade('old', K.material('utility_dull', (.24, .20, .16), .65, .35), None, None)


@K.model
def knife_end_cap():
    """Black end piece. Origin: underside of its tongue, below the pin; the tongue points to +x, the ribbed body with its shoulder lies behind."""
    black = K.material('knife_end_cap', (.03, .03, .034), .5)
    tongue = K.extrude('tongue', [(-.012, -.0061), (.0035, -.0061), (.0058, -.0040), (.0058, .0040), (.0035, .0061), (-.012, .0061)], .0001, .0020, black)
    pin = K.revolve('pin', [(0, .0015), (.00235, .0015), (.00235, .0029), (.0017, .0036), (0, .0036)], black, 20)
    body = K.box('body', (-.052, -.0061, .0001), (-.0086, .0061, .0125), black, .0006, 2)
    flange = K.box('shoulder', (-.0290, -.0112, .0014), (-STOP, .0112, .0092), black, .0004, 1)
    ribs = [K.box(f'rib{i}', (-.0505+.0034*i, -.0052, .0120), (-.0487+.0034*i, .0052, .0133), black, .0003, 1) for i in range(6)]
    return [tongue, pin, body, flange, *ribs]


@K.model
def black_phone():
    """Black phone 72 x 150 x 8.5 mm, lying on its back. Origin: table, middle; the short side along x."""
    case, glass = K.material('utility_case', (.05, .055, .06), .5), K.material('utility_glass', (.012, .013, .016), .12)
    return [K.box('case', (-.036, -.075, 0), (.036, .075, .0083), case, .0016, 3),
            K.extrude('screen', K.rounded_rect((-.0335, -.0725), (.0335, .0725), .006, 4), .0080, .0085, glass)]


@K.model
def wooden_table():
    """Light wooden table top. Origin on it."""
    return [K.box_uv(K.box('top', (-.30, -.65, -.03), (1.00, .65, 0), K.material('utility_wood', rough=.5, image=K.TEX/'birch.jpg'), .003, 2), .8)]
