"""Slide of a cutter for glass plates (thin-layer chromatography) in its loose parts: metal plate with one end block, two steel rods, carriage, second end block, small cutter block.
Numbers in mm. The rods run along x, z = 0 is the top of the metal plate; rod axis 20 above it, the two rods 42 apart."""

from models import kit as K

AXIS, HALF, ROD, LONG = 20., 21., 4., 287.              # height of the rods over the plate, half their distance, their radius and length
INNER, DEEP, HOLE, BORE = 128.5, 15.5, 4.3, 4.2          # inner faces of the end blocks from the middle, depth and radius of their holes, radius of the bores in the carriage
CAR = (48., 64., 26.)                                    # carriage: along the rods, across, thick


def _mats():
    return K.material('glass_cutter_red', (.62, .035, .05), .5), K.material('glass_cutter_grey', (.44, .46, .49),
                      .5), K.material('glass_cutter_steel', (.60, .60, .60), .3, metal=.8)


def _along(ob, y, z):
    """A thing turned around the z axis, laid along x."""
    return K.move(ob, (0, y/1e3, z/1e3), (0, 90, 0))


def _block(name, mat):
    """End block with two holes in its face x = 0, solid to +x; z = 0 is where it stands."""
    ob = K.extrude(name, [(x/1e3, y/1e3) for x, y in K.rounded_rect((0, -32), (30, 32), 11, 6)], 0, .033, mat, .0015, 2)
    for s in (-1, 1):
        K.cut(ob, _along(K.revolve('hole', [(0, -.002), ((HOLE+3.5)/1e3, -.002), (HOLE/1e3, .0015), (HOLE/1e3, DEEP/1e3), (0, DEEP/1e3)], mat, 40),
                         s*HALF, AXIS))
    return ob


@K.model
def glass_cutter_plate():
    """Metal plate with its two rows of red rulers and the end block that is screwed on already (left, its holes look to the right)."""
    red, grey, steel = _mats()
    metal = K.material('glass_cutter_plate', (.62, .62, .60), .35, metal=.6)
    out = [K.box('plate', (-.180, -.1175, -.004), (.180, .1175, 0), metal, .0008, 2)]
    for i, x in enumerate((-96., 107.)):
        for s in (-1, 1):
            a, b = sorted((s*10., s*116.))
            out.append(K.box(f'ruler_{i}{s}', ((x-4.5)/1e3, a/1e3, -.0002), ((x+4.5)/1e3, b/1e3, .006), red, .0006, 2))
            out += [K.box(f'mark_{i}{s}{k}', ((x-.4 if k % 5 else x-2)/1e3, (s*(14+10*k)-.4)/1e3, .0058), ((x+3.5)/1e3, (s*(14+10*k)+.4)/1e3, .0061), K.material('glass_cutter_mark', (.12, .02, .02), .6)) for k in range(11) if i == 0]
    out.append(K.move(_block('end_fixed', grey), (-INNER/1e3, 0, -.0002), (0, 0, 180)))
    out.append(_along(K.revolve('screw', [(0, -.012), (.003, -.012), (.003, .001), (0, .001)], steel, 24), 0, AXIS))
    K.move(out[-1], (-.1585, 0, 0))
    out.append(_along(K.revolve('knob', [(0, -.021), (.0085, -.021), (.0095, -.020), (.0095, -.012), (.0085, -.011), (0, -.011)], red, 24), 0, AXIS))
    K.move(out[-1], (-.1585, 0, 0))
    return out


@K.model
def glass_cutter_rod():
    """Steel rod along x, origin in its middle."""
    _, _, steel = _mats()
    h, r = LONG/2e3, ROD/1e3
    return [K.move(K.revolve('rod', [(0, -h), (r-.0008, -h), (r, -h+.0008), (r, h-.0008), (r-.0008, h), (0, h)], steel, 40), rot=(0, 90, 0))]


@K.model
def glass_cutter_carriage():
    """Red carriage, origin in the middle of its underside; the rods run along x 13 above it, through steel bearings; slot for the cutter block in its middle."""
    red, _, steel = _mats()
    lx, ly, lz = CAR
    ob = K.extrude('carriage', [(y/1e3, z/1e3) for y, z in K.rounded_rect((-ly/2, 0), (ly/2, lz), 9, 6)], -lx/2e3, lx/2e3, red, .0008, 2, axes='yzx')
    K.cut(ob, K.box('slot', (-.014, -.0065, -.01), (.014, .0065, .04), red))
    for s in (-1, 1):
        K.cut(ob, _along(K.revolve('seat', [(0, -.03), (.0074, -.03), (.0074, .03), (0, .03)], red, 40), s*HALF, 13))
    e, r = lx/2e3, BORE/1e3
    return [ob]+[_along(K.revolve(f'bearing_{s}', [(r+.0018, -e), (.0075, -e), (.0075, e), (r+.0018, e), (r, e-.0018), (r, -e+.0018)], steel, 40), s*HALF, 13) for s in (-1, 1)]


@K.model
def glass_cutter_end():
    """The loose grey end block: its two holes are in the face x = 0, z = 0 is where it stands on the plate."""
    _, grey, _ = _mats()
    return [_block('end', grey)]


@K.model
def glass_cutting_head():
    """Small red block that carries the cutting wheel at its lower end, z = 0; it stands in the carriage's slot."""
    red, _, steel = _mats()
    ob = K.box('cutter', (-.0131, -.0056, 0), (.0131, .0056, .040), red, .0012, 2)
    return [ob]+[K.move(K.revolve('axle', [(0, -.0057), (.0012, -.0057), (.0012, .0057), (0, .0057)], steel, 20), (0, 0, .005), (90, 0, 0))]


@K.model
def glass_cutter_table():
    """Grey laboratory bench, z = 0 is its top."""
    top = K.material('glass_cutter_bench', (.36, .42, .50), .5)
    leg = K.material('glass_cutter_leg', (.25, .26, .28), .5)
    return [K.box('top', (-.40, -.26, -.03), (.42, .27, 0), top, .004, 2)]+[K.box(f'leg_{i}{j}', (x-.025, y-.025, -.60),
                  (x+.025, y+.025, -.0302), leg, .003,
                  1) for i, x in enumerate((-.34, .36)) for j, y in enumerate((-.21, .22))]


@K.model
def glass_cutter_rest():
    """Two grey strips on the bench with a groove each for the two rods, which lie in them 40 apart, axis 11 above the bench. Origin between the strips."""
    _, grey, _ = _mats()
    out = []
    for i, x in enumerate((-.090, .090)):
        ob = K.box(f'strip_{i}', (x-.007, -.032, 0), (x+.007, .032, .010), grey, .001, 2)
        for y in (-20, 20):
            K.cut(ob, K.move(_along(K.revolve('groove', [(0, -.02), (.0043, -.02), (.0043, .02), (0, .02)], grey, 40), y, 11.3), (x, 0, 0)))
        out.append(ob)
    return out
