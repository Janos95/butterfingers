"""Models: a cup in a toaster oven with a fish slice and a plate; a hoop screwed to its frame with a hex key. (For the kitchen see tile_counter.py.)"""
import numpy as np

from models import kit as K


# --- a measuring cup in a toaster oven, a fish slice, a plate (DROID TRI+52ca9b6a+2023-10-23-11h-28m-00s, CC BY 4.0). Sizes from both room cameras, fitted together on the oven's corners, +-4 % (the tiles come out 115 mm)
RISE = 20.                                               # degrees by which the slice's neck and handle climb from its blade


@K.model
def dark_fish_slice(rise=RISE):
    """Fish slice, 31 cm: dark nylon blade 95 x 78 with four slots, 1 mm at its front edge and 2 at the heel; twisted steel neck; orange handle 105 x 21 x 14. Origin: the blade's heel, blade flat on z = 0 towards +x."""
    from math import cos, pi, radians, sin
    dark, steel = K.material('tray_table_nylon', (.305, .304, .286), .32, .28), K.material('tray_table_neck', (.60, .60, .60), .28, .85)
    orange = K.material('tray_table_orange', (.94, .335, .044), .26)
    half = [(-.004, .006), (.003, .014), (.012, .030), (.022, .037), (.036, .039), (.054, .039), (.072, .039), (.084, .036), (.0915, .028), (.0947, .015)]
    o = [(x, -y) for x, y in half]+[(.095, 0)]+[(x, y) for x, y in reversed(half)]
    blade = K.loft('blade', [[(x, y, z) for x, y in o] for z in (0, .002)], dark)
    for y in (-.024, -.008, .008, .024):
        K.cut(blade, K.extrude('slot', K.rounded_rect((.028, y-.0024), (.076, y+.0024), .0022, 4), -.01, .01, dark))
    for p in blade.data.vertices:                        # thinner towards the front
        if p.co.z > .0015:
            p.co.z = .002-.001*min(1, max(0, (p.co.x-.015)/.08))
    e = radians(rise)

    def ring(x, w, h, turn=0., n=16):
        out = []
        for k in range(n):
            a = 2*pi*k/n
            c, s = cos(a), sin(a)
            u, v = w*abs(c)**.6*(1 if c > 0 else -1), h*abs(s)**.6*(1 if s > 0 else -1)
            u, v = u*cos(turn)-v*sin(turn), u*sin(turn)+v*cos(turn)
            out.append((-x*cos(e)+v*sin(e), u, x*sin(e)+v*cos(e)+.0030))
        return out
    neck = K.loft('neck', [ring(-.006, .0050, .0013)]+[ring(.004+.005*k, .0036, .0024, .55*k*(k < 21)) for k in range(22)]+[ring(.118, .0036, .0024)], steel)
    row = [(.112, .0062, .0045), (.1145, .0084, .0060),
           (.119, .0096, .0068)]+[(x, .0105, .0070) for x in [.124+.005*k for k in range(17)]]+[(.210, .0105, .0068),
           (.216, .0095, .0060), (.219, .0070, .0042)]
    return [blade, neck, K.loft('grip', [ring(*q[:3]) for q in row], orange)]


CUP_R, CUP_F, CUP_H = .048, .032, .048                    # the measuring cup's rim, foot and height


def _round_tip(handle, cx):
    """Ease only the eight chords around the free end, including their bevels."""
    import bmesh
    from mathutils import Vector
    bm = bmesh.new()
    bm.from_mesh(handle.data)
    edges = [e for e in bm.edges if min(v.co.x for v in e.verts) > cx-.0001 and e.calc_length() > .0039]
    # Split at 16% from each end to round the corners without exceeding the
    # old chord by 0.1 mm. The circular arc is over 0.10 mm away there.
    chords = [(a.co.copy(), b.co.copy()) for a, b in (e.verts for e in edges)]
    result = bmesh.ops.subdivide_edges(bm, edges=edges, cuts=2, use_grid_fill=True)
    added = [v for v in result['geom_inner'] if isinstance(v, bmesh.types.BMVert)]
    assert len(added) == 2*len(chords) == 64
    for a, b in chords:
        for start, end in ((a, b), (b, a)):
            third = start.lerp(end, 1/3)
            v = next(v for v in added if (v.co-third).length < 1e-6)
            point = start.lerp(end, .16)
            normal = Vector((point.x-cx, point.y, 0)).normalized()
            v.co = point+.000094*normal
    bm.to_mesh(handle.data)
    bm.free()


@K.model
def black_measuring_cup(r=CUP_R, foot=CUP_F, h=CUP_H, wall=.0018):
    """Black plastic measuring cup, 96 mm wide at its rim, 64 at its foot, 48 high; a flat handle from the rim, 70 long, with a hole. Origin on its foot, the handle along +x."""
    from math import cos, pi, sin
    black = K.material('tray_table_black', (.058, .052, .048), .29)
    s = lambda z: foot+.0015+(r-foot-.0015)*z/h
    cup = K.revolve('cup', [(0, .0004), (foot-.006, .0004), (foot-.005, 0), (foot-.0020, 0), (foot, .0008), (s(.003), .003),
                            (s(.014), .014), (s(.026), .026), (s(.038), .038), (r, h-.0006), (r-.0006, h),
                            (r-wall+.0004, h), (r-wall, h-.0006),
                            (s(.026)-wall, .026), (s(.004)-wall, .004), (foot-.004, .0022), (0, .0022)], black, 56)
    top, t = [(r-.0012, .016), (r+.006, .0112), (r+.016, .0088), (r+.036, .0088), (r+.050, .0105), (r+.060, .0110)], .0034
    o = top+[(r+.060+.011*sin(a), .011*cos(a)) for a in [pi*k/8 for k in range(1, 8)]]+[(x, -y) for x, y in reversed(top)]
    handle = K.extrude('handle', o[::-1], h-.0008-t, h-.0008, black, .0005, 1)
    _round_tip(handle, r+.060)
    K.cut(handle, K.extrude('hole', [(r+.056+.0095*cos(2*pi*k/20), .0058*sin(2*pi*k/20)) for k in range(20)], 0, .1, black))
    for p in handle.data.vertices:                       # it drops a little towards its end
        p.co.z -= .003*max(0, (p.co.x-r)/.07)
    return [cup, handle]


@K.model
def white_dinner_plate(r=.128, h=.021):
    """White china plate, 256 across; its middle flat to 76 mm, then a slope to the broad rim. z = 0 is its underside."""
    return [K.revolve('plate', [(0, .0015), (.064, .0015), (.065, 0), (.071, 0), (.078, .0030), (.090, .0085),
                                (r-.0020, h-.0036), (r, h-.0016), (r-.0014, h), (.0900, .0130), (.0820, .0082),
                                (.0760, .0060), (.0600, .0055), (.0300, .0055), (0, .0055)],
                      K.material('tray_table_china', (.955, .94, .876), .135), 96)]


# --- ring of a tray table's frame, held by two socket screws (HoloAssist z166-sep-01-22-gladom_disassemble, 7.3 to 42.7 s, CDLA-Permissive-2.0). Sizes from the pictures against the key, taken for a 4 mm one:
#     leg 17, screw head 10.5, so M6 with a 4 mm socket (ISO 7380), ring rod 7, pressed flat where the screws go through
RAIL, POST, HOOP, FLAT = .450, .480, .199, .0030         # height of the rails' top and of the legs' end; the ring's radius to the rod's middle; thickness of its flat places


@K.model
def gladom_frame(rail=RAIL, post=POST, at=HOOP, reach=.235):
    """White steel frame of a tray table: four legs, two crossing rails, two thin ones near the floor. ORIGIN: middle of the rails' top, z DOWN (as the threads want it: along the screws). M6 bores, 12 deep, at x = +-199 mm."""
    from math import pi, sqrt
    from models.metric_thread import tooth
    paint, knob = K.material('tray_table_paint', (.90, .90, .88), .35, .1), K.material('tray_table_bumper', (.80, .82, .82), .25)
    p = [K.move(K.revolve(f'leg_{i}', [(0, -rail), (.0085, -rail), (.0085, post-rail-.001), (.0075, post-rail), (0, post-rail)], paint, 24),
                (reach*np.cos(i*pi/2), reach*np.sin(i*pi/2), 0)) for i in range(4)]
    wide, d, pitch = .010, .006, .001
    r = d/2-3*sqrt(3)*pitch/16+.00015
    bar = K.box('rail', (-reach+.0080, -wide, -.018), (reach-.0080, wide, 0), paint)
    for s in (-1, 1):
        K.cut(bar, K.move(K.revolve('bore', [(0, -.0125), (r+.25*pitch, -.0125), (r+.25*pitch, .01), (0, .01)], paint, 24), (s*at, 0, 0)))
        p += [K.box(f'cross_{s}', (-wide, s*(reach-.0080) if s < 0 else wide+.0002, -.018), (wide, -wide-.0002 if s < 0 else reach-.0080, 0), paint),
              K.move(K.revolve(f'bumper_{s}', [(0, .0002), (.0050, .0002), (.0050, .003), (.0035, .0042), (0, .0042)], knob, 24), (s*(at-.021), 0, 0))]
        p.append(K.box(f'low_{s}', (-wide*.6, s*(reach-.0080) if s < 0 else .0062, -.40), (wide*.6, -.0062 if s < 0 else reach-.0080, -.388), paint))
    p.append(K.box('low', (-reach+.0080, -.006, -.40), (reach-.0080, .006, -.388), paint))
    p.append(bar)
    for o in p:
        K.move(o, rot=(180, 0, 0))
    for s in (-1, 1):                                    # after the turn: z down, first ridge at the rail's top
        p.append(K.move(tooth(r, pitch, .012, True, paint, 24, d=.006, play=.00015), (s*at, 0, 0)))
    return p


@K.model
def gladom_ring(r=HOOP, rod=.0035, flat=FLAT):
    """White steel ring, 398 across, rod 7 mm, at x = +-r pressed flat to 3 mm, with a 6.6 mm hole. Origin: its middle, on its underside, which is that of the flat places too."""
    from math import cos, pi, sin
    paint = K.material('tray_table_paint', (.90, .90, .88), .35, .1)
    hoop = K.revolve('hoop', [(r+rod*cos(2*pi*i/12), rod*(1+sin(2*pi*i/12))) for i in range(12)], paint, 144)
    for s in (-1, 1):
        K.cut(hoop, K.box('gap', (s*r-.02, -.0095, -.01), (s*r+.02, .0095, .02), paint))
    p = [hoop]
    for s in (-1, 1):
        out = [(s*r+x, y) for x, y in K.rounded_rect((-.0062, -.0110), (.0062, .0110), .003, 3)]
        tab = K.extrude(f'tab_{s}', out, 0, flat, paint)
        p.append(K.cut(tab, K.move(K.revolve('hole', [(0, -.01), (.0033, -.01), (.0033, .01), (0, .01)], paint, 32), (s*r, 0, 0))))
    return p


SOCKET, KEY = .00408, .00396                             # across flats: ISO 7380's socket 4.02 to 4.095, a 4 mm key 3.95 to 4.00


@K.model
def button_screw(length=.010, socket=SOCKET):
    """M6 x 10 button head screw (ISO 7380: head 10.5 across, 3.3 high, socket 4 mm, 2.3 deep). Origin on the head's underside, z along the shank. A corner of the socket lies on +x."""
    from models.metric_thread import metric_stud
    zinc = K.material('tray_table_zinc', (.55, .55, .54), .3, .8)
    head = K.revolve('head', [(0, -.0033), (.0030, -.0033), (.0040, -.0029), (.0048, -.0020), (.00525, -.0008), (.00525, 0), (0, 0)], zinc, 36)
    K.cut(head, K.loft('socket',
                       [[(x*k, y*k, z) for x, y in K.hexagon(socket)] for z, k in ((-.004, 1.12), (-.0033, 1.12), (-.0030, 1.), (-.0010, 1.))][::-1],
                       zinc))
    return [*metric_stud(length=length), head]


@K.model
def hex_key(flats=KEY, long=.065, short=.026, bend=.006):
    """4 mm hex key, legs 71 and 32 mm. Origin at the long leg's end, which has a small bevel; z along it, the short leg along +x at the top. Flat faces to +y and -y."""
    from math import cos, pi, sin
    steel = K.material('tray_table_key', (.36, .36, .36), .3, .85)
    row = [(0, 0, 0, .90), (0, .0003, 0, 1.)]+[(0, z, 0, 1.) for z in (.015, .030, .045, .055, long)]+[(bend*(1-cos(t)),
            long+bend*sin(t), t, 1.) for t in [i*pi/16 for i in range(1, 9)]]+[(bend+short*k/5, long+bend, pi/2,
            1.) for k in range(1, 6)]
    return [K.loft('key', [[(x+u*k*cos(a), y*k, z-u*k*sin(a)) for u, y in K.hexagon(flats)] for x, z, a, k in row], steel)]


@K.model
def pale_desk(x0=-.75, x1=.75, y0=-.45, y1=.55, ground=-.74):
    """Pale grey desk, its top at 0, with two dark screens standing at its back."""
    top, dark = K.material('pale_desk', (.72, .72, .71), .4), K.material('tray_table_screen', (.02, .02, .025), .3)
    foot = K.material('tray_table_stand', (.30, .30, .31), .4)
    p = [K.box('top', (x0, y0, -.030), (x1, y1, 0), top, .003, 2)]+[K.box(f'leg_{i}', (x-.03, y-.03, ground+.0002),
               (x+.03, y+.03, -.0302),
               top) for i, (x, y) in enumerate((x, y) for x in (x0+.06, x1-.06) for y in (y0+.06, y1-.06))]
    for i, (x, a) in enumerate(((-.36, 8), (.27, -6))):
        p += [K.move(o, (x, .46, 0),
                     (0, 0, a)) for o in (K.box(f'screen_{i}', (-.27, -.015, .10), (.27, .015, .43), dark, .004, 1),
                     K.box(f'neck_{i}', (-.03, .0152, .0122), (.03, .03, .25), foot),
                     K.box(f'base_{i}', (-.12, -.075, .0002), (.12, .080, .012), foot, .002, 1))]
    return p


# --- a coffee table lies on its top, one leg goes into its corner (RekaDaily-10k-raw, b6270be4..., 168-242 s, Apache-2.0). Sizes from the pictures against the thumb (20 mm) and against each other: leg 50, hole in its end .23 of that and .377 of it
# from the outer faces, slanted side at .62; hole in the slanted side 7.4 wide, 23.5 from the end; stud .12 thick. Leg and table are shortened for the arms' reach.
LEG = dict(side=.050, cut=.0310, long=.340, hole=.01885, wide=.0115, deep=.0375, cross=.0235, bore=.0074)
D6, P6, PLAY6 = .006, .001, .00015


def _ridge6(length, internal, mat, sectors=24):
    from models.metric_thread import tooth
    r = D6/2-3*3**.5*P6/16+(PLAY6 if internal else 0)
    return r, tooth(r, P6, length, internal, mat, sectors)


@K.model
def table_leg():
    """Red square leg, one long edge cut off at its end. Origin: the end with the holes, on the leg's middle line; the leg along +z, the slanted side towards +x (so the square's faces look along the diagonals)."""
    from math import cos, sin, pi
    a, c, long, h, wide, deep, cross, bore = LEG.values()
    red, wood = K.material('tray_table_leg_red', (.86, .13, .05), .32), K.material('tray_table_leg_bore', (.45, .20, .10), .7)
    pale = K.material('tray_table_leg_foot', (.74, .70, .62), .75)
    q = 2**-.5
    turn = lambda x, y: ((x+y-a)*q, (y-x)*q)             # from the outer corner's own x and y to the diagonal
    leg = K.extrude('leg', [turn(*p) for p in ((0, 0), (a, 0), (a, a), (0, a))], 0, long, red, .0012, 2)
    s, tip = (a+c)*q-a*q, a*q
    K.cut(leg, K.extrude('slant', [(s, -.010), (tip+.02, -.010), (tip+.02, .080), (tip+.004, .080), (s, .041)], -.05, .05, red, axes='xzy'))
    x = (2*h-a)*q
    K.cut(leg, K.move(K.revolve('end_hole', [(0, -.01), (wide/2+.0006, -.01), (wide/2+.0006, 0), (wide/2, .0006), (wide/2, deep), (0, deep)], wood, 32),
                      (x, 0, 0)))
    K.cut(leg, K.move(K.revolve('side_hole', [(0, x-wide/2-.004), (bore/2, x-wide/2-.004), (bore/2, s+.01), (0, s+.01)], wood, 24),
                      (0, 0, cross), (0, 90, 0)))
    return [K.paint(leg, pale, lambda p, n: p.z > long-.0002)]


@K.model
def barrel_nut(d=.010, long=.028):
    """Steel cylinder with an M6 thread across its middle. Origin in the middle, the cylinder along x, the thread along z from -4 to 4 mm."""
    steel = K.material('tray_table_zinc', (.72, .73, .75), .26, .85)
    r, tooth = _ridge6(.008, True, steel)
    b = K.move(K.revolve('barrel', [(0, -long/2), (d/2-.0006, -long/2), (d/2, -long/2+.0006), (d/2, long/2-.0006), (d/2-.0006, long/2), (0, long/2)], steel, 40), (0, 0, 0), (0, 90, 0))
    e = r+.25*P6
    K.cut(b, K.move(K.revolve('across', [(0, -.01), (e+.0065, -.01), (e, -.0038), (e, .0038), (e+.0065, .01), (0, .01)], steel, 24), (0, 0, 0), (0, 0, 5)))
    return [b, K.move(tooth, (0, 0, -.004))]


@K.model
def tray_stud(long=.042):
    """M6 threaded rod. Origin at one end, along +z."""
    steel = K.material('tray_table_stud_steel', (.50, .51, .52), .36, .8)
    r, tooth = _ridge6(long, False, steel)
    e = r-.25*P6
    return [K.revolve('rod', [(0, 0), (e, 0), (e, long), (0, long)], steel, 24), tooth]


TABLE = dict(wide=.44, long=.52, over=.024, board=.016, rail=.025, high=.048, gap=.0008, sheet=.0015, stand=.0025)


@K.model
def upturned_table():
    """Small coffee table on its top: orange board, four red rails with pale wood inside, a bent steel plate across each corner with one hole. Origin: the outer corner for the first leg, on the board's under side; rails along +x and +y."""
    from math import cos, sin, pi, radians
    W, L, over, board, rail, high, gap, sheet, stand = TABLE.values()
    a, c, cross = LEG['side'], LEG['cut'], LEG['cross']
    orange, under, red, pale, steel = K.material('tray_table_top_orange', (.88, .36, .07), .25), K.material('tray_table_top_under', (.72, .50, .30), .6), K.material('tray_table_leg_red', (.86, .13, .05), .32), K.material('tray_table_rail_wood', (.83, .72, .52), .6), K.material('tray_table_bracket', (.62, .64, .66), .33, .75)
    top = K.extrude('board', K.rounded_rect((-over, -over), (L+over, W+over), .03, 8), -board, 0, orange, .003, 2)
    K.paint(top, under, lambda p, n: n.z > .9)
    p, e, t = [top], a+gap, .012
    for i, (lo, hi, inner) in enumerate((((e, 0), (L-e, t), ((e, t), (L-e, rail))), ((e, W-t), (L-e, W), ((e, W-rail), (L-e, W-t))), ((0, e), (t, W-e), ((t, e), (rail, W-e))), ((L-t, e), (L, W-e), ((L-rail, e), (L-t, W-e))))):
        p += [K.box(f'rail_{i}', (*lo, 0), (*hi, high), red, .0008, 1), K.box(f'inner_{i}', (*inner[0], 0), (*inner[1], high-.0004), pale)]
    # the plate: along one rail, round a bend, across the corner, round, along the other rail
    m = (a+c)/2+stand/2**.5                              # the middle of its outer face lies on x = y = m
    def line(off):
        k, r = rail+off, .012-off                        # outer face at off = 0, inner at off = sheet; two bends of 45 degrees
        x = 2*m+off*2**.5-k                              # where the slanted face would meet the rail's
        b = r*0.41421356
        cx, cy = x+b, k+r
        arc = [(cx+r*cos(radians(-90-45*j/5)), cy+r*sin(radians(-90-45*j/5))) for j in range(6)]
        return [(.100, k)]+arc+[(y, x) for x, y in reversed(arc)]+[(k, .100)]
    plate = K.extrude('plate_0', line(0)+line(sheet)[::-1], .003, .043, steel)
    bore = K.extrude('slot', K.rounded_rect((-.0050, -.0040), (.0050, .0040), .0039, 6), -.02, .02, steel)
    K.cut(plate, K.move(K.move(bore, (0, 0, 0), (90, 0, 0)), (m, m, cross), (0, 0, 135)))
    p.append(plate)
    for i, (sx, sy) in enumerate(((-1, 1), (-1, -1), (1, -1)), 1):
        q = plate.copy(); q.data = plate.data.copy(); q.name = f'plate_{i}'; import bpy; bpy.context.scene.collection.objects.link(q)
        for v in q.data.vertices:
            v.co.x, v.co.y = (L-v.co.x if sx < 0 else v.co.x), (W-v.co.y if sy < 0 else v.co.y)
        if sx*sy < 0: q.data.flip_normals()
        p.append(q)
    return p


@K.model
def tiled_corner(x0=-.62, y1=.95, h=1.5):
    """Pale stone tiles, 40 cm, with thin dark joints; an ochre wall on the left and one behind. z = 0 is the tiles' top."""
    tile, joint, wall, skirt, dark = K.material('tray_table_tile', (.72, .66, .57), .3), K.material('tray_table_joint', (.36, .32, .27), .8), K.material('tray_table_ochre', (.80, .55, .34), .8), K.material('tray_table_skirt', (.58, .55, .50), .5), K.material('tray_table_door', (.05, .05, .055), .4)
    p, s, g = [K.box('ground', (x0-.05, -1.6, -.05), (1.9, y1+.05, -.004), joint)], .40, .0030
    x = x0
    k = 0
    while x < 1.9:
        y = y1-s
        while y > -1.7:
            p.append(K.box(f'tile_{k}', (x+g/2, max(y, -1.6)+g/2, -.0039), (min(x+s, 1.9)-g/2, y+s-g/2, 0), tile)); y -= s; k += 1
        x += s
    p += [K.box('left_wall', (x0-.05, -1.6, 0), (x0, y1, h), wall), K.box('back_wall', (x0-.05, y1, 0), (1.9, y1+.05, h), wall), K.box('left_skirt', (x0+.0001, -1.6, .0001), (x0+.010, y1-.0101, .08), skirt), K.box('back_skirt', (x0+.0001, y1-.010, .0001), (1.9, y1-.0001, .08), skirt)]
    p += [K.box(f'slat_{i}', (.35, y1-.035, .10+.07*i), (1.10, y1-.0101, .16+.07*i), dark, .004, 1) for i in range(19)]
    return p
