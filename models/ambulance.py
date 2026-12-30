"""Models: Assembly101 c08c green-and-white rescue ambulance van.

Measured from C10115 (top-down, ~1.22 mm/px) and C10118 (side, ~0.56 mm/px),
nusar-2021_action_both_9035-c08c_9035_user_id_2021-02-04_172543 (CC BY-NC 4.0).
Units in metres, +X front of van, +Y left, +Z up.
"""
from models import kit as K, ambulance_decals as F
from models.kit import model

STUD_P = 6.5    # half-pitch of 2x2 stud group (13 mm pitch), mm
STUD_H = 4.5    # stud height, mm
CHAS_H = 38.0   # chassis top z, mm
DECK_X = -32.0  # rear deck center x on chassis, mm
CAB_X = 34.0    # cab / interior center x on chassis, mm


def _mats():
    return dict(
        black=F.plastic('black', F.INK, .39),
        charcoal=F.plastic('charcoal', '#26262a', .32),
        green=F.plastic('green', F.LIME),
        grey=F.plastic('grey', F.GREY),
        white=F.plastic('white', F.MILK),
        red=F.plastic('red', '#b90b2c', .16),
        blue=F.plastic('blue', '#054b9c', .16),
    )


def _mb(name, a, b, m, r=0., seg=2):
    return K.box(name, tuple(v / 1000 for v in a), tuple(v / 1000 for v in b), m, r / 1000, seg)


def _grip_box(name, a, b, m, step=5.5):
    """Box with points every `step` mm along its XY perimeter so Franka jaws never sink into smooth faces."""
    x0, y0, z0 = (v / 1000 for v in a)
    x1, y1, z1 = (v / 1000 for v in b)
    rect = K.subdivide([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], step / 1000)
    return K.extrude(name, rect, z0, z1, m)


def _tube(name, ri, ro, z0, z1, m, at=(0, 0, 0), c=.25, n=24):
    if ri > 0:
        p = [(ri, z0), (ro, z0), (ro, z1 - c), (ro - c, z1), (ri + c, z1), (ri, z1 - c)]
    else:
        p = [(0, z0), (ro - c, z0), (ro, z0 + c), (ro, z1), (0, z1)]
    return K.move(K.revolve(name, [(a / 1000, b / 1000) for a, b in p], m, n), tuple(v / 1000 for v in at))


def _round_edges(ob, radius):
    """Bisect only chords on the exposed fillets, preserving every original vertex.

    Each new point travels from its chord midpoint towards the circular profile
    (spherical at a corner), by at most 0.095 mm. Don't split flats or lower
    fillets at seating faces.
    """
    import bmesh
    from mathutils import Vector

    mesh = ob.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    r = radius * .001
    lo = Vector(min(v.co[i] for v in bm.verts) + r for i in range(3))
    hi = Vector(max(v.co[i] for v in bm.verts) - r for i in range(3))

    def offset(p):
        c = Vector(min(max(p[i], lo[i]), hi[i]) for i in range(3))
        return p - c

    edges = [e for e in bm.edges if min(v.co.z for v in e.verts) >= lo.z - 1e-7
             and offset((e.verts[0].co + e.verts[1].co) * .5).length < r - 1e-6]
    old = {tuple(v.co) for v in bm.verts}
    bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1)
    for v in bm.verts:
        if tuple(v.co) in old:
            continue
        d = offset(v.co)
        v.co += d.normalized() * min(.000095, max(0., r - d.length))
    bm.to_mesh(mesh)
    bm.free()
    return ob


def _lightbar(prefix, cx, z0, M):
    """Red (+y), white (mid), blue (-y) beacon bar."""
    bar = [
        _mb(f'{prefix}_r', (cx - 4.5, 4.5, z0), (cx + 4.5, 13.5, z0 + 7.5), M['red'], 2.2),
        _mb(f'{prefix}_w', (cx - 4.5, -4.5, z0), (cx + 4.5, 4.5, z0 + 7.5), M['white'], 1.2),
        _mb(f'{prefix}_b', (cx - 4.5, -13.5, z0), (cx + 4.5, -4.5, z0 + 7.5), M['blue'], 2.2),
    ]
    return [_round_edges(p, r) for p, r in zip(bar, (2.2, 1.2, 2.2))]


@model
def ambulance_chassis():
    """Black lower chassis, z=0 on table, flat top at z=38 mm from x=-62 to +66, +x front."""
    M = _mats()
    m = M['black']
    side = [(-62, 10), (-53, 0), (55, 0), (66, 10), (66, 38), (-62, 38)]
    body = K.extrude('body', [(x / 1000, z / 1000) for x, z in side], -.022, .022, m, axes='xzy')
    # Front bumper keyway slot at +x (x=48..68, y=-14.5..14.5, z=29.0..34.8)
    K.cut(body, _mb('slot', (48, -14.5, 29.0), (68, 14.5, 34.8), m))
    F.deck_print(body, chassis=True)
    parts = [body]
    # Rear 2x2 hollow studs (for rear deck) and front 2x2 hollow studs (for interior block)
    for gx in (DECK_X, CAB_X):
        for sx in (-1, 1):
            for sy in (-1, 1):
                parts.append(_tube('stud', 2.25, 3.5, CHAS_H - .1, CHAS_H + STUD_H, m, (gx + sx * STUD_P, sy * STUD_P, 0)))
    # Four stub axles at x=-36 and x=+34
    for ax in (-36, 34):
        for s in (-1, 1):
            parts.append(K.move(
                K.revolve('axle', [(.0032, .0217), (.0068, .0217), (.0068, .034), (.0060, .035), (.0032, .035)], m, 20),
                (ax / 1000, 0, .014), (-90 * s, 0, 0)
            ))
    # Side tank detail between axles
    for s in (-1, 1):
        parts.append(_mb('tank', (-10, s * 23.5 - 2.0, 10), (10, s * 23.5 + 2.0, 24), m, .8))
    F.tank_print(parts[-2:])
    return parts


@model
def ambulance_interior():
    """Black interior seat/console block. Bottom rim at z=0, seats face +x.
    Outer base 42 x 46 mm (symmetric under 180 deg rotation), 4 underside pins into chassis studs."""
    M = _mats()
    m = M['charcoal']
    base = _grip_box('base', (-21, -23, 0), (21, 23, 8.5), m, 5.5)
    K.cut(base, _mb('hollow', (-18.5, -20.5, -1), (18.5, 20.5, 5.4), m))
    parts = [base]
    # Four locating pins inside the hollow underside (r=1.45 in ri=2.25 -> 0.8 mm radial play)
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(_tube('pin', 0, 1.45, .6, 5.5, m, (sx * STUD_P, sy * STUD_P, 0), .35, 16))
    # Backrest wall at rear (-x)
    back = K.extrude('back', [(x / 1000, z / 1000) for x, z in ((-20, 8.4), (-14, 8.4), (-16, 25), (-20, 25))], -.0195, .0195, m, .0008, 2, axes='xzy')
    parts.append(back)
    # Two bucket seat cushions
    for s in (-1, 1):
        parts.append(_mb('cushion', (-14.5, s * 10.5 - 7.5, 8.4), (3.5, s * 10.5 + 7.5, 13.5), m, 1.0))
    # Dashboard at front (+x) and steering wheel on left (+y)
    parts.append(_mb('dash', (11.5, -19.5, 8.4), (20, 19.5, 18.0), m, 1.2))
    parts.append(K.move(_tube('wheel_rim', 3.5, 5.2, 0, 2.0, m, (0, 0, 0), .2, 18), (.0085, .0095, .020), (0, -55, 0)))
    parts.append(_mb('col', (8.5, 8.3, 15.0), (13.0, 10.7, 19.5), m, .4))
    return parts


@model
def ambulance_cab():
    """Green front cab shell. Bottom rests flat on chassis z=38 mm (local z=0), +x front.
    Inner cavity x in [-22.5, +22.5], y in [-24.5, +24.5] encloses ambulance_interior (42x46) with 1.5 mm per side."""
    M = _mats()
    m = M['green']
    P = []
    # Lower perimeter walls around interior cavity (z=0..19); front_low & rear_low sit solidly on chassis top (x_world in [10.5, 60])
    P.append(_mb('rear_low', (-24.5, -27.2, 0), (-22.5, 27.2, 19.0), m))
    P.append(_mb('front_low', (22.5, -27.2, 0), (25.5, 27.2, 19.0), m))
    for s in (-1, 1):
        y0, y1 = sorted((s * 24.5, s * 27.2))
        P.append(_grip_box('side_low', (-24.5, y0, 0), (25.5, y1, 19.0), m, 6.0))
        # Outer wheel-arch fender skirts (y = +-27..+-32.5), both ends at z=-7.0 so cab stands dead-level on table!
        f0, f1 = sorted((s * 27.0, s * 32.5))
        P.append(_mb('fender_top', (-23.5, f0, 8.0), (33.5, f1, 14.5), m, 1.0))
        P.append(_mb('fender_back', (-23.5, f0, -7.0), (-15.5, f1, 9.0), m, .8))
        P.append(_mb('fender_front', (21.5, f0, -7.0), (33.5, f1, 9.0), m, .8))
        # B-pillar (rear side solid wall beside window)
        p0, p1 = sorted((s * 22.8, s * 27.2))
        P.append(_grip_box('b_pillar', (-24.5, p0, 18.9), (-11.0, p1, 47.0), m, 6.0))
        # Upper door sill rail (good graspable faces!)
        P.append(_grip_box('top_rail', (-11.2, p0, 42.5), (15.5, p1, 47.0), m, 5.5))
        # Sloping A-pillar (front windshield post)
        P.append(K.extrude('a_pillar', [(x / 1000, z / 1000) for x, z in ((22.5, 18.9), (26.0, 18.9), (16.5, 47.0), (12.5, 47.0))], p0 / 1000, p1 / 1000, m, axes='xzy'))
        # Lower door window sill
        P.append(_mb('door_sill', (-11.2, p0, 18.9), (22.7, p1, 22.5), m))
    # Rear cab upper wall with small rear window
    P.append(_mb('rear_top', (-24.5, -22.9, 39.0), (-20.0, 22.9, 47.0), m))
    P.append(_mb('rear_mid', (-24.5, -22.9, 18.9), (-20.0, 22.9, 26.0), m))
    for s in (-1, 1):
        y0, y1 = sorted((s * 12.0, s * 22.9))
        P.append(_mb('rear_side', (-24.5, y0, 25.8), (-20.0, y1, 39.2), m))
    # Windshield header bar
    P.append(_mb('ws_top', (12.0, -22.9, 42.5), (16.5, 22.9, 47.0), m))
    # Front hood / nose (x_local = +22.5..+33.5 -> x_world = +56.5..+67.5, solidly over chassis top x=+66!)
    hood = _grip_box('hood', (22.5, -25.0, 0.0), (33.5, 25.0, 18.5), m, 6.0)
    K.cut(hood, _mb('hood_cut', (25.5, -21.0, -1.0), (31.0, 21.0, 14.5), m))
    P.append(hood)
    for p in P:
        if p.name.startswith('fender_'):
            _round_edges(p, 1. if p.name.startswith('fender_top') else .8)
    F.cab_print(P)
    return P


@model
def ambulance_cab_roof():
    """Grey beacon cab roof cap. Bottom rim at z=0 (rests on cab top z=38+47=85 mm); rests flat on its plug (z=-3.0) on table."""
    M = _mats()
    m = M['grey']
    P = [
        _grip_box('cap', (-24.5, -27.4, 0), (16.5, 27.4, 11.5), m, 5.5),
        # Underside locating plug dropping into cab roof opening (cab opening: x in [-20, +12], y in [-22.8, +22.8])
        _mb('plug', (-18.4, -21.2, -3.0), (10.4, 21.2, .1), m, .4),
    ]
    for s in (-1, 1):
        P.append(K.move(_tube('ear', 0, 5.5, -1.2, 1.2, m, (0, 0, 0), .4, 48), (-.016, s * .0286, .0055), (90, 0, 0)))
    F.roof_print(P[0], P[2:])
    P += _lightbar('cab_lb', -1.0, 11.3, M)
    return P


@model
def ambulance_bumper():
    """Grey front bumper. Bottom of bar and tongue flush at z=0 (stands dead-flat on table; sits at z=29.2 mm in chassis slot z=29.0..34.8)."""
    M = _mats()
    m = M['grey']
    parts = [
        _grip_box('bar', (0.0, -29.0, 0.0), (9.0, 29.0, 17.5), m, 5.0),
        _grip_box('tongue', (-18.5, -13.0, 0.0), (0.5, 13.0, 4.2), m, 5.0),
    ]
    F.bumper_print(parts[0])
    return parts


@model
def ambulance_rear_deck():
    """Green rear deck with 4 tall corner posts. Bottom rim at z=0 (rests on chassis z=38 mm).
    Shorter rear skirt (-x) and raised rear lip distinguish rear (-x) from front (+x)."""
    M = _mats()
    m = M['green']
    deck = _grip_box('deck', (-41.0, -32.0, 0), (41.0, 32.0, 10.0), m, 6.0)
    K.cut(deck, _mb('hollow', (-22.0, -21.0, -1.0), (22.0, 21.0, 5.4), m))
    F.deck_print(deck)
    P = [deck]
    # 4 underside pins into chassis rear studs
    for sx in (-1, 1):
        for sy in (-1, 1):
            P.append(_tube('pin', 0, 1.45, .6, 5.5, m, (sx * STUD_P, sy * STUD_P, 0), .35, 16))
    # Side fender skirts with wheel arch cutout shifted slightly toward rear (-x) as in video
    for s in (-1, 1):
        f0, f1 = sorted((s * 24.5, s * 32.0))
        P.append(_mb('skirt_r', (-41.0, f0, -10.0), (-24.0, f1, 1.0), m, .8))
        P.append(_mb('skirt_f', (16.0, f0, -10.0), (41.0, f1, 1.0), m, .8))
    # Small rear bumper step extending 3 mm at -x so rear end is clearly readable before white box goes on
    P.append(_mb('rear_step', (-43.5, -24.0, 0.0), (-40.8, 24.0, 6.0), m, .8))
    # Four tall green corner posts (inset at +-29, +-21 so outer radius 4.1 clears white_box cavity +-35, +-27 by 1.9 mm)
    for sx in (-1, 1):
        for sy in (-1, 1):
            P.append(_tube('post', 1.8, 4.1, 9.8, 43.0, m, (sx * 29.0, sy * 21.0, 0), .5, 20))
    return P


@model
def ambulance_white_box():
    """White rear ambulance box shell. Bottom rim at z=0 (rests on rear deck z=48 mm)."""
    M = _mats()
    m = M['white']
    outer = _grip_box('outer', (-39.0, -31.0, 0), (39.0, 31.0, 38.0), m, 6.0)
    K.cut(outer, _mb('cav', (-35.5, -27.5, -1.0), (35.5, 27.5, 33.5), m))
    K.cut(outer, _mb('win', (-22.0, -33.0, 13.0), (22.0, 33.0, 27.0), m))
    K.cut(outer, _mb('rdoor', (-41.0, -14.0, -1.0), (-33.0, 14.0, 30.0), m))
    F.box_print(outer)
    P = [outer]
    # 4 corner socket bosses inside the roof corners (ri=5.1 over ro=4.1 posts -> 1.0 mm radial play, chamfered entry)
    for sx in (-1, 1):
        for sy in (-1, 1):
            P.append(_tube('sock', 5.1, 7.0, 22.0, 34.0, m, (sx * 29.0, sy * 21.0, 0), .5, 24))
    # Rear lightbar on white box roof
    P += _lightbar('box_lb', -31.0, 37.8, M)
    # 4 raised studs on top of white box roof for the green roof hatch
    for sx in (-1, 1):
        for sy in (-1, 1):
            P.append(_tube('rstud', 2.25, 3.5, 37.8, 42.0, m, (-2.0 + sx * STUD_P, sy * STUD_P, 0), .25, 20))
    return P


@model
def ambulance_roof_hatch():
    """Green rear roof hatch cover. Bottom rim at z=0 (rests on white box roof z=86 mm).
    Vertical 5.8 mm base skirt provides flat vertical faces for the jaws; tapered cap above."""
    M = _mats()
    m = M['green']
    skirt = _grip_box('skirt', (-22.0, -28.0, 0.0), (37.0, 28.0, 6.2), m, 5.5)
    K.cut(skirt, _mb('cav', (-15.5, -21.5, -1.0), (27.5, 21.5, 5.1), m))
    b_loop = [(-22, -28), (7.5, -28), (37, -28), (37, 0), (37, 28), (7.5, 28), (-22, 28), (-22, 0)]
    t_loop = [(-17, -23), (6.5, -23), (30, -23), (30, 0), (30, 23), (6.5, 23), (-17, 23), (-17, 0)]
    cap = K.loft('cap', [
        [(x / 1000, y / 1000, 0.0060) for x, y in b_loop],
        [(x / 1000, y / 1000, 0.0098) for x, y in t_loop],
    ], m)
    F.hatch_print(cap)
    P = [skirt, cap]
    for sx in (-1, 1):
        for sy in (-1, 1):
            P.append(_tube('hpin', 0, 1.45, .6, 5.3, m, (-2.0 + sx * STUD_P, sy * STUD_P, 0), .35, 16))
    return P


@model
def ambulance_table():
    return F.bench(_mats())
