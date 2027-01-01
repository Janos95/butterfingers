"""Basket pressing, worktable and assembly room from HoloAssist z161, 626–641 s."""
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw

from models import kit as K
import bmesh


def _lattice(k, top, mat):
    """Crossed flat strands. Clip to the centre of the folded return so every end is captured.
    Each strand is one closed prism. Two heights give the joins a small lap without coplanar faces.
    """
    outline = np.array(K.rounded_rect((-.146, -.112), (.146, .112), .024, 6))
    bm = bmesh.new()
    delta = np.roll(outline, -1, axis=0)-outline
    for sense in (-1, 1):
        # Lines x +/- y/2 = constant. Intersect both edges of each strand with the tray.
        u = outline @ [1., sense*.5]
        du = np.roll(u, -1)-u
        for offset in np.arange(-22, 23)*.009:
            edges = []
            for edge in (offset-.00082, offset+.00082):
                cut = (u < edge) != (u+du < edge)
                points = outline[cut]+delta[cut]*((edge-u[cut])/du[cut])[:, None]
                if len(points) == 2:
                    points = points[np.argsort(points[:, 1])]
                    edges.extend(points if edge < offset else points[::-1])
            if len(edges) != 4:
                continue
            bottom = top-.00165+sense*.00035
            # Short faces keep the ray tracer's bounding boxes close to the strips.
            # Only split along the length, so the shape and hole size stay the same.
            start, end = np.array(edges)[[0, 3]], np.array(edges)[[1, 2]]
            spans = max(1, round(np.linalg.norm(end[0]-start[0])/.032))
            for i, pair in enumerate(np.linspace(start, end, spans+1)):
                ring = [bm.verts.new((x, y, z)) for z, side in ((bottom, pair), (bottom+.00105, pair[::-1]))
                        for x, y in side]
                if i in (0, spans):
                    bm.faces.new(ring)
                if i:
                    for j in range(4):
                        bm.faces.new((last[j-1], last[j], ring[j], ring[j-1]))
                last = ring
    return K._object(f'lattice_{k}', bm, mat)


def basket(k, z, paint):
    """Closed section swept round a rounded rectangle. Rolled mouth, slight draft, folded mesh seat."""
    # (inset, height) in mm, measured up from the existing lip. Keep the original support rails.
    section = [(0, 1), (-1, 2), (-1, 5), (0, 7), (1, 8), (2, 74), (3, 77),
               (5, 79), (7, 80), (12, 80), (12, 78), (7, 78), (4, 76),
               (3.4, 74), (2.4, 7), (3, 4), (3, 2), (2, 1)]
    bm = bmesh.new()
    loops = []
    for inset, height in section:
        w, d = .1545-inset*.001, .120-inset*.001
        path = K.rounded_rect((-w, -d), (w, d), .032-inset*.001, 6)
        loops.append([bm.verts.new((x, y, z+height*.001)) for x, y in path])
    for a, b in zip(loops, loops[1:]+loops[:1]):
        for i in range(len(a)):
            bm.faces.new((a[i-1], a[i], b[i], b[i-1]))
    skirt = K._object(f'pressing_{k}', bm, paint)
    parts = [skirt, _lattice(k, z+.080, K.material('expanded_steel', (.102, .099, .095), .38, .18))]
    # The posts meet the rounded ends by short pressed straps, with domed heads on the inside.
    for x in (-1, 1):
        for y in (-1, 1):
            p = (x*.155, y*.101, z+.044)
            lug = K.box('saddle', (-.010, -.014, -.013), (.010, .014, .013), paint, .003, 1)
            parts.append(K.move(lug, p, (0, 0, x*y*26)))
            head = K.revolve('fastener', [(0, 0), (.005, 0), (.005, .001), (.003, .002), (0, .002)], paint, 12)
            parts.append(K.move(head, (x*.152, y*.094, z+.044), (0, -x*90, 0)))
    return parts


def collars(x, y):
    """Sleeve seam and welds on the other foot bar, away from the working corner."""
    bead = K.material('seam', (.092, .088, .084), .42, .15)
    parts = []
    for s in (-1, 1):
        profile = [(.0095, -.001), (.0103, -.0006), (.0105, 0), (.0097, .0008)]
        parts.append(K.move(K.revolve('splice', profile, bead, 20), (-x, s*.001, -.0118), (90, 0, 0)))
        # Intersection curve of the two tubes.
        path = []
        for i in range(21):
            a = i*pi/10
            dx = .0097*cos(a)
            path.append((-x+dx, s*(y-(.010**2-dx**2)**.5), -.0118+.0097*sin(a)))
        # Leave a small gap where the weld stops.
        path[-1] = tuple(.92*a+.08*b for a, b in zip(path[-1], path[-2]))
        parts.append(K.sweep('weld', path, K.circle(.0008, 5), bead, (0, 1, 0)))
    return parts


def _tools():
    """The stamped spanner and blue/black driver lying beyond the legs on the white top."""
    blue = K.material('overmould', (.035, .405, .73), .31)
    rubber = K.material('grip', (.059, .064, .072), .58)
    steel = K.material('tool_steel', (.79, .8, .82), .27, .78)
    outline = [(-.007, .0066), (.005, .0066), (.008, 0), (.005, -.0066), (-.007, -.0066),
               (-.007, -.009), (0, -.012), (.009, -.011), (.017, -.005), (.065, -.005),
               (.069, -.007), (.075, -.006), (.078, -.003), (.078, .003), (.075, .006),
               (.069, .007), (.065, .005), (.017, .005), (.009, .011), (0, .012), (-.007, .009)]
    key = K.extrude('spanner', outline, 0, .002, steel)
    K.cut(key, K.move(K.revolve('hole', [(0, -.001), (.003, -.001), (.003, .003), (0, .003)], steel, 12), (.071, 0, 0)))
    K.move(K.bevel(key, .00035, 1), (.327, .055, 0), (0, 0, -68))

    profile = [(0, -.100), (.0018, -.100), (.003, -.093), (.003, 0), (.013, 0),
               (.0145, .002), (.0145, .011), (.0115, .016), (.011, .024), (.014, .047),
               (.015, .064), (.0145, .081), (.0125, .091), (.009, .094), (0, .094)]
    driver = K.revolve('screwdriver', profile, blue, 24)
    K.paint(driver, steel, lambda c, n: c.z < 0)
    K.paint(driver, rubber, lambda c, n: .014 < c.z < .09 and
            (c.z < .064 or cos(6*np.arctan2(c.y, c.x)) < .7))
    # Rest on the hilt and the grip. Tip points towards the trolley.
    K.move(driver, rot=(89.55, 0, 0))
    K.move(driver, (.252, -.117, .0145), (0, 0, 23))
    return [driver, key]


@K.model
def rashult_table():
    """The white pedestal worktable, retaining the original flat 447 mm radius contact surface."""
    rng = np.random.default_rng(621)
    rgb = np.array([236, 232, 225])+rng.normal(0, 1.4, (768, 768, 1))
    image = Image.fromarray(rgb.astype('uint8'))
    pen = ImageDraw.Draw(image, 'RGBA')
    for _ in range(45):
        x, y = rng.integers(90, 680, 2)
        pen.line((x, y, x+rng.integers(-10, 10), y+rng.integers(1, 21)), (91, 85, 78, 18))
    path = K.TEX/'rashult_top.jpg'
    image.save(path, quality=94)
    laminate = K.material('ivory', rough=.39, image=path)
    edge = K.material('edge_band', (.79, .774, .74), .41)
    steel = K.material('pedestal', (.57, .58, .57), .39, .52)
    top = K.revolve('top', [(0, -.028), (.445, -.028), (.448, -.027), (.450, -.024),
                            (.450, -.003), (.4492, -.0012), (.447, 0), (0, 0)], edge, 96)
    K.fit_uv(K.paint(top, laminate, lambda c, n: n.z > .99), (-.45, -.45), (.45, .45))
    leg = K.revolve('leg', [(0, -.70), (.214, -.70), (.22, -.694), (.22, -.685), (.21, -.681),
                            (.048, -.67), (.03, -.658), (.03, -.055), (.13, -.036), (.13, -.028), (0, -.028)], steel, 40)
    return [top, leg, *_tools()]


def _chair():
    """Office chair with pale five-star base and dark upholstered seat."""
    alloy = K.material('chair_frame', (.75, .75, .72), .39, .32)
    dark = K.material('castor_shell', (.21, .22, .218), .47)
    rng = np.random.default_rng(81)
    texture = K.TEX/'rashult_weave.jpg'
    y, x = np.indices((384, 384))
    weave = 4*((x+y) % 3)+rng.normal(0, 5, x.shape)
    Image.fromarray(np.clip([44, 51, 54]+weave[..., None], 0, 255).astype('uint8')).save(texture, quality=92)
    cloth = K.material('upholstery', image=texture, rough=.84)
    parts = [K.revolve('lift', [(0, .069), (.044, .069), (.044, .13), (.027, .15), (.027, .31),
                               (.018, .31), (.018, .415), (0, .415)], alloy, 16)]
    for i in range(5):
        a = 72*i+10
        spoke = K.sweep('spoke', [(.032, 0, .107), (.15, 0, .102), (.304, 0, .069)],
                        K.rounded_rect((-.021, -.014), (.021, .014), .006, 1), alloy, (0, 1, 0))
        wheel = K.revolve('roller', [(0, -.022), (.018, -.022), (.018, -.019), (.029, -.019),
                                    (.029, .019), (.018, .019), (.018, .022), (0, .022)], dark, 12)
        K.paint(wheel, alloy, lambda c, n: abs(c.z) > .019)
        K.move(wheel, (.304, 0, .029), (90, 0, 0))
        fork = K.box('socket', (.288, -.014, .041), (.322, .014, .07), alloy, .005, 1)
        parts.extend(K.move(ob, rot=(0, 0, a)) for ob in (wheel, fork, spoke))
    parts += [K.extrude('seat', K.rounded_rect((-.24, -.235), (.24, .225), .082, 4), .41, .474, cloth, .017, 2),
              K.box('back_stay', (-.031, .187, .39), (.031, .254, .8), alloy, .013, 1),
              K.extrude('seat_back', K.rounded_rect((-.22, .555), (.22, .984), .087, 4), .182, .24, cloth, .018, 2, 'xzy')]
    for ob in (parts[-1], parts[-3]):
        K.box_uv(ob, .24)
    return [K.move(ob, (1.22, -.53, 0), (0, 0, -119)) for ob in parts]


def _packing():
    """Open shipping carton with folded flaps, a packing slip, and a yellow latch case."""
    board = K.material('kraft', (.68, .505, .326), .82)
    tape = K.material('packing_tape', (.56, .418, .268), .36)
    yellow = K.material('tool_yellow', (.98, .68, .055), .38)
    black = K.material('tool_case', (.08, .077, .068), .5)
    paper = K.material('paper', (.88, .86, .79), .82)
    carton = [K.box('box_bottom', (-.197, -.145, 0), (.197, .145, .005), board)]
    for s in (-1, 1):
        side = K.box('side', (-.195, -.002, 0), (.195, .002, .154), board)
        end = K.box('end', (-.002, -.145, 0), (.002, .145, .154), board)
        flap = K.box('fold', (-.191, -.002, 0), (.191, .002, .141), board)
        corner = K.box('tab', (-.002, -.14, 0), (.002, .14, .125), board)
        carton += [K.move(side, (0, s*.143, 0)), K.move(end, (s*.195, 0, 0)),
                   K.move(flap, (0, s*.143, .153), (-s*(86+23*s), 0, 0)),
                   K.move(corner, (s*.195, 0, .153), (0, s*28, 0))]
    carton += [K.box('tape', (-.024, -.1453, .043), (.024, -.144, .153), tape),
               K.move(K.box('slip', (-.07, -.095, .005), (.07, .095, .006), paper), (.09, -.011, 0), (0, 0, 13))]
    case = [K.box('shell', (-.223, -.134, 0), (.223, .134, .097), black, .018, 2),
            K.box('lid', (-.222, -.133, .097), (.222, .133, .128), yellow, .012, 2),
            K.box('inset', (-.158, -.10, .127), (.158, .10, .131), black, .002, 1),
            K.box('ticket', (-.136, -.079, .131), (-.028, -.016, .1314), paper)]
    label = Image.new('RGB', (432, 252), '#ede9df')
    pen = ImageDraw.Draw(label)
    pen.rectangle((14, 14, 418, 76), fill='#2b2d30')
    for y in (99, 121, 143, 165, 187):
        pen.line((20, y, 190-y%17, y), fill='#4d4f51', width=6)
    rng = np.random.default_rng(161)
    for x in np.arange(225, 410, 5):
        pen.line((x, 98, x, 212), fill='#202023', width=int(rng.integers(1, 5)))
    path = K.TEX/'rashult_ticket.png'
    label.save(path)
    case[-1].data.materials[0] = K.material('case_ticket', image=path, rough=.65)
    K.fit_uv(case[-1], (-.136, -.079), (-.028, -.016))
    for x in (-.14, .14):
        case.append(K.box('catch', (x-.022, -.146, .064), (x+.022, -.13, .113), yellow, .004, 1))
    handle = [(-.088, -.129, .072), (-.088, -.167, .072), (-.075, -.18, .072),
              (.075, -.18, .072), (.088, -.167, .072), (.088, -.129, .072)]
    case.append(K.sweep('handle', handle, K.rounded_rect((-.012, -.01), (.012, .01), .006, 1), black, (0, 0, 1)))
    for x in (.02, .054, .088, .122):
        case.append(K.box('rib', (x, -.084, .13), (x+.014, .083, .138), black, .003, 1))
    return ([K.move(ob, (.94, -1.22, 0), (0, 0, 149)) for ob in carton] +
            [K.move(ob, (.28, -1.47, 0), (0, 0, 167)) for ob in case])


@K.model
def rashult_room():
    """Dark flecked carpet, gathered drape and equipment around the assembly area."""
    rng = np.random.default_rng(161)
    flecks = rng.normal(0, .042, (768, 768))
    flecks += rng.normal(0, .026, (192, 192)).repeat(4, 0).repeat(4, 1)
    rgb = np.clip(np.array([.265, .268, .244])+flecks[..., None], 0, 1)
    path = K.TEX/'rashult_carpet.jpg'
    Image.fromarray((rgb*255).astype('uint8')).save(path, quality=94)
    carpet = K.material('loop_pile', rough=.95, image=path)
    white = K.material('walls', (.813, .804, .765), .83)
    linen = K.material('drape', (.615, .513, .456), .88)
    trim = K.material('skirting', (.245, .233, .222), .58)
    parts = [K.box_uv(K.box('floor', (-2.5, -2.5, -.1), (2.3, 2.1, 0), carpet), .93),
             K.box('ceiling', (-2.5, -2.5, 3.), (2.3, 2.1, 3.1), white)]
    for a, b in [((-2.5, -2.5), (2.3, -2.4)), ((-2.5, 2.), (2.3, 2.1)),
                 ((-2.5, -2.4), (-2.4, 2.)), ((2.2, -2.4), (2.3, 2.))]:
        parts.append(K.box('wall', (*a, 0), (*b, 3.), white))
        parts.append(K.box('baseboard', (a[0]-.012, a[1]-.012, 0), (b[0]+.012, b[1]+.012, .109), trim))
    front = [(u, .052*sin(35*u)+.013*cos(17*u)) for u in np.linspace(-1.33, 1.33, 128)]
    drape = K.extrude('curtain', front+[(u, v+.006) for u, v in reversed(front)], .025, 2.77, linen)
    parts.append(K.move(drape, (.49, -2.196, 0)))
    # Broad twin diffusers, like the long white reflections in the castor.
    panel = K.material('diffuser', (1., .991, .975), .45, emit=17.)
    for x, y in [(-.61, -.67), (.58, .47)]:
        parts += [K.box('fitting', (x-.23, y-.63, 2.91), (x+.23, y+.63, 3.), white, .012, 1),
                  K.box('panel', (x-.21, y-.61, 2.9), (x+.21, y+.61, 2.91), panel, .004, 1)]
    return parts+_chair()+_packing()
