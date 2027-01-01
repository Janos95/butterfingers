"""ILIAD's lab on 7 May 2023, 16:51 (DROID ILIAD+sbd7d2c6+2023-05-07-16h-51m-11s): a red and black microwave with a blue plastic cup on it, a yellow work table half under a white cloth, a black wire box, a marker,
a small lid, an orange sofa, dark curtains."""
from math import sin

import numpy as np

from models import kit as K, textures as T


@K.model
def microwave_blue_cup(r=.0426, foot=.0288, h=.114, wall=.0028, rgb=(.025, .13, .52)):
    """Blue plastic cup, 114 mm high, a little wider in its upper 16 mm. Rings every 4.5 mm where the jaws hold it."""
    blue = K.material('bedroom_cup_%02d%02d%02d' % tuple(round(99*v) for v in rgb), rgb, .28)

    def side(z):
        return foot+(r-.0012-foot)*(z/h) if z < h-.0165 else r-.0004*(h-z)/.0165
    zs = [.002, .012, .030, .048, .062]+list(np.arange(.0665, h-.0168, .0045))
    up = [(side(z), float(z)) for z in zs]
    band = [(side(z), float(z)) for z in (h-.0160, h-.0125, h-.0080, h-.0040, h-.0010)]
    out = [(0, .0015), (foot-.004, .0015), (foot-.003, 0), (foot-.0005, 0)]+up+band
    lip = [(r-.0008, h), (r-wall+.0006, h)]
    inner = [(rr-wall, z) for rr, z in (band+[])[::-1]]+[(side(z)-wall, float(z)) for z in zs[::-1][:-1]]+[(foot-wall-.001, .0045), (0, .0045)]
    return [K.revolve('cup', out+lip+inner, blue, 48)]


@K.model
def red_microwave(w=.473, d=.355, h=.297):
    """Microwave with a red front: x from the left edge as seen from the front, y inwards from the front's upper edge, z = 0 the table; red arc of a handle, black field of keys at the right."""
    red, black = K.material('bedroom_mw_red', (.50, .012, .020), .14, .35), K.material('bedroom_mw_black', (.028, .028, .030), .28)
    glass = K.material('bedroom_mw_glass', (.035, .032, .030), .06)
    key, keys = K.material('bedroom_mw_key', (.55, .56, .56), .5), []
    f = .012                                               # feet
    body = K.box('body', (.002, .034, f), (w-.002, d, h), black, .006, 2)
    out = [(.0335, f+.002), (.0335, h-.001), (.014, h-.001), (.004, h-.006), (0, h-.016), (.001, h*.5), (.012, f+.016), (.020, f+.002)]
    front = K.extrude('front', [(y, z) for y, z in out][::-1], 0, w, red, axes='yzx')
    parts = [body, front]
    at = lambda z: float(np.interp(z, [f+.016, h*.5, h-.016], [.012, .001, 0]))           # the front's face at a height
    lean = float(np.degrees(np.arctan2(.011, h*.5-f-.016)))
    lo, hi = .040, h-.050
    # flat panes stand just proud of the face, in two halves as the face bends in the middle
    for n, x0, x1, m in (('pane', .036, w*.625, glass), ('field', w*.695, w-.022, black)):
        parts.append(K.extrude(n, [(at(hi)-.0004, hi), (at(hi)-.0016, hi), (at(h*.5)-.0016, h*.5), (at(lo)-.0016, lo),
                                   (at(lo)-.0004, lo), (at(h*.5)-.0004, h*.5)], x0, x1, m, axes='yzx'))
    # keys
    kx = np.linspace(w*.735, w-.045, 4)
    for i in range(2):
        keys += [(x, h*.70-.019*i, .011, .0055) for x in kx]
    keys += [(w*.735, h*.57-.021*i, .010, .0065) for i in range(4)]+[(w*.735+.030, h*.27, .017, .0065), (w*.735+.062, h*.27, .017, .0065)]
    for i, (x, z, a, b) in enumerate(keys):
        y = at(z)-.0018
        parts.append(K.box(f'key_{i}', (x-a, y-.0010, z-b), (x+a, y, z+b), key, .0008, 1))
    # the handle: a red arc
    x = w*.655
    arc = [(x, at(.052)-.002, .052), (x, at(.06)-.026, .066), (x, -.030, h*.36), (x, -.036, h*.52), (x, -.030, h*.68),
           (x, -.024, h-.050), (x, at(h-.038)-.002, h-.036)]
    parts.append(K.sweep('handle', K.smooth(arc, 6), K.oval(0, 0, .0095, .006, .006, 2.4, 14), red, (1, 0, 0)))
    parts += [K.move(K.revolve(f'foot_{i}', [(0, 0), (.011, 0), (.012, f-.0004), (0, f-.0004)], black, 20),
                     (a, b, 0)) for i, (a, b) in enumerate(((.04, .07), (w-.04, .07), (.04, d-.04), (w-.04, d-.04)))]
    return parts


@K.model
def wire_box(size=(.106, .099, .057)):
    """Open black box of wire mesh with a light blue plastic spatula lying askew in it; its long side along x, origin in the middle of its floor."""
    a, b, h = size
    black, mesh = K.material('bedroom_box_black', (.018, .018, .020), .5), K.material('bedroom_box_mesh', (.13, .135, .15), .6)
    sky = K.material('bedroom_spatula', (.36, .60, .78), .45)
    t = .0022
    walls = [K.box('floor', (-a/2, -b/2, 0), (a/2, b/2, .002), mesh)]
    outer, inner = K.rounded_rect((-a/2, -b/2), (a/2, b/2), .003, 2), K.rounded_rect((-a/2+t, -b/2+t), (a/2-t, b/2-t), .002, 2)
    n = len(outer)
    import bmesh
    import bpy
    bm = bmesh.new()
    v = [[bm.verts.new((*p, z)) for p in o] for o, z in ((outer, .0022), (outer, h), (inner, h), (inner, .0022))]
    for i in range(n):
        j = (i+1) % n
        for k in range(4):
            q = (k+1) % 4
            bm.faces.new((v[k][i], v[k][j], v[q][j], v[q][i]))
    me = bpy.data.meshes.new('walls')
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    ring = bpy.data.objects.new('walls', me)
    bpy.context.collection.objects.link(ring)
    me.materials.append(mesh)
    K.paint(ring, black, lambda c, nn: c.z > h-.0005)
    walls.append(ring)
    rim = K.sweep('rim_dummy', [(-.001, 0, .02), (.001, 0, .02)], K.circle(.0005, 6), black)
    bpy.data.objects.remove(rim)
    for i, (x, y) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        walls.append(K.box(f'post_{i}', (x*(a/2+.0008)-.0035, y*(b/2+.0008)-.0035, .0002), (x*(a/2+.0008)+.0035, y*(b/2+.0008)+.0035, h+.001), black))
    p0, p1 = np.array([-.030, .028, .0125]), np.array([.066, -.036, h+.018])
    spoon = K.sweep('spatula', [tuple(p0+(p1-p0)*s) for s in np.linspace(0, 1, 9)], K.oval(0, 0, .0070, .0016, .0016, 3., 12), sky, (.55, .83, 0))
    return walls+[spoon]


@K.model
def red_marker(r=.0092, length=.118):
    """Red whiteboard marker, white end, red cap. It lies along x, the cap at +x, its lowest line at z = 0, origin in its middle."""
    red, white = K.material('bedroom_mk_red', (.80, .045, .025), .35), K.material('bedroom_mk_white', (.88, .88, .86), .35)
    label = K.material('bedroom_mk_label', (.80, .22, .22), .4)
    L = length/2
    prof = [(0, -L), (r-.0012, -L), (r, -L+.0012)]+[(r, z) for z in np.arange(-L+.006, .022, .0050)]+[(r, .0225),
            (r, .0265), (r-.0005, .0305), (r-.0008, L-.004), (r-.002, L), (0, L)]
    m = K.revolve('marker', [(float(a), float(b)) for a, b in prof], white, 24)
    K.paint(m, label, lambda c, n: -.037 < c.z < .0215)
    K.paint(m, red, lambda c, n: c.z > .0268)
    return [K.move(m, (0, 0, r), (0, 90, 0))]


@K.model
def microwave_small_lid(r=.062):
    """Small black pot lid with a steel edge and a black knob, lying on its edge."""
    dark, steel = K.material('bedroom_lid_dark', (.045, .045, .050), .18), K.material('bedroom_lid_steel', (.62, .62, .64), .25, .9)
    lid = K.revolve('lid', [(0, .010), (r*.6, .008), (r-.003, .002), (r-.003, 0), (r, 0), (r, .0040), (r-.004, .0052),
                            (r*.6, .0135), (r*.25, .0165), (.0040, .0170), (.0040, .0215), (.0125, .0225), (.0140, .0265),
                            (.0130, .0310), (.0110, .0325), (0, .0325)], dark, 48)
    K.paint(lid, steel, lambda c, n: np.hypot(c.x, c.y) > r-.0045)
    return [lid]


def _board(path):
    """Yellow particle board: speckles and stains, 1 m wide."""
    n, g = 1024, np.random.default_rng(116)
    fine, spots, wide = T._noise(n, n, (260, 260), 31), T._noise(n, n, (90, 90), 32), T._noise(n, n, (5, 5), 33)
    a = np.array([.735, .575, .325])*(.80+.17*fine+.12*spots+.13*wide)[..., None]
    y, x = np.mgrid[0:n, 0:n]
    for _ in range(26):
        cx, cy, s = g.integers(0, n), g.integers(0, n), g.integers(2, 7)
        a[(x-cx)**2+(1.8*(y-cy))**2 < s*s] *= .72
    return T._save(path, np.clip(a, 0, 1))


@K.model
def microwave_work_table(ground=-.72, deep=.92, wide=1.56, cloth=(-.612, -.55), gap=.0006):
    """The table: x away from the arm from its near edge, y = 0 its left edge, it runs to -y; z = 0 its top. The right part lies under a white cloth that begins at y = cloth (near edge, far edge). Two marks of green tape, a black number."""
    board, edge = K.material('bedroom_board', rough=.45, image=_board(K.TEX/'bedroom_board.jpg')), K.material('bedroom_board_edge', (.42, .27, .14), .7)
    white, green = K.material('bedroom_cloth', (.86, .86, .85), .9), K.material('bedroom_tape', (.10, .60, .28), .55)
    frame, ink = K.material('bedroom_frame', (.42, .43, .45), .5, .4), K.material('bedroom_ink', (.06, .04, .03), .6)
    top = K.box_uv(K.box('top', (0, -wide, -.036), (deep, 0, 0), board, .002, 1), 1.)
    K.paint(top, edge, lambda c, n: abs(n.z) < .5)
    c0, c1 = cloth
    parts = [top, K.extrude('cloth', [(-.004, c0), (-.004, -wide-.004), (deep-.004, -wide-.004), (deep-.004, c1)], .0002, .0008+gap, white)]
    parts += [K.box('cloth_front', (-.0056, -wide-.004, -.20), (-.0042, c0-.004, .0012), white)]
    parts += [K.box(f'leg_{i}', (x, y, ground+.0002), (x+.05, y+.05, -.0364), frame, .003,
                    1) for i, (x, y) in enumerate(((.05, -.10), (deep-.10, -.10), (.05, -wide+.05), (deep-.10, -wide+.05)))]
    parts += [K.box(f'rail_{i}', (.1002, y, -.090), (deep-.1002, y+.03, -.0364), frame) for i, y in enumerate((-.09, -wide+.06))]

    def strip(name, a, b, w, m=green, z=.0009):
        a, b = np.array(a), np.array(b)
        u = (b-a)/np.linalg.norm(b-a)
        s = np.array([-u[1], u[0]])*w/2
        return K.extrude(name, [tuple(a-s), tuple(b-s), tuple(b+s), tuple(a+s)], .0002, z, m)
    parts += [strip('tape_a', (.19, -.420), (.24, -.420), .022), strip('tape_b', (.2150, -.4315), (.2150, -.468), .020),
              strip('tape_c', (.135, -.560), (.185, -.572), .022), strip('tape_d', (.1720, -.5850), (.1780, -.6080), .018)]
    parts += [strip('ink_a', (.322, -.512), (.333, -.514), .0022, ink),
              strip('ink_b', (.322, -.522), (.333, -.519), .0022, ink),
              strip('ink_c', (.318, -.530), (.336, -.534), .0022, ink)]
    return K.cut_up(parts)


@K.model
def microwave_dark_lab(ground=-.852, h=1.75):
    """The room, in the arm's frame: dark curtains behind the table and at the right, between them the lab: shelves, desks, a white robot; to the left (+y) an orange sofa, desks with screens; strip lights."""
    M = K.material
    floor, wall = M('microwave_lab_floor', (.13, .14, .17), .95), M('microwave_lab_wall', (.66, .67, .68), .85)
    curtain, black = M('microwave_lab_curtain', (.105, .110, .125), .95), M('microwave_lab_black', (.03, .03, .033), .5)
    white, wood = M('microwave_lab_white', (.82, .83, .85), .5), M('microwave_lab_wood', (.62, .50, .32), .6)
    orange, lamp = M('microwave_lab_orange', (.70, .27, .030), .9), M('microwave_lab_lamp', (1., .98, .95), .5, emit=11.)
    blue, grey = M('microwave_lab_blue', (.20, .30, .50), .6), M('microwave_lab_grey', (.42, .43, .45), .6)
    card, screen = M('microwave_lab_card', (.46, .32, .19), .8), M('microwave_lab_screen', (.05, .06, .08), .2)
    X0, X1, Y0, Y1 = -2.4, 4.6, -4.8, 4.2
    parts = [K.box('floor', (X0, Y0, ground-.05), (X1, Y1, ground), floor),
             K.box('ceiling', (X0, Y0, h), (X1, Y1, h+.05), wall),
             K.box('wall_far', (X1+.0002, Y0, ground), (X1+.08, Y1, h), wall),
             K.box('wall_near', (X0-.08, Y0, ground), (X0-.0002, Y1, h), wall),
             K.box('wall_left', (X0, Y1+.0002, ground), (X1, Y1+.08, h), wall), K.box('wall_right', (X0, Y0-.08, ground), (X1, Y0-.0002, h), wall)]
    # curtains: a wavy sheet from a to b
    for n, a, b in (('behind', (1.105, .760), (1.480, -1.060)), ('side', (.330, -1.330), (-1.6, -1.560))):
        a, b = np.array(a), np.array(b)
        u = (b-a)/np.linalg.norm(b-a)
        s, k = np.array([-u[1], u[0]]), int(np.linalg.norm(b-a)/.03)
        mid = [a+(b-a)*i/k+s*(.012+.010*sin(1.9*i)+.006*sin(.7*i+1)) for i in range(k+1)]
        parts.append(K.extrude(f'curtain_{n}', [tuple(p) for p in mid]+[tuple(p+s*.006) for p in mid[::-1]], ground+.02, h-.02, curtain))
    # the sofa at the left
    sofa = [K.box('sofa_base', (-.75, 1.62, ground+.10), (1.12, 2.40, ground+.30), orange, .02, 2),
            K.box('sofa_seat', (-.60, 1.56, ground+.302), (.97, 2.22, ground+.44), orange, .04, 3),
            K.box('sofa_back', (-.75, 2.222, ground+.302), (1.12, 2.44, ground+.86), orange, .05, 3),
            K.box('sofa_arm', (.972, 1.58, ground+.302), (1.12, 2.22, ground+.62), orange, .05, 3),
            K.box('sofa_arm_2', (-.75, 1.58, ground+.302), (-.602, 2.22, ground+.62), orange, .05, 3)]
    sofa += [K.box('tray', (.42, 1.72, ground+.4402), (.74, 1.94, ground+.50), M('microwave_lab_sky', (.25, .55, .80), .5), .01, 2)]
    parts += sofa
    # desks with screens behind the sofa, and beyond the curtain's end
    for i, (x, y, a, b) in enumerate(((-.7, 3.10, 1.5, .7), (1.2, 2.55, 1.6, .75), (2.2, -2.60, 1.5, .7), (3.1, -3.6, 1.2, .7))):
        parts += [K.box(f'desk_{i}', (x, y, ground+.70), (x+a, y+b, ground+.735), wood, .003,
                        1)]+[K.box(f'desk_{i}_leg_{k}', (px, py, ground+.0002), (px+.04, py+.04, ground+.6998),
                        grey) for k, (px, py) in enumerate(((x+.03, y+.03), (x+a-.07, y+.03), (x+.03, y+b-.07), (x+a-.07, y+b-.07)))]
        g = np.random.default_rng(7+i)
        for k in range(4):
            q = x+.08+.36*k
            if q+.30 > x+a:
                break
            hh = (.36, .12, .30, .16)[(k+i) % 4]
            parts.append(K.box(f'on_desk_{i}_{k}', (q, y+.25, ground+.7352),
                               (q+.22+.08*g.random(), y+.25+(.03 if hh > .2 else .25), ground+.7352+hh),
                               (screen, card, screen, white, blue)[(k+2*i) % 5], .003, 1))
    # shelves and a white robot in the gap
    parts += [K.box(f'rack_{k}', (3.6, -1.95, z), (4.2, -.95, z+.03),
                    white) for k, z in enumerate((ground+.12, ground+.60, ground+1.08, ground+1.56))]+[K.box(f'rack_post_{k}',
                    (px, py, ground+.0002), (px+.04, py+.04, ground+1.75),
                    white) for k, (px, py) in enumerate(((3.558, -1.992), (4.202, -1.992), (3.558, -.948), (4.202, -.948)))]
    parts += [K.box(f'bin_{k}', (3.62, -1.90+.32*(k % 3), (ground+.16, ground+.64, ground+1.12)[k//3]),
                    (4.1, -1.62+.32*(k % 3), (ground+.42, ground+.90, ground+1.36)[k//3]),
                    (white, card, blue, grey, white, black, white, blue, card)[k], .006, 1) for k in range(9)]
    parts += [K.box('robot_foot', (2.55, -3.3, ground+.0002), (3.0, -2.8, ground+.35), black, .02, 2),
              K.box('robot_body', (2.66, -3.2, ground+.3502), (2.90, -2.9, ground+1.45), blue, .03, 2)]
    parts += [K.sweep(f'robot_arm_{i}',
                      K.smooth([(2.655, y, ground+1.36), (2.45, y+s*.22, ground+1.50), (2.25, y+s*.34, ground+1.20), (2.10, y+s*.20, ground+1.05)], 5),
                      K.circle(.045, 12), white, (0, 0, 1)) for i, (y, s) in enumerate(((-3.10, -1), (-2.98, 1)))]
    parts += [K.box(f'lamp_{i}{j}', (px, py, h-.03), (px+.18, py+1.2, h-.0004), lamp) for i, px in enumerate((-.6, 2.0)) for j, py in enumerate((-2.4, .9))]
    return K.cut_up(parts)
