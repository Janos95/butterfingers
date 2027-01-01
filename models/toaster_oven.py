"""The white toaster oven of DROID TRI+52ca9b6a+2023-10-18 (18.24 h to 18.28 h) with its two dials, and the white kitchen it stands in."""
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K, textures as T
from models.gas_range import _tiles

DIAL = dict(top=.1435, low=.0670)                        # the dials' axes above the counter
TOP, LEFT, RIGHT, DEEP = .205, .306, -.030, .275         # the oven's top, its two ends as seen along y, its depth
FLOOR, WALL, EDGE, SIDE, HIGH = -.9370, .297, -.362, -1.60, 1.25      # floor, wall behind the counter, the counter's front edge, the wall at its right end, the ceiling; from the counter's top
END, WIDE = .660, 1.90                                   # the counter's other end; the far wall of the room behind


def _scale(path):
    """The printed panel beside the door, 54 x 176 mm: a ring of dots round the low dial, an arc round the top one."""
    w, h, s = 540, 1760, 10
    im = Image.new('RGB', (w, h), (214, 217, 208))
    d = ImageDraw.Draw(im)
    ink = (62, 64, 62)
    font = ImageFont.load_default(30)
    for n, z in DIAL.items():
        cx, cy = 265, h-int((z-.0265)*1000*s)
        dot = lambda a, r: d.ellipse([cx+247*sin(a)-r, cy-247*cos(a)-r, cx+247*sin(a)+r, cy-247*cos(a)+r], fill=ink)
        if n == 'low':
            for k in range(24):
                dot(2*pi*k/24, 9 if k in (0, 2, 6, 18) else 5)
        else:
            d.arc([cx-247, cy-247, cx+247, cy+247], 60, 170, fill=ink, width=9)
            for a in (0., 1.0, 1.5, 1.9):
                dot(a, 9)
        d.text((cx-110, cy-330), 'TEMP/MODE' if n == 'top' else 'TIME BAKING', fill=ink, font=font, anchor='mm')
    im.save(path)
    return path


def _dial(name, cap):
    """White dial, 42 mm across, with a straight blade across it that stands 28 mm out and grows narrower; upright at zero. Its axis is x, its back at x = -.0006."""
    disc = K.move(K.revolve(name, [(0, .0006), (.0200, .0006), (.0212, .0012), (.0212, .0022), (.0200, .0032), (0, .0038)], cap, 48), rot=(0, -90, 0))

    def ring(x, half, wide):
        h = half-.0035
        side = [(wide, v) for v in np.linspace(-h, h, 8)]
        end = [(wide*cos(a), h+.0035*sin(a)) for a in np.linspace(0, pi, 7)[1:-1]]
        half_ = side+end
        return [(x, u, v) for u, v in half_+[(-u, -v) for u, v in half_]]
    blade = K.loft('blade', [ring(-.0030, .0195, .0062), ring(-.0080, .0190, .0059), ring(-.0125, .0183, .0056),
                             ring(-.0165, .0172, .0053), ring(-.0205, .0158, .0050), ring(-.0245, .0146, .0047),
                             ring(-.0268, .0138, .0045), ring(-.0280, .0128, .0036)], cap)
    K.join(disc, blade)
    return disc


@K.model
def white_toaster_oven():
    """White toaster oven, 336 x 275 x 205 mm. x into it from the plane of its front, y along the front, z = 0 the counter under its feet; the origin is below the two dials, which stand one above the other at its -y end and
    turn about +x (to the right, as seen by who stands before it), zero = blade upright. The door does not open."""
    white, plate = K.material('locking_pot_oven_white', (.80, .81, .77), .30), K.material('locking_pot_oven_plate', (.86, .87, .85), .25)
    cap = K.material('locking_pot_oven_cap', (.88, .89, .88), .28)
    glass, rubber = K.material('locking_pot_oven_glass', (.030, .032, .034), .06), K.material('locking_pot_black', (.015, .015, .016), .5)
    brown, slot = K.material('locking_pot_oven_brown', (.30, .23, .15), .5), K.material('locking_pot_oven_slot', (.20, .20, .18), .7)
    body = K.box('oven_body', (0, RIGHT, .0240), (DEEP, LEFT, TOP), white, .011, 4)
    K.cut(body, K.box('rebate', (-.05, .0335, .0350), (.0100, .2985, .1930), white))
    parts = [body]
    panel = K.box('oven_panel', (-.0004, RIGHT+.0040, .0265), (.004, .0280, .2025),
                  K.material('locking_pot_oven_panel', rough=.35, image=_scale(K.TEX/'locking_pot_oven_panel.png')))
    parts.append(K.fit_uv(panel, (RIGHT+.0040, .0265), (.0280, .2025), (1, 2), flip=True))
    # the door: dark pane, a white band below with two raised corners, the top rail with the handle
    parts += [K.box('oven_pane', (.0050, .0340, .0355), (.0098, .2980, .1925), glass, .0008, 1),
              K.box('oven_seam', (-.0012, .0290, .0280), (-.0002, .0330, .1980), brown)]
    band = [(.0335, .0300), (.2985, .0300), (.2985, .1040), (.2930, .1050), (.2870, .1010), (.2850, .0850), (.2790, .0690),
            (.2690, .0590), (.2560, .0550), (.0760, .0550), (.0630, .0590), (.0530, .0690), (.0470, .0850), (.0450, .1010),
            (.0390, .1050), (.0335, .1040)]
    parts.append(K.extrude('oven_band', band, -.0085, -.0042, plate, .0012, 2, axes='yzx'))
    parts.append(K.box('oven_rail', (-.0085, .0600, .1760), (-.0042, .2720, .1980), plate, .0015, 2))
    arc = [(-.0087, .0750), (-.0170, .0800), (-.0290, .1050), (-.0340, .1400), (-.0350, .1660), (-.0340, .1920),
           (-.0290, .2270), (-.0170, .2520), (-.0087, .2570)]
    parts.append(K.extrude('oven_handle', arc, .1850, .1945, plate, .003, 3))
    parts.append(K.extrude('oven_lamp', [(.001+.0068*cos(t), .1880+.0040*sin(t)) for t in np.linspace(0, 2*pi, 25)[:-1]],
                           -.0022, -.0006, K.material('locking_pot_oven_lamp', (.42, .04, .02), .2), axes='yzx'))
    parts += [K.box(f'oven_slot_{i}{j}', (x, RIGHT-.0006, z), (x+.040, RIGHT-.0001, z+.0040),
                    slot) for i, x in enumerate((.075, .130, .185)) for j, z in enumerate((.171, .157, .143, .085, .071, .057))]
    parts += [K.move(K.revolve(f'oven_foot_{i}', [(0, 0), (.0095, 0), (.0110, .0238), (0, .0238)], rubber, 20),
                     (x, y, 0)) for i, (x, y) in enumerate(((.022, -.010), (.022, .285), (.250, -.010), (.250, .285)))]
    joints = {}
    for n, z in DIAL.items():
        p = _dial(n, cap)
        joints[n] = K.hinged(p, (-.0006, 0, z), (-.30, 4.4), 0., (1., 0., 0.))
        parts.append(p)
    return parts, joints


def _curtain(path):
    """White cloth with red and dark flowers."""
    r, n = np.random.default_rng(11), 512
    im = Image.new('RGB', (n, n), (222, 220, 212))
    d = ImageDraw.Draw(im)
    for c, m, s in (((120, 128, 112), 150, 13), ((60, 66, 80), 110, 11), ((150, 30, 34), 90, 15)):
        for x, y in r.integers(0, n, (m, 2)):
            for a in r.uniform(0, 2*pi, 4):
                u, v = x+s*.7*cos(a), y+s*.7*sin(a)
                d.ellipse([u-s*.5, v-s*.5, u+s*.5, v+s*.5], fill=c)
    im.save(path)
    return path


def _front(name, lo, hi, mat, face, out, along):
    """A cupboard door with a raised panel: lo, hi in (along, z); face is its plane, out the side it looks to (-1 or 1), along 'x' or 'y'."""
    def ring(d, h):
        p = [(lo[0]+d, lo[1]+d), (hi[0]-d, lo[1]+d), (hi[0]-d, hi[1]-d), (lo[0]+d, hi[1]-d)]
        q = [(face+out*h, u, v) if along == 'y' else (u, face+out*h, v) for u, v in p]
        return q
    ob = K.loft(name, [ring(0, .0004), ring(0, .017), ring(.003, .019), ring(.050, .019), ring(.058, .011), ring(.072, .011), ring(.095, .018)], mat)
    return ob


@K.model
def oven_kitchen(light=9.):
    """The kitchen round the toaster oven, in the oven's frame: counter and walls of white tiles, a sink under a window with a flowered curtain, white cupboards above and round the corner, the room behind with two dark doorways."""
    tile = K.material('locking_pot_k_tiles', rough=.12, image=_tiles(K.TEX/'locking_pot_k_tiles.jpg', 1024, 4, (.86, .86, .80)))
    wall, paint = K.material('locking_pot_k_wall', (.66, .66, .60), .85), K.material('locking_pot_k_paint', (.83, .84, .82), .35)
    steel, dark = K.material('locking_pot_k_nickel', (.55, .53, .49), .3, .9), K.material('locking_pot_k_dark', (.05, .07, .12), .8)
    sink, floor = K.material('locking_pot_k_sink', (.88, .88, .85), .15), K.material('locking_pot_k_floor', (.52, .52, .50), .45)
    chrome = K.material('locking_pot_chrome', (.75, .75, .76), .15, 1.)
    P, x0, y1 = .115*4, -2.1, 3.6                        # a tile measures 115 mm
    parts = []

    def tiles(ob, at):
        """Lay the tiles so that joints run through the point `at`."""
        uv = ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')
        for f in ob.data.polygons:
            a = max(range(3), key=lambda i: abs(f.normal[i]))
            i, j = [(1, 2), (0, 2), (0, 1)][a]
            for li in f.loop_indices:
                p = ob.data.vertices[ob.data.loops[li].vertex_index].co
                uv.data[li].uv = (p[i]-at[i])/P, 1-(p[j]-at[j])/P
        return ob
    joint = (.012, -.060, 0.)
    # the counter with a hole for the sink
    sx, sy = (-.300, .170), (-1.150, -.425)
    top = K.box('counter', (EDGE, SIDE+.0002, -.040), (WALL-.0002, END, 0), tile, .010, 3)
    K.cut(top, K.box('hole', (sx[0], sy[0], -.1), (sx[1], sy[1], .1), tile))
    parts.append(tiles(top, joint))
    basin = K.box('sink', (sx[0]-.012, sy[0]-.012, .0002), (sx[1]+.012, sy[1]+.012, .0070), sink, .003, 2)
    K.cut(basin, K.box('hole', (sx[0]+.004, sy[0]+.004, -.1), (sx[1]-.004, sy[1]-.004, .1), sink))
    parts.append(basin)
    a, b, c, e = sx[0]+.0010, sx[1]-.0010, sy[0]+.0010, sy[1]-.0010
    bowl = K.box('sink_bowl', (a, c, -.190), (b, e, -.0002), sink, .002, 1)
    for u, v in ((c+.008, -.800), (-.785, e-.008)):
        K.cut(bowl, K.box('hollow', (a+.008, u, -.180), (b-.008, v, .05), sink, .03, 3))
    parts.append(bowl)
    parts += [K.box('counter_body', (EDGE+.030, SIDE+.0002, FLOOR+.10), (WALL-.0002, END, -.1920), paint),
              K.box('counter_plinth', (EDGE+.090, SIDE+.0002, FLOOR+.0004), (WALL-.0002, END, FLOOR+.0998), dark),
              K.box('counter_rail', (EDGE+.030, SIDE+.0002, -.1918), (EDGE+.060, END, -.0402), paint)]
    # walls, ceiling, floor
    parts += [K.box('floor', (x0-.1, SIDE-.1, FLOOR-.1), (WIDE+.1, y1+.1, FLOOR), floor),
              K.box('ceiling', (x0-.1, SIDE-.1, HIGH), (WIDE+.1, y1+.1, HIGH+.1), wall),
              K.box('wall_counter', (WALL, SIDE-.1, FLOOR+.0002), (WALL+.1, END+.10, HIGH-.0002), wall),
              K.box('wall_side', (x0-.1, SIDE-.1, FLOOR+.0002), (WALL-.0002, SIDE, HIGH-.0002), wall),
              K.box('wall_dining', (WALL+.1002, END, FLOOR+.0002), (WIDE-.0002, END+.10, HIGH-.0002), wall),
              K.box('wall_right', (WIDE, END, FLOOR+.0002), (WIDE+.1, y1+.1, HIGH-.0002), wall),
              K.box('wall_far', (x0-.1, y1, FLOOR+.0002), (WIDE-.0002, y1+.1, HIGH-.0002), wall),
              K.box('wall_back', (x0-.1, SIDE+.0002, FLOOR+.0002), (x0, y1-.0002, HIGH-.0002), wall)]
    parts.append(tiles(K.box('splash', (WALL-.0070, -.3300, .0002), (WALL-.0002, END, .4730), tile), (.0, .014, .055)))
    parts.append(tiles(K.box('splash_low', (WALL-.0070, SIDE+.0002, .0002), (WALL-.0002, -.3302, .2900), tile), (.0, .014, .055)))
    parts.append(tiles(K.box('splash_foot', (WALL-.0160, SIDE+.0002, .0002), (WALL-.0072, END, .0530), tile, .003, 2), (.0, .014, .055)))
    # window with curtain over the sink
    parts += [K.box('window_sky', (WALL-.0080, -1.46, .3400), (WALL-.0002, -.42, 1.10), K.material('locking_pot_k_sky', (.45, .60, .95), .3, emit=.5)),
              K.box('window_sill', (WALL-.050, -1.52, .3050), (WALL-.0002, -.36, .3350), paint, .004, 2),
              K.box('window_jamb', (WALL-.022, -.4190, .3352), (WALL-.0002, -.3400, 1.12), paint, .003, 1),
              K.box('window_jamb_far', (WALL-.022, -1.5400, .3352), (WALL-.0002, -1.4610, 1.12), paint, .003, 1)]
    fold = [(WALL-.045+.010*sin(k*.9), -.43-.0085*k) for k in range(120)]
    parts.append(K.box_uv(K.extrude('curtain', fold+[(x+.0025, y) for x, y in fold[::-1]], .4000, 1.06,
                                    K.material('locking_pot_k_curtain', rough=.9, image=_curtain(K.TEX/'locking_pot_k_curtain.png'))), .30))
    # cupboards over the oven, their doors look to -x
    cab = [(-.330, .067), (.073, .560)]
    parts.append(K.box('cabinet', (.0202, -.3380, .4750), (WALL-.0002, .5700, HIGH-.0002), paint))
    for i, (u, v) in enumerate(cab):
        parts.append(_front(f'cabinet_door_{i}', (u, .4950), (v, HIGH-.05), paint, .0200, -1, 'y'))
        k = v-.045 if i == 0 else u+.045
        parts.append(K.move(K.revolve(f'cabinet_knob_{i}',
                                      [(0, 0), (.0080, 0), (.0050, .010), (.0140, .018), (.0150, .026), (.0080, .031), (0, .032)],
                                      chrome, 24), (.0006, k, .550), (0, -90, 0)))
    # round the corner: counter, cupboards below and above, along the side wall
    n0, n1 = x0+.35, EDGE-.0004
    parts += [tiles(K.box('side_counter', (n0, SIDE+.0002, -.040), (n1, SIDE+.600, 0), tile, .010, 3), joint),
              K.box('side_body', (n0, SIDE+.0002, FLOOR+.10), (n1+.0300, SIDE+.560, -.0402), paint),
              K.box('side_plinth', (n0, SIDE+.0002, FLOOR+.0004), (n1, SIDE+.500, FLOOR+.0998), dark),
              K.box('side_cabinet', (n0, SIDE+.0002, .5600), (.2300, SIDE+.300, HIGH-.0002), paint)]
    for i in range(5):
        u = -.120-.385*i
        parts.append(_front(f'side_door_{i}', (u-.380, .5750), (u, HIGH-.05), paint, SIDE+.3002, 1, 'x'))
        parts.append(K.move(K.revolve(f'side_knob_{i}', [(0, 0), (.0060, 0), (.0040, .008), (.0110, .016), (.0060, .024), (0, .025)], chrome, 20),
                            (u-(.040 if i % 2 else .340), SIDE+.3194, .620), (-90, 0, 0)))
    for i in range(3):
        u = n1-.010-.400*i
        parts += [_front(f'side_low_{i}', (u-.390, FLOOR+.115), (u, -.215), paint, SIDE+.5602, 1, 'x'),
                  K.box(f'side_drawer_{i}', (u-.390, SIDE+.5604, -.200), (u, SIDE+.5780, -.052), paint, .004, 2)]
        parts += [K.move(K.revolve(f'side_pull_{i}{j}', [(0, 0), (.0060, 0), (.0040, .008), (.0110, .016), (.0060, .024), (0, .025)], chrome, 20),
                         (u-w, y, z),
                         (-90, 0, 0)) for j, (w, y, z) in enumerate(((.195, SIDE+.5782, -.126), (.040, SIDE+.5794, -.270)))]
    # the room behind: a wall end, two doorways, a white door
    parts += [K.box('white_door', (1.20, y1-.030, FLOOR+.0004), (1.85, y1-.0002, .95), paint, .003, 1),
              K.box('wall_end', (x0+.0002, 2.10, FLOOR+.0002), (-1.40, y1-.0002, HIGH-.0002), wall)]
    for i, (u, v) in enumerate(((-1.08, -.50), (-.36, .25))):
        parts += [K.box(f'doorway_{i}', (u, y1-.012, FLOOR+.0004), (v, y1-.0002, .86), dark), K.box(f'doorway_window_{i}',
                        (u+.13, y1-.016, .10), (v-.13, y1-.0122, .62),
                        K.material('locking_pot_k_dusk', (.16, .36, .85), .3, emit=1.1))]
        parts += [K.box(f'doorway_jamb_{i}{j}', (w, y1-.030, FLOOR+.0004), (w+.07, y1-.0002, .93), paint, .003, 1) for j, w in enumerate((u-.0702, v+.0002))]
    parts += [K.box(f'ceiling_lamp_{i}', (x-.16, y-.16, HIGH-.02), (x+.16, y+.16, HIGH-.0002),
                    K.material('locking_pot_k_lamp', (1., .97, .90), .5, emit=light), .008,
                    1) for i, (x, y) in enumerate(((-.75, -.55), (-.75, .75), (-.75, 2.3)))]
    # tap
    parts += [K.move(K.revolve('tap_foot', [(0, 0), (.028, 0), (.026, .012), (.021, .020), (.019, .150), (.014, .168), (0, .172)], steel, 32),
                     (.235, -.900, .0004)),
              K.sweep('tap_spout',
                      K.smooth([(.216, -.895, .110), (.160, -.880, .165), (.070, -.855, .175), (.010, -.838, .150), (-.005, -.834, .120)], 5),
                      K.circle(.0125, 14), steel, (0, 0, 1)),
              K.sweep('tap_lever', [(.235, -.900, .1730), (.205, -.850, .200), (.190, -.820, .205)], K.circle(.0060, 10), steel, (0, 0, 1))]
    return K.cut_up(parts, .5)


@K.model
def oven_things():
    """What stands still round the oven, in its frame: a bottle of dish soap, a sauce of green in a clear cup on the oven, two small packets, a tall pale cup beside it."""
    clear, green = K.material('locking_pot_k_cup', (.72, .75, .68), .2), K.material('locking_pot_k_green', (.15, .42, .22), .2)
    violet, foil = K.material('locking_pot_k_soap', (.095, .060, .13), .25), K.material('locking_pot_k_foil', (.70, .71, .70), .3, .4)
    red = K.material('locking_pot_k_red', (.62, .06, .05), .5)
    pale = K.material('locking_pot_k_pale', (.80, .81, .76), .3)
    t = TOP+.0003

    def cup(name, r0, r1, h, w, mat):
        return K.revolve(name, [(0, 0), (r0, 0), (r1, h), (r1-w, h), (r0-w, w), (0, w)], mat, 48)
    soap = K.loft('soap', [[(u, v, z) for u, v in K.oval(0, 0, a, d, d, 2., 28)] for z, a, d in ((0, .036, .020),
            (.010, .039, .023), (.070, .036, .021), (.105, .029, .018), (.140, .036, .021), (.165, .032, .019),
            (.180, .014, .013), (.200, .013, .012))], violet)
    parts = [K.move(soap, (.225, -.585, .0004), (0, 0, 90)),
             K.move(cup('green_cup', .030, .043, .105, .0018, clear), (.190, .020, t)),
             K.move(K.revolve('green_fill', [(.0303, .001), (.0308, .001), (.0342, .030), (.0337, .030)], green, 48), (.190, .020, t)),
             K.move(cup('tall_cup', .045, .058, .140, .0020, pale), (.045, -.155, .0004)),
             K.move(K.box('packet_a', (-.034, -.015, 0), (.034, .015, .006), foil, .0025, 2), (.065, .245, t), (0, 0, 62)),
             K.move(K.box('packet_a_end', (-.040, -.015, .0006), (-.0342, .015, .0036), red, .0008, 1), (.065, .245, t), (0, 0, 62)),
             K.move(K.box('packet_b', (-.018, -.016, 0), (.018, .016, .010), foil, .004, 2), (.110, .140, t), (0, 0, 40)),
             K.move(K.box('packet_b_end', (-.024, -.016, .0010), (-.0182, .016, .0050), red, .0008, 1), (.110, .140, t), (0, 0, 40))]
    return parts


@K.model
def rolling_pin():
    """Wooden rolling pin, 440 mm long and 60 mm thick, lying along y, its middle at the origin."""
    wood = K.material('locking_pot_pin_wood', rough=.5, image=T.wood(K.TEX/'wood.jpg'))
    pin = K.revolve('pin', [(0, -.130), (.0290, -.130), (.0300, -.127), (.0300, .127), (.0290, .130), (0, .130)], wood, 40)
    for s in (-1, 1):
        K.join(pin, K.move(K.revolve('handle',
                                     [(0, .125), (.0085, .125), (.0085, .140), (.0135, .152), (.0145, .180), (.0120, .212), (.0060, .220), (0, .220)],
                                     wood, 28), rot=(0, 0 if s > 0 else 180, 0)))
    return [K.box_uv(K.move(pin, rot=(-90, 0, 0)), .5)]


@K.model
def oven_stand(ground=-.8000):
    """What the arm stands on in the kitchen: a wooden top on dark legs, z = 0 under the arm's foot."""
    wood = K.material('locking_pot_stand_wood', rough=.45, image=T.wood(K.TEX/'wood.jpg'))
    dark, alu = K.material('stand_steel', (.05, .05, .055), .5), K.material('profile', (.70, .71, .72), .35, .7)
    parts = [K.box_uv(K.box('stand_top', (-.62, -.30, -.060), (.155, .75, -.0204), wood, .003, 2), .9),
             K.box('stand_plate', (-.1088, -.12, -.0202), (.0998, .12, -.0006), alu, .001, 1)]
    parts += [K.box(f'stand_leg_{i}', (x, y, ground+.0004), (x+.07, y+.07, -.0602), dark, .003,
                    1) for i, (x, y) in enumerate(((-.58, -.27), (.075, -.27), (-.58, .65), (.075, .65)))]
    return K.cut_up(parts, .5)
