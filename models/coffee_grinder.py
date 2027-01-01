"""Coffee grinder. Sizes and where they come from: in the sims that use them."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T
from models.lab_tableware import _oak_ply, _weave
from models.metric_thread import metric_stud

CAVE = (.099, .086, .103)                                 # the grinder's opening: width, depth, height
BIN = (.096, .068, .099, .016)                            # the coffee box: width, depth, height with its lid, how far its rear lip reaches


def _metro(path, across=6, up=5):
    """White metro tiles in running bond, grey joints. One image is `across` tiles wide."""
    w, h = 2048, 1024*up*2*1//(across)
    y, x = np.mgrid[0:h, 0:w]
    v = y/h*up
    u = x/w*across+.5*(np.floor(v) % 2)
    joint = (np.minimum(u % 1, 1-u % 1)*2 < .022) | (np.minimum(v % 1, 1-v % 1) < .022)
    rgb = np.where(joint[..., None], [.52, .50, .48], [.90, .87, .83])
    return T._save(path, rgb*(.98+.04*T._noise(h, w, (9, 9), 5))[..., None])


@K.model
def oak_kitchen_corner(back=.0, right=.0):
    """Oak worktop with its top at z = 0, tiled wall behind it (y = back) and on its right (x = right)."""
    oak = K.material('coffee_grinder_oak', (1, 1, 1), .45, image=_oak_ply(K.TEX/'coffee_grinder_oak.jpg'))
    tile = K.material('coffee_grinder_metro', (1, 1, 1), .22, image=_metro(K.TEX/'coffee_grinder_metro.jpg'))
    top = K.box_uv(K.box('worktop', (right-1.30, back-.62, -.040), (right+.02, back+.02, 0), oak), .6)
    a = K.box('wall_back', (right-1.30, back, .0005), (right+.02, back+.03, .62), tile)
    b = K.box('wall_right', (right, back-.62, .0005), (right+.03, back-.0005, .62), tile)
    K.fit_uv(a, (right-1.2, 0), (right, .5), (0, 2))
    K.fit_uv(b, (back-1.2, 0), (back, .5), (1, 2))
    white, floor = K.material('coffee_grinder_white', (.80, .80, .79), .7), K.material('coffee_grinder_floor', (.40, .33, .26), .6)
    blue, front = K.material('coffee_grinder_blue', (.36, .45, .53), .5), K.material('coffee_grinder_front', (.62, .68, .72), .5)
    lamp, strip = K.material('coffee_grinder_lamp', (1., .96, .90), .5, emit=16.), K.material('coffee_grinder_strip', (1., .80, .62), .5, emit=10.)
    low, high, x0, x1, y0, y1 = -.90, 1.50, right-2.6, right+.03, back-3.2, back+.03
    shell = [K.box('floor', (x0, y0, low-.05), (x1, y1, low), floor),
             K.box('ceiling', (x0, y0, high), (x1, y1, high+.05), white),
             K.box('wall_left', (x0-.05, y0, low), (x0, y1, high), white),
             K.box('wall_front', (x0, y0-.05, low), (x1, y0, high), white),
             K.box('wall_right_2', (x1+.0005, y0, low), (x1+.05, y1, high), white),
             K.box('wall_back_2', (x0, y1+.0005, low), (x1, y1+.05, high), white)]
    shell += [K.box('cupboard_low', (right-1.30, back-.58, low+.001), (right+.02, back+.0, -.0405), front),
              K.box('cupboard_high', (right-1.30, back-.33, .60), (right-.0005, back-.0005, 1.30), blue, .003),
              K.box('strip', (right-1.0, back-.10, .590), (right-.10, back-.06, .5995), strip)]
    shell += [K.box(f'lamp_{i}', (x-.45, y-.10, high-.03), (x+.45, y+.10, high-.001),
                    lamp) for i, (x, y) in enumerate(((right-.8, back-.9), (right-1.3, back-2.0)))]
    return K.cut_up([top, a, b], .15)+K.cut_up(shell, .4)


@K.model
def coffee_grinder(w=.130, d=.160, h=.195, hopper=.062):
    """De'Longhi KG79 burr grinder: 130 x 160 x 260 as its maker says; in its foot an opening for the box of ground coffee, open to the front and to the worktop. Origin: worktop, middle of its front. y goes to its back."""
    black, dark = K.material('coffee_grinder_black', (.045, .045, .05), .38), K.material('coffee_grinder_cave', (.10, .10, .11), .6)
    smoke = K.material('coffee_grinder_smoke', (.42, .40, .40), .15, clear=.94)
    chrome = K.material('coffee_grinder_badge', (.72, .73, .75), .25, .8)
    cw, cd, ch = CAVE
    body = K.box('body', (-w/2, 0, .0015), (w/2, d, h), black, .004)
    K.cut(body, K.box('cave', (-cw/2, -.01, -.01), (cw/2, cd, ch), dark))
    parts = [body]
    for i, (x, y) in enumerate(((-w/2+.009, .012), (w/2-.009, .012), (-w/2+.014, d-.014), (w/2-.014, d-.014))):
        parts.append(K.move(K.revolve(f'foot_{i}', [(0, 0), (.0055, 0), (.0055, .0025), (0, .0025)], dark, 16), (x, y, 0)))
    bean = K.box('hopper', (-.046, .020, h-.001), (.046, d-.006, h+hopper), smoke, .003)
    K.cut(bean, K.box('in', (-.0435, .0225, h+.002), (.0435, d-.0085, h+hopper-.0025), smoke))
    badge = K.box('badge', (-.021, -.0012, h-.034), (.021, .002, h-.024), chrome, .0008)
    dial = K.move(K.revolve('dial', [(0, 0), (.011, 0), (.010, .005), (0, .005)], dark, 32), (0, .001, h-.058), (90, 0, 0))
    label = K.box('label', (-.014, .003, h-.0008), (.014, .018, h+.0006), K.material('coffee_grinder_label', (.85, .84, .80), .5))
    return [*parts, bean, badge, dial, label]


@K.model
def coffee_box(wall=.0022, fill=.022):
    """The box for ground coffee: smoky brown clear plastic, flat lid, at its back a lip under the lid's height. Origin: worktop, middle of its front face; y goes to its back."""
    smoke = K.material('coffee_grinder_bin', (.42, .29, .25), .16, clear=.90)
    lid_ = K.material('coffee_grinder_bin_lid', (.40, .28, .24), .3, clear=.84)
    coffee = K.material('coffee_grinder_ground', (.17, .09, .05), .95)
    w, d, h, lip = BIN
    b = K.box('bin', (-w/2, 0, 0), (w/2, d, h-.004), smoke, .0025, 2)
    K.cut(b, K.box('in', (-w/2+wall, wall, wall), (w/2-wall, d-wall, h), smoke))
    K.join(b, K.box('lip', (-w/2, d-.0005, h-.0075), (w/2, d+lip, h-.004), smoke))
    lid = K.box('lid', (-w/2+.0004, .0002, h-.0040), (w/2-.0004, d+.001, h), lid_, .0008, 1)
    g = K.box('coffee', (-w/2+wall, wall, wall), (w/2-wall, d-wall, wall+fill), coffee)
    return [K.join(b, lid), g]


def _basket(name, a, b, h, mat, wall=.006, taper=.004):
    """An open box basket with rounded corners, a wide and b deep at its rim."""
    out = K.loft(name, [[(x, y, z) for x, y in K.rounded_rect((-a/2+t, -b/2+t), (a/2-t, b/2-t), .018, 5)] for z, t in ((0, taper), (h, 0))], mat)
    inn = K.loft('in', [[(x, y, z) for x, y in K.rounded_rect((-a/2+t+wall, -b/2+t+wall), (a/2-t-wall, b/2-t-wall), .013, 5)] for z, t in ((wall, taper),
            (h+.01, -.0003))], mat)
    return K.cut(out, inn)


@K.model
def bag_basket(a=.105, b=.105, h=.105):
    """Woven basket with bags of coffee standing in it."""
    straw = K.material('coffee_grinder_straw', (1, 1, 1), .8, image=_weave(K.TEX/'coffee_grinder_straw.jpg', [.74, .62, .43], [.45, .34, .20]))
    out = [K.box_uv(_basket('basket', a, b, h, straw), .12)]
    for i, (y, t, rgb, hi, tilt) in enumerate(((-.030, .020, (.74, .55, .33), .200, 0),
            (.000, .012, (.42, .28, .16), .190, 0), (.026, .010, (.86, .84, .80), .235, 0))):
        out.append(K.box(f'bag_{i}', (-a/2+.012, y-t/2, .0065), (a/2-.012, y+t/2, hi), K.material(f'coffee_grinder_bag_{i}', rgb, .7), .003))
    return out


@K.model
def pod_basket(a=.115, b=.200, h=.110):
    """Woven basket full of dark things."""
    straw = K.material('coffee_grinder_straw', (1, 1, 1), .8, image=_weave(K.TEX/'coffee_grinder_straw.jpg', [.74, .62, .43], [.45, .34, .20]))
    dark = K.material('coffee_grinder_dark', (.05, .055, .06), .5)
    out = [K.box_uv(_basket('basket', a, b, h, straw), .12)]
    out.append(K.box('things', (-a/2+.012, -b/2+.012, .0065), (a/2-.012, b/2-.012, h-.030), dark, .006))
    for i, (x, y) in enumerate(((-.020, -.045), (.018, .005), (-.016, .050))):
        out.append(K.move(K.revolve(f'pod_{i}', [(0, 0), (.022, 0), (.026, .012), (.018, .020), (0, .020)], dark, 28), (x, y, h-.0298)))
    return out


@K.model
def espresso(w=.149, d=.330, h=.303):
    """De'Longhi Dedica espresso machine, 149 x 330 x 303 as its maker says, with the steam pipe on its right. Origin: worktop, middle of its front (the drip tray's edge); y goes to its back."""
    steel = K.material('coffee_grinder_steel', (.70, .68, .66), .32, .75)
    black = K.material('coffee_grinder_machine_black', (.05, .05, .055), .4)
    tray, glow = K.material('coffee_grinder_tray', (.45, .46, .47), .35, .7), K.material('coffee_grinder_rack', (.85, .83, .82), .3, .6)
    foot = K.extrude('foot', K.rounded_rect((-w/2, 0), (w/2, d), .045, 8), 0, .035, black)
    grid = K.extrude('tray', K.rounded_rect((-w/2+.012, .012), (w/2-.012, .150), .038, 8), .034, .042, tray)
    back = K.box('column', (-w/2+.004, .170, .034), (w/2-.004, d-.004, .215), steel, .01)
    head = K.extrude('head', K.rounded_rect((-w/2, .045), (w/2, d), .055, 10), .175, h-.004, steel, .006)
    rack = K.extrude('rack', K.rounded_rect((-w/2+.016, .075), (w/2-.016, d-.05), .035, 8), h-.0045, h, glow)
    spout = K.move(K.revolve('spout', [(0, 0), (.026, 0), (.031, .040), (0, .040)], black, 36), (0, .095, .136))
    dots = [K.move(K.revolve(f'button_{k}', [(0, 0), (.0085, 0), (.0085, .004), (0, .004)], black, 24),
                   (.032*k, .0465, h-.030), (90, 0, 0)) for k in (-1, 0, 1)]
    badge = K.box('sign', (-.024, .0432, .205), (.024, .047, .216), black, .001)
    lever = K.box('lever', (w/2-.004, .085, .245), (w/2+.022, .112, .262), glow, .004)
    pipe = K.sweep('pipe',
                   K.smooth([(w/2-.002, .100, .215), (w/2+.014, .098, .213), (w/2+.020, .092, .190), (w/2+.022, .080, .075)], 6),
                   K.circle(.0045, 12), glow, up=(0, 1, 0))
    grip = K.sweep('pipe_grip', [(w/2+.0205, .0905, .175), (w/2+.0212, .0860, .130)], K.circle(.009, 16), black, up=(0, 1, 0))
    return [foot, grid, back, head, rack, spout, *dots, badge, lever, pipe, grip]


HOLES = [(-.1145+.075*i-(.003 if i == 3 else 0), s*.0280) for s in (1, -1) for i in range(4)]


# ---- IKEA MARIUS stool upside down, M6 nut in the middle of its cross, ring spanner (HoloAssist z100-july-13-22, CDLA-Permissive-2.0). Scale: the seat is 320 mm wide.
PLATE, SHANK = .042, .039                                 # top of the washer over the desk; where the bolt's shank begins, 3 mm under it


def _hexagon(flats, turn=0.):
    return [(flats/3**.5*cos(turn+i*pi/3), flats/3**.5*sin(turn+i*pi/3)) for i in range(6)]


@K.model
def upturned_stool():
    """White steel stool on its seat, 320 mm wide, legs of 19 mm crossing under it, flattened where they cross. In the cross a washer and the M6 bolt, one piece with the stool: head and tube hold each other.
    Origin: desk, middle."""
    white, steel = K.material('upturned_stool', (.86, .85, .80), .35), K.material('coffee_grinder_zinc', (.62, .63, .64), .32, .8)
    ink = K.material('coffee_grinder_ink', (.10, .10, .11), .6)
    seat = K.revolve('seat', [(0, .010), (.148, .010), (.152, .0085), (.155, .0002), (.1575, 0), (.160, .0015),
                              (.1595, .009), (.156, .0135), (.150, .015), (0, .015)], white, 96)
    for k in range(8):
        a = pi/8+k*pi/4
        at = (.098*cos(a), .098*sin(a), 0)
        K.join(seat, K.move(K.revolve('lip', [(0, .012), (.0195, .012), (.0195, .0172), (.0175, .0185), (0, .0185)], white, 36), at))
        K.cut(seat, K.move(K.revolve('hole', [(0, -.01), (.0155, -.01), (.0155, .03), (0, .03)], white, 36), at))
    parts = [seat]
    for name, turn, z, dz in (('low', 0, .0245, 0), ('up', 90, .0335, 0)):
        for s in (0, 180):
            flat = [(.0, 0, z), (.020, 0, z), (.036, 0, z), (.060, 0, z), (.090, 0, z), (.118, 0, z), (.138, 0, z+.002),
                    (.152, 0, z+.012), (.158, 0, z+.030), (.162, 0, z+.070), (.170, 0, .180), (.180, 0, .310),
                    (.1905, 0, .447)]
            wide = [(.0125, .0045), (.0125, .0045), (.0105, .0085), (.0095, .0095)]+[(.0095, .0095)]*9
            loops = []
            for i, p in enumerate(flat):
                q0, q1 = flat[max(i-1, 0)], flat[min(i+1, len(flat)-1)]
                t = np.array(q1, float)-q0
                t /= np.linalg.norm(t)
                up = np.array([-t[2], 0, t[0]])
                a, b = wide[i]
                zc = 0. if i > 1 else 0.
                loops.append([tuple(np.array(p)+[0, a*cos(u), 0]+up*(b*sin(u)+zc)) for u in np.arange(20)*2*pi/20])
            leg = K.loft(f'leg_{name}_{s}', loops, white)
            if name == 'low':
                parts.append(K.move(leg, rot=(0, 0, turn+s)))
            else:
                parts.append(K.move(leg, rot=(0, 0, turn+s)))
    block = K.revolve('washer', [(0, .0300), (.0095, .0300), (.0095, PLATE-.0004), (.0091, PLATE), (0, PLATE)], steel, 48)
    for ob in parts[1:]:                                  # room for the bolt
        K.cut(ob, K.revolve('room', [(0, .0290), (.0094, .0290), (.0094, .06), (0, .06)], white, 40))
    parts += [block, *[K.move(x, (0, 0, SHANK)) for x in metric_stud(length=.010)]]
    for k in range(4):                                    # the four screws that hold the legs, and caps on the feet
        a = k*pi/2
        z = .0340 if k % 2 == 0 else .0430
        parts.append(K.move(K.revolve(f'screw_{k}',
                                      [(0, z-.002), (.0055, z-.002), (.0055, z+.0008), (.0042, z+.0022), (.0022, z+.0022), (.0022, z+.0006), (0, z+.0006)],
                                      steel, 28), (.104*cos(a), .104*sin(a), 0)))
        parts.append(K.move(K.revolve(f'cap_{k}',
                                      [(0, .4465), (.0105, .4465), (.0112, .449), (.0112, .458), (.0095, .461), (0, .461)],
                                      K.material('coffee_grinder_cap', (.80, .79, .75), .6), 28), (.1905*cos(a),
                                      .1905*sin(a), 0)))
    parts += [K.move(K.box(f'mark_{i}', (x-.006, y-.005, .0148), (x+.006, y+.005, .0153), ink, .0002, 1),
                     rot=(0, 0, 0)) for i, (x, y) in enumerate(((-.112, .068), (-.100, .080)))]
    return parts


@K.model
def flat_spanner(flats=.01025, thick=.0030, ring=.0078, wide=.0075, reach=.080):
    """Flat ring spanner for 10 mm, stamped, 88 mm long, 3 mm thick; the six edges of its hole broken by .4 mm at 45 degrees. Origin: middle of the hole, lower face; handle along +x."""
    m = K.material('coffee_grinder_tool', (.68, .67, .62), .35, .8)
    a0 = np.arcsin(wide/2/ring)*1.35
    arc = [(ring*cos(a), ring*sin(a)) for a in np.linspace(a0, 2*pi-a0, 40)]
    n = 15
    xs = np.linspace(ring*cos(a0)+.0035, reach-.0015, n)
    low = [(x, -wide/2) for x in xs]
    top = [(x, wide/2) for x in xs[::-1]]
    ob = K.extrude('spanner', arc+low+[(reach, -wide/2+.0015), (reach, wide/2-.0015)]+top, 0, thick, m)
    cut = K.loft('hex', [[(x*s, y*s, z) for x, y in _hexagon(flats, pi/6)] for s, z in ((1.16, -.0004), (1.08, 0),
            (1., .0004), (1., thick-.0004), (1.08, thick), (1.16, thick+.0004))], m)
    K.cut(ob, cut)
    return [ob]


@K.model
def stool_desk():
    """Pale grey desk with the dark feet of two monitors behind, in a plain white room."""
    grey, dark = K.material('stool_desk', (.66, .66, .63), .5), K.material('coffee_grinder_foot', (.24, .24, .25), .45)
    foot = K.material('coffee_grinder_screen', (.05, .05, .055), .3)
    top = K.box('desk', (-.70, -.28, -.028), (.70, .45, 0), grey)
    white, floor = K.material('coffee_grinder_white', (.80, .80, .79), .7), K.material('coffee_grinder_floor', (.40, .33, .26), .6)
    lamp = K.material('coffee_grinder_lamp', (1., .96, .90), .5, emit=16.)
    low, high = -.73, 1.75
    back = [K.box(f'foot_{i}', (x-.11, .285, .0005), (x+.11, .435, .012), dark, .004) for i, x in enumerate((-.16, .36))]
    back += [K.box(f'neck_{i}', (x-.03, .395, .0121), (x+.03, .415, .22), dark, .003) for i, x in enumerate((-.16, .36))]
    back += [K.box(f'monitor_{i}', (x-.25, .365, .165), (x+.25, .3945, .47), foot, .004) for i, x in enumerate((-.16, .36))]
    legs = [K.box(f'leg_{i}', (x-.025, y-.025, low+.0005), (x+.025, y+.025, -.0285),
                  dark) for i, (x, y) in enumerate(((-.65, -.24), (.65, -.24), (-.65, .40), (.65, .40)))]
    shell = [K.box('floor', (-2, -2.2, low-.05), (2, 1.4, low), floor),
             K.box('ceiling', (-2, -2.2, high), (2, 1.4, high+.05), white),
             K.box('wall_0', (-2.05, -2.2, low), (-2, 1.4, high), white),
             K.box('wall_1', (2, -2.2, low), (2.05, 1.4, high), white),
             K.box('wall_2', (-2, -2.25, low), (2, -2.2, high), white),
             K.box('wall_3', (-2, 1.4, low), (2, 1.45, high), white),
             *[K.box(f'lamp_{i}', (x-.5, y-.12, high-.03), (x+.5, y+.12, high-.001), lamp) for i, (x, y) in enumerate(((-.2, .3), (.3, -1.0)))]]
    return K.cut_up([top], .15)+back+legs+K.cut_up(shell, .4)


# ---- pneumatic cylinder of 32 mm bore on its assembly block (Fraunhofer Italia, fhi/piston-assembly-recordings 0018, MIT). Scale: covers of 45 x 45 mm with holes 32.5 mm apart (ISO 15552, bore 32).
AIR = dict(side=.045, apart=.0325, block=.020, pocket=.011, nut=.022, sleeve=.0086, cover=.020, spigot=.003, tube=.070, bore=.032, room=.0112, stick=.0095)
CORNERS = [(x*AIR['apart']/2, y*AIR['apart']/2) for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
