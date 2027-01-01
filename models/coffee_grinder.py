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


# ---- power strip, cover, screws, screwdriver (HomER id 745, CC BY 4.0). Scale of the film from the plug (BS 1363: 22.2 mm from the earth pin to the two others, earth pin 8 mm wide): 3.1 pixels a mm at the table.
STRIP = (.245, .068, .029, .0025)                         # length, width, height of the lower shell, wall
HOLES = [(-.1145+.075*i-(.003 if i == 3 else 0), s*.0280) for s in (1, -1) for i in range(4)]
LID, SINK, FLOOR_, THREAD = .010, .0036, .0025, (.00145, .00108, .0011)       # height of the cover; radius of the hole for the head; what is under the head; screw ST 2.9: outer and core radius, pitch
SINKS = [(-.1055, -.0165)]                                # a ninth hole near the cord, without a screw in the film


def _drill(ob, places, r, z0, z1, mat, n=28):
    for i, (x, y) in enumerate(places):
        K.cut(ob, K.move(K.revolve(f'drill_{i}', [(0, z0), (r, z0), (r, z1), (0, z1)], mat, n), (x, y, 0)))
    return ob


@K.model
def strip_shell(turns=5.5):
    """The power strip upside down and open: its sockets look down onto the table. In eight posts are threads for ST 2.9 screws, .1 mm of play all round. Origin: table, middle; the cord leaves at -x. Contents: strips of metal, wires and the green board, as much as is seen."""
    from models.threads import ridge
    w, d, h, t = STRIP
    white, brass, green, red, grey = K.material('coffee_grinder_plastic', (.86, .87, .88), .4), K.material('coffee_grinder_brass', (.62, .60, .52), .35, .8), K.material('coffee_grinder_board', (.10, .33, .20), .5), K.material('coffee_grinder_wire', (.70, .12, .08), .5), K.material('coffee_grinder_grey', (.55, .55, .56), .5)
    out = K.extrude('shell', K.rounded_rect((-w/2, -d/2), (w/2, d/2), .004, 4), 0, h, white)
    K.cut(out, K.box('in', (-w/2+t, -d/2+t, .0025), (w/2-t, d/2-t, h+.01), white))
    r, _, pitch = THREAD
    posts, ridges = [], []
    for i, (x, y) in enumerate(HOLES):
        p = K.revolve('post', [(0, .002), (.0036, .002), (.0036, h), (0, h)], white, 28)
        K.cut(p, K.revolve('bore', [(0, h-.012), (r+.0001, h-.012), (r+.0001, h+.001), (0, h+.001)], white, 24))
        posts.append(K.move(p, (x, y, 0)))
        ridges.append(K.move(ridge('thread', r+.0001, -(.00037-.0001), .00042, pitch, turns, 0., h-.0006-pitch*turns-.0006, white, per_turn=24, foot=.0003), (x, y, 0)))
    for p in posts:
        K.join(out, p)
    parts = [out, K.group('threads', ridges)]
    for k in range(4):
        x = -.066+.040*k
        parts += [K.box(f'socket_{k}', (x-.017, -.0185, .0026), (x+.017, .0185, .0140), white, .001), *[K.box(f'spring_{k}_{j}', (x+u-.0045, v-.003, .0141), (x+u+.0045, v+.003, .0205), brass, .0004, 1) for j, (u, v) in enumerate(((-.009, .010), (.009, .010), (0, -.010)))]]
    parts += [K.box(f'rail_{j}', (-.090, y-.0014, .0206), (.066, y+.0014, .0220), red if j else grey) for j, y in enumerate((-.010, .010))]
    parts += [K.box('board', (.077, -.0215, .0026), (.106, .0215, .0120), green), K.box('chip', (.084, -.008, .0121), (.099, .006, .0170), K.material('coffee_grinder_dark', (.05, .055, .06), .5))]
    return parts


@K.model
def strip_cover():
    """Its cover, outside up: nine deep holes of 7.2 mm for the screw heads, floor 2.5 mm with a hole of 3.3. Origin: its lower edge, middle. Fits over the posts; a rim of 1.5 mm reaches into the shell."""
    w, d, h, t = STRIP
    white, print_ = K.material('coffee_grinder_plastic', (.86, .87, .88), .4), K.material('coffee_grinder_print', (.70, .71, .72), .5)
    ob = K.extrude('cover', K.rounded_rect((-w/2, -d/2), (w/2, d/2), .004, 4), 0, LID, white, .0008, 2)
    K.cut(ob, K.box('in', (-w/2+t, -d/2+t, -.01), (w/2-t, d/2-t, LID-t), white))
    for x, y in HOLES+SINKS:
        K.join(ob, K.move(K.revolve('tube', [(0, 0), (.0051, 0), (.0051, LID-.001), (0, LID-.001)], white, 28), (x, y, 0)))
    _drill(ob, HOLES+SINKS, SINK, FLOOR_, LID+.01, white)
    _drill(ob, HOLES+SINKS, .00165, -.01, FLOOR_+.001, white, 24)
    lugs = [(-w/2-.0105, .0, .0), (w/2+.0105, 0, 0)]
    for s, (x, y, _) in zip((-1, 1), lugs):              # the two eyes to hang it by
        eye = K.extrude('eye', K.rounded_rect((-.0125, -.009), (.0125, .009), .004, 4), .0005, .003, white)
        K.cut(eye, K.extrude('slot', K.rounded_rect((-.0065, -.0045), (.0065, .0045), .002, 4), -.01, .02, white))
        K.join(ob, K.move(eye, (x-s*.0045, y, 0)))
    plate = K.box('sign', (-.026, -.011, LID-.0005), (.026, .011, LID+.0003), print_, .0002, 1)
    return [K.join(ob, plate)]


def _cross(name, r0, r1, thick, z0, z1, mat):
    """Two crossed wings that narrow from r1 at z1 to r0 at z0."""
    a = K.loft(name, [[(-r, -thick/2, z), (r, -thick/2, z), (r, thick/2, z), (-r, thick/2, z)] for r, z in ((r0, z0), (r1, z1))], mat)
    b = K.loft('b', [[(thick/2, -r, z), (thick/2, r, z), (-thick/2, r, z), (-thick/2, -r, z)] for r, z in ((r0*1.001, z0), (r1*1.001, z1))], mat)
    return K.join(a, b)


@K.model
def strip_screw(length=.0095):
    """Self-tapping screw ST 2.9 x 9.5, pan head 5.6 x 2.2 with a cross of size 1 (DIN 7981 C). Origin: under the head, z up; the shaft hangs down."""
    from models.threads import ridge
    steel = K.material('strip_screw', (.52, .50, .44), .35, .85)
    r, core, pitch = THREAD
    head = K.revolve('screw', [(0, 0), (.0026, 0), (.0028, .0004), (.0027, .0011), (.0021, .0018), (.0012, .0022), (0, .0022)], steel, 28)
    K.cut(head, _cross('slot', .0007, .0016, .00098, .0004, .0024, steel))
    K.join(head, K.revolve('shaft', [(0, -length), (.0006, -length), (core, -length+.0018), (core, .0002), (0, .0002)], steel, 24))
    turns = 6.
    return [head, ridge('thread', core, r-core, .00042, pitch, turns, 0., -length+.0013, steel, per_turn=24, foot=.0003)]


@K.model
def strip_driver(red=(.45, .06, .05)):
    """Cross screwdriver of size 1: blade 5 mm thick and 78 long, collar, handle 24 mm thick and 88 long. Origin: tip, z towards the handle."""
    steel, black, grip = K.material('coffee_grinder_blade', (.12, .12, .125), .35, .6), K.material('coffee_grinder_dark', (.05, .055, .06), .5), K.material(f'coffee_grinder_grip_{red[0]}', red, .4)
    tip = _cross('tip', .00055, .0015, .00080, 0, .0021, steel)
    K.join(tip, K.revolve('blade', [(0, .0018), (.0009, .0018), (.0025, .0060), *[(.0025, .006+.012*k) for k in range(1, 6)], (.0025, .078), (0, .078)], steel, 24))
    collar = K.revolve('collar', [(0, .0779), (.0050, .0779), (.0062, .082), (.0062, .096), (.0085, .100), (0, .100)], black, 28)
    ring = [(.0120-.0012*(k % 2)) for k in range(24)]
    body = K.loft('handle', [[(q*s*cos(2*pi*k/24), q*s*sin(2*pi*k/24), z) for k, q in enumerate(ring)] for z, s in ((.0999, .75), (.106, .98), (.114, 1.), (.124, 1.), (.134, .97), (.144, .97), (.154, 1.), (.164, 1.), (.174, .98), (.183, .85), (.188, .55))], grip)
    return [tip, collar, body]


@K.model
def black_cord():
    """The strip's black cord of 6.5 mm in its loop as it lies on the table, with its British plug; it ends where the strip begins (-.1255, .012)."""
    black, brass = K.material('black_cord', (.03, .03, .032), .45), K.material('coffee_grinder_pin', (.62, .60, .55), .3, .85)
    r = .00325
    pts = [(-.128, .012, .0175), (-.150, .018, .008), (-.185, .045, .0036), (-.215, .090, .0036), (-.200, .150, .0036), (-.150, .172, .0036), (-.112, .135, .0036), (-.125, .065, .0036), (-.170, .000, .0036), (-.230, -.060, .0036), (-.300, -.085, .0036), (-.380, -.060, .0036)]
    cord = K.sweep('cord', K.smooth(pts, 7), K.circle(r, 12), black, up=(0, 0, 1))
    plug = K.box('plug', (-.026, -.022, .0005), (.026, .022, .0185), black, .005)
    pins = [K.box(f'pin_{i}', a, b, brass, .0005, 1) for i, (a, b) in enumerate((((-.018, .0221, .006), (-.0117, .040, .010)), ((.0117, .0221, .006), (.018, .040, .010)), ((-.004, .0221, .0125), (.004, .045, .0165))))]
    return [cord, *[K.move(x, (-.255, .120, 0), (0, 0, -20)) for x in (plug, *pins)]]


@K.model
def fastener_bench(room=True):
    """White painted work table, scratched and stained, in a plain room."""
    y, x = np.mgrid[0:1024, 0:1536]
    c = .5*T._noise(1024, 1536, (5, 7), 11)+.5*T._noise(1024, 1536, (60, 90), 12)
    T._save(K.TEX/'fastener_bench.jpg', T._mix([.70, .69, .66], [.80, .80, .77], np.clip(c, 0, 1))*(1-.35*np.clip(T._noise(1024, 1536, (200, 300), 13)*6-4.6, 0, 1))[..., None])
    top = K.box_uv(K.box('bench', (-.65, -.40, -.035), (.65, .50, 0), K.material('fastener_bench', (1, 1, 1), .3, image=K.TEX/'fastener_bench.jpg')), 1.3)
    white, floor, lamp, leg = K.material('coffee_grinder_white', (.80, .80, .79), .7), K.material('coffee_grinder_floor', (.40, .33, .26), .6), K.material('coffee_grinder_lamp', (1., .96, .90), .5, emit=16.), K.material('coffee_grinder_leg', (.2, .2, .22), .5)
    low, high = -.75, 1.6
    out = [top, *[K.box(f'leg_{i}', (x-.025, y-.025, low+.0005), (x+.025, y+.025, -.0355), leg) for i, (x, y) in enumerate(((-.6, -.35), (.6, -.35), (-.6, .45), (.6, .45)))]]
    shell = [K.box('floor', (-2, -2.2, low-.05), (2, 1.8, low), floor), K.box('ceiling', (-2, -2.2, high), (2, 1.8, high+.05), white), K.box('wall_0', (-2.05, -2.2, low), (-2, 1.8, high), white), K.box('wall_1', (2, -2.2, low), (2.05, 1.8, high), white),
             K.box('wall_2', (-2, -2.25, low), (2, -2.2, high), white), K.box('wall_3', (-2, 1.8, low), (2, 1.85, high), white), *[K.box(f'lamp_{i}', (x-.5, y-.12, high-.03), (x+.5, y+.12, high-.001), lamp) for i, (x, y) in enumerate(((-.3, .5), (.3, -1.0)))]]
    return K.cut_up([top], .15)+out[1:]+K.cut_up(shell, .4)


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


# ---- ATO blade fuse and an open 6-way fuse block (lerobot/abc_130k_v3_train 97077, Apache-2.0)
FUSE = .0191, .0051, .0123                                # case: length, thickness, height
BLADE, APART, REACH = .0052, .0093, .0067                 # blade's width, middle to middle, length under the case
DECK = .016                                               # the block's floor on which a fuse sits
PLACE = .0037, -.0155                                     # middle of the free place on the block
OTHERS = [(-.0175, .0124, 'tan'), (-.0070, .0124, 'blue'), (.0037, .0124, 'tan'), (-.0175, -.0155, 'orange'), (-.0070, -.0155, 'yellow')]


def _fine(ob, lo, hi, step):
    K.bisect(ob, np.array(lo), np.array(hi), step)


def _fuse(colour, blades=True, tag=''):
    """Origin: middle of the case's foot, length along y, blades down."""
    rgb = dict(red=(.72, .012, .02), tan=(.45, .20, .035), blue=(.015, .20, .62), orange=(.62, .16, .015), yellow=(.80, .68, .02))[colour]
    m, tin = K.material(f'coffee_grinder_fuse_{colour}', rgb, .22), K.material('coffee_grinder_tin', (.62, .62, .60), .28, .85)
    (w, t, h), out = FUSE, []
    case = K.box('case'+tag, (-t/2, -w/2, 0), (t/2, w/2, h), m, .0004, 2)
    _fine(case, (-t/2, -w/2, 0), (t/2, w/2, h), (.0025, .0065, .0022))
    for s in (-1, 1):                                     # the two windows for a test probe, in its top
        K.cut(case, K.box('window', (-.0011, s*.0058-.0014, h-.0012), (.0011, s*.0058+.0014, h+.001), m))
    out.append(case)
    if blades:
        e = .000325
        for i, s in enumerate((-1, 1)):
            b = K.extrude(f'blade_{i}'+tag,
                          [(-e, .0004), (e, .0004), (e, -REACH+.001), (.00006, -REACH), (-.00006, -REACH), (-e, -REACH+.001)],
                          -BLADE/2, BLADE/2, tin, axes='xzy')
            out.append(K.move(b, (0, s*APART/2, 0)))
    return out


@K.model
def red_fuse():
    return _fuse('red')


@K.model
def black_fuse_block():
    """Black block, 86 x 80 mm, its cover off; five fuses in it are one piece with it. Two slots of 5.8 x 1.4 mm in its free place, a chamber for the spring contacts under each. Origin: table, middle; x to the bus bars' side."""
    black, tin, steel, led = K.material('coffee_grinder_block', (.022, .025, .025), .42), K.material('coffee_grinder_tin', (.62, .62, .60), .28, .85), K.material('coffee_grinder_dome', (.70, .70, .70), .16, .95), K.material('coffee_grinder_led', (.35, .02, .02), .3)
    x, y = .043, .040
    edge = [(-x, -y), (x, -y), (x, -y+.017), (x-.0045, -y+.022), (x-.0045, y-.020), (x, y-.018), (x, y), (-x, y), (-x, y-.018), (-x+.008, y-.018), (-x+.008, -y+.022), (-x, -y+.017)]
    base = K.extrude('base', K.subdivide(edge, .006), 0, .0105, black, .001, 2)
    deck = K.box('deck', (-.0335, -.0370, .0100), (.0365, .0370, DECK), black, .0008, 2)
    px, py = PLACE
    for s in (-1, 1):
        cy = py+s*APART/2
        K.cut(deck, K.box('chamber', (px-.0023, cy-.0029, .0050), (px+.0023, cy+.0029, DECK-.0012), black)); K.cut(base, K.box('chamber', (px-.0023, cy-.0029, .0050), (px+.0023, cy+.0029, .012), black))
        lead = K.loft('slot', [[(px-a, cy-b, z), (px+a, cy-b, z), (px+a, cy+b, z), (px-a, cy+b, z)] for a, b, z in ((.0007, .0029, DECK-.002), (.0007, .0029, DECK-.0004), (.0011, .0033, DECK), (.0012, .0034, DECK+.0001))], black)
        K.cut(deck, lead)
    parts = [base, deck]
    for i, (fx, fy, c) in enumerate(OTHERS):
        parts += [K.move(p, (fx, fy, DECK-.0001)) for p in _fuse(c, False, f'_{i}')]
    for i, fx in enumerate((-.0175, -.0070, .0037)):      # a screw for each way, at the outer end of its fuse
        for s, fy in ((1, .0290), (-1, -.0318)):
            parts += [K.box(f'tab_{i}_{s}', (fx-.0036, fy-.0036, DECK-.0002), (fx+.0036, fy+.0036, DECK+.0010), tin), K.move(K.revolve(f'way_{i}_{s}', [(0, 0), (.0029, 0), (.0029, .0014), (.0020, .0024), (0, .0026)], steel, 24), (fx, fy, DECK+.0009))]
        parts += [K.box(f'led_{i}', (fx-.0010, -.0036, DECK-.0002), (fx+.0010, -.0012, DECK+.0012), led, .0002)]
    for i, (a, b) in enumerate(((-.0265, -.0060), (.0030, .0270))):          # the two bus bars with three screws each
        parts.append(K.box(f'bar_{i}', (.0140, a, DECK-.0002), (.0212, b, DECK+.0010), tin))
        for j in range(3):
            parts.append(K.move(K.revolve(f'bus_{i}_{j}', [(0, 0), (.0029, 0), (.0029, .0014), (.0020, .0024), (0, .0026)], steel, 24), (.0174, a+(b-a)*(j+.5)/3, DECK+.0009)))
    for i, sx in enumerate((-.0255, .0285)):
        parts.append(K.move(K.revolve(f'stud_{i}', [(0, 0), (.0040, 0), (.0040, .0030), (.0034, .0050), (.0018, .0064), (0, .0067)], steel, 32), (sx, 0, DECK-.0001)))
    return parts


@K.model
def white_flower_table():
    """Table with a white cloth of grey drawn flowers, white walls round it with aluminium corners."""
    from PIL import Image, ImageDraw
    r, im = np.random.default_rng(5), Image.new('RGB', (2048, 1536), (226, 226, 225)); d = ImageDraw.Draw(im)
    for _ in range(150):                                  # a stalk with leaves
        p, a = r.uniform(0, 1, 2)*(2048, 1536), r.uniform(0, 6.28); g = int(r.integers(120, 175)); q = [p]
        for _ in range(int(r.integers(6, 14))):
            a += r.normal(0, .25); q.append(q[-1]+22*np.array([cos(a), sin(a)]))
        d.line([tuple(v) for v in q], fill=(g, g, g), width=2)
        for k in range(1, len(q)):
            for s in (-1, 1):
                b, n = a+s*r.uniform(.6, 1.2), r.uniform(18, 46); e = q[k]+n*np.array([cos(b), sin(b)]); m = (q[k]+e)/2; o = .22*n*np.array([-sin(b), cos(b)])
                d.line([tuple(q[k]), tuple(m+o), tuple(e), tuple(m-o), tuple(q[k])], fill=(g, g, g), width=2)
    for _ in range(26):                                   # round flowers
        p, n = r.uniform(0, 1, 2)*(2048, 1536), r.uniform(30, 60)
        for k in range(9):
            c = p+.55*n*np.array([cos(k*.698), sin(k*.698)]); d.ellipse([c[0]-.36*n, c[1]-.36*n, c[0]+.36*n, c[1]+.36*n], outline=(150, 150, 150), width=2)
    im.save(K.TEX/'coffee_grinder_flowers.jpg', quality=88)
    top = K.box_uv(K.box('table', (-.60, -.38, -.030), (.60, .42, 0), K.material('coffee_grinder_flowers', (1, 1, 1), .6, image=K.TEX/'coffee_grinder_flowers.jpg')), .9)
    white, alu, floor, lamp = K.material('coffee_grinder_wall', (.74, .73, .76), .7), K.material('coffee_grinder_alu', (.62, .63, .65), .35, .8), K.material('coffee_grinder_floor', (.40, .33, .26), .6), K.material('coffee_grinder_lamp', (1., .96, .90), .5, emit=16.)
    low, high = -.74, 1.5
    legs = [K.box(f'post_{i}', (x-.02, y-.02, low+.0005), (x+.02, y+.02, z), alu) for i, (x, y, z) in enumerate(((-.62, .44, 1.0), (.62, .44, 1.0), (-.55, -.33, -.0305), (.55, -.33, -.0305)))]
    legs += [K.box('panel', (-.5995, .4405, .0005), (.5995, .4495, .80), white)]
    shell = [K.box('floor', (-2, -2.2, low-.05), (2, 1.4, low), floor), K.box('ceiling', (-2, -2.2, high), (2, 1.4, high+.05), white), K.box('wall_0', (-2.05, -2.2, low), (-2, 1.4, high), white), K.box('wall_1', (2, -2.2, low), (2.05, 1.4, high), white),
             K.box('wall_2', (-2, -2.25, low), (2, -2.2, high), white), K.box('wall_3', (-2, 1.4, low), (2, 1.45, high), white), *[K.box(f'lamp_{i}', (x-.5, y-.12, high-.03), (x+.5, y+.12, high-.001), lamp) for i, (x, y) in enumerate(((0, .1), (.2, -1.1)))]]
    return K.cut_up([top], .15)+legs+K.cut_up(shell, .4)


# ---- pneumatic cylinder of 32 mm bore on its assembly block (Fraunhofer Italia, fhi/piston-assembly-recordings 0018, MIT). Scale: covers of 45 x 45 mm with holes 32.5 mm apart (ISO 15552, bore 32).
AIR = dict(side=.045, apart=.0325, block=.020, pocket=.011, nut=.022, sleeve=.0086, cover=.020, spigot=.003, tube=.070, bore=.032, room=.0112, stick=.0095)
CORNERS = [(x*AIR['apart']/2, y*AIR['apart']/2) for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1))]


def _bore(ob, x, y, section, mat, n=36):
    """Cuts a round hole: section = (radius, z) from below to above."""
    s = [(0, section[0][1]), *section, (0, section[-1][1])]
    return K.cut(ob, K.move(K.revolve('bore', s, mat, n), (x, y, 0)))


@K.model
def air_block():
    """Aluminium block: four square pockets for the nuts round a shallow recess; beside it, at x = .057, a round stand for the piston. Origin: table, under the middle of the pockets."""
    alu, dark = K.material('coffee_grinder_alu', (.70, .71, .71), .42, .75), K.material('coffee_grinder_recess', (.60, .61, .62), .4, .75)
    h = AIR['block']
    ob = K.box('block', (-.065, -.037, 0), (.122, .037, h), alu, .0008)
    _bore(ob, 0, 0, [(.0155, h-.004), (.0155, h+.01)], dark, 48)
    for x, y in CORNERS:
        a = AIR['sleeve']/2+.0002
        K.cut(ob, K.loft('pocket', [[(x+u*s, y+v*s, z) for u, v in K.rounded_rect((-a, -a), (a, a), .0018, 4)] for z, s in ((h-AIR['pocket'], 1.), (h-.001, 1.), (h, 1.2), (h+.002, 1.6))], alu))
    _bore(ob, .057, 0, [(.0165, h-.004), (.0165, h-.001), (.0175, h), (.0175, h+.01)], dark, 48)
    return [ob]


@K.model
def sleeve_nut():
    """Long nut of a tie rod: M6 thread of 8 mm at its upper end, below it a wide hexagon socket; four flats. Origin: middle of its lower end, z towards the threaded end."""
    from models.metric_thread import tooth
    brass = K.material('coffee_grinder_nut', (.62, .52, .40), .34, .8)
    a, L, span, p = AIR['sleeve']/2, AIR['nut'], .008, .001
    r = .003-3*3**.5*p/16+.00015
    o = lambda q: K.rounded_rect((-q, -q), (q, q), .0022*q/a, 4)
    ob = K.loft('nut', [[(x, y, z) for x, y in o(q)] for z, q in ((0, a-.0006), (.0006, a), (L-.0006, a), (L, a-.0006))], brass)
    K.cut(ob, K.loft('socket', [[(x*s, y*s, z) for x, y in _hexagon(.0064)] for z, s in ((-.001, 1.1), (0, 1.1), (.0006, 1.), (L-span-.0015, 1.))], brass))
    _bore(ob, 0, 0, [(r+.25*p, L-span-.002), (r+.25*p, L-.0004), (r+.25*p+.0004, L), (r+.25*p+.0004, L+.001)], brass, 24)
    return [ob, K.move(tooth(r, p, span, True, brass, 24), (0, 0, L-span))]


def _port(ob, z, mat, dark):
    """The air connection in the side towards +x."""
    b = K.move(K.revolve('port', [(0, 0), (.0043, 0), (.0043, .008), (0, .008)], dark, 28), (.0145, 0, z), (0, 90, 0))
    return K.cut(ob, b)


@K.model
def air_rear():
    """Rear cover: holes for the four long screws, wide from below for the nuts; round rim on top for the tube; air connection at +x. Origin: middle of its lower face."""
    alu, dark = K.material('coffee_grinder_cast', (.66, .67, .68), .45, .7), K.material('coffee_grinder_black', (.045, .045, .05), .38)
    s, h, k = AIR['side']/2, AIR['cover'], AIR['spigot']
    ob = K.extrude('cover', K.rounded_rect((-s, -s), (s, s), .004, 5), 0, h, alu, .0005, 1)
    K.join(ob, K.revolve('rim', [(0, h-.002), (.01585, h-.002), (.01585, h+k-.0008), (.0150, h+k), (0, h+k)], alu, 64))
    _bore(ob, 0, 0, [(.0062, h-.012), (.0062, h+k+.001)], dark, 40)
    for x, y in CORNERS:
        _bore(ob, x, y, [(.0058, -.001), (.0058, 0), (.0055, .0005), (.0055, AIR['room']), (.0033, AIR['room']), (.0033, h-.0014), (.0046, h), (.0046, h+.001)], alu)
    return [_port(ob, .010, alu, dark)]


@K.model
def air_tube():
    """Square tube of a cylinder: bore 32 mm, a channel in each corner for the long screws, one side (+x) with a groove for a sensor. Origin: middle of its lower end."""
    alu, dark = K.material('coffee_grinder_drawn', (.78, .79, .80), .36, .7), K.material('coffee_grinder_slot', (.10, .10, .11), .5)
    s, h = AIR['side']/2, AIR['tube']
    ob = K.extrude('tube', K.rounded_rect((-s, -s), (s, s), .004, 5), 0, h, alu)
    r = AIR['bore']/2
    _bore(ob, 0, 0, [(r+.0008, -.001), (r+.0008, 0), (r, .0008), (r, h-.0008), (r+.0008, h), (r+.0008, h+.001)], alu, 64)
    for x, y in CORNERS:
        _bore(ob, x, y, [(.0046, -.001), (.0046, h+.001)], alu, 24)
    return [K.cut(ob, K.box('groove', (s-.0022, -.0025, -.001), (s+.001, .0025, h+.001), dark))]


@K.model
def air_piston():
    """Piston of 31.6 mm with its rod of 12 mm, one piece. Origin: middle of its lower face."""
    steel, black = K.material('coffee_grinder_rod', (.74, .75, .77), .2, .9), K.material('coffee_grinder_seal', (.05, .05, .055), .5)
    r, top = .0158, .094
    ob = K.revolve('piston', [(0, 0), (r-.0012, 0), (r, .0012), (r, .0148), (r-.0012, .016), (.006, .016), (.006, .030), (.006, .046), (.006, .062), (.006, .078), (.006, top-.002), (.0045, top), (0, top)], steel, 64)
    return [K.paint(ob, black, lambda c, n: c[2] < .0159 and np.hypot(c[0], c[1]) > r*.98)]


@K.model
def air_front():
    """Front cover: round rim below for the tube, a low collar on top round the hole for the rod, four holes, air connection at +x. Origin: middle of the face that lies on the tube; the rim hangs down 3 mm."""
    alu, dark, green = K.material('coffee_grinder_cast', (.66, .67, .68), .45, .7), K.material('coffee_grinder_black', (.045, .045, .05), .38), K.material('coffee_grinder_seal_green', (.05, .30, .16), .5)
    s, h, k = AIR['side']/2, AIR['cover'], AIR['spigot']
    ob = K.extrude('cover', K.rounded_rect((-s, -s), (s, s), .004, 5), 0, h, alu, .0005, 1)
    K.join(ob, K.revolve('rim', [(0, -k), (.0150, -k), (.01585, -k+.0008), (.01585, .002), (0, .002)], alu, 64))
    K.join(ob, K.revolve('collar', [(0, h-.002), (.015, h-.002), (.015, h+.005), (.014, h+.006), (0, h+.006)], alu, 64))
    _bore(ob, 0, 0, [(.0102, -k-.001), (.0102, -k), (.0062, -k+.004), (.0062, h+.0052), (.0072, h+.006), (.0072, h+.007)], green, 48)
    for x, y in CORNERS:
        _bore(ob, x, y, [(.0040, -.001), (.0040, 0), (.0033, .0008), (.0033, h-.0014), (.0044, h), (.0044, h+.001)], alu)
    return [_port(ob, .010, alu, dark)]


@K.model
def tie_screw():
    """Long screw of a cylinder: shaft 6 mm, 10 mm of M6 thread at its lower end, round head 9.8 x 18 mm with a hexagon socket. Origin: tip, z towards the head."""
    from models.metric_thread import tooth
    zinc = K.material('coffee_grinder_tie', (.62, .63, .65), .3, .85)
    p, span = .001, .010
    L = 2*AIR['cover']+AIR['tube']-AIR['stick']           # tip to under the head: the tip ends `stick` over the block
    r = .003-3*3**.5*p/16
    root = r-.25*p
    ob = K.revolve('screw', [(0, 0), (root-.0004, 0), (root, .0005), (root, span), (.0029, span+.0006), *[(.0029, z) for z in np.linspace(span+.012, L-.01, 7)], (.0029, L), (.0044, L), (.0049, L+.0005), (.0049, L+.009), (.0049, L+.0172), (.0043, L+.018), (0, L+.018)], zinc, 32)
    K.cut(ob, K.loft('socket', [[(x*s, y*s, z) for x, y in _hexagon(.005)] for z, s in ((L+.012, 1.), (L+.0176, 1.), (L+.018, 1.08), (L+.019, 1.08))], K.material('coffee_grinder_black', (.045, .045, .05), .38)))
    return [ob, tooth(r, p, span, False, zinc, 24)]


@K.model
def screw_stand(gap=.042):
    """Block of grey plastic in which the four long screws stand. Origin: table, middle."""
    grey = K.material('coffee_grinder_red', (.62, .05, .04), .45)
    ob = K.box('stand', (-2*gap+.004, -.016, 0), (2*gap-.004, .016, .050), grey, .001)
    for k in range(4):
        _bore(ob, (k-1.5)*gap, 0, [(.0033, .003), (.0033, .048), (.0050, .050), (.0050, .052)], grey, 28)
    return [ob]


@K.model
def blue_bench():
    """Light grey work table with a blue mat, in a plain white room."""
    grey, blue = K.material('coffee_grinder_table', (.72, .72, .70), .5), K.material('coffee_grinder_mat', (.02, .10, .36), .55)
    top = K.box('table', (-.65, -.45, -.030), (.65, .45, -.0002), grey)
    mat = K.box('mat', (-.27, -.24, -.004), (.29, .24, 0), blue)
    K.cut(top, K.box('in', (-.2701, -.2401, -.0041), (.2901, .2401, .001), grey))
    white, floor, lamp, leg = K.material('coffee_grinder_white', (.80, .80, .79), .7), K.material('coffee_grinder_floor', (.40, .33, .26), .6), K.material('coffee_grinder_lamp', (1., .96, .90), .5, emit=16.), K.material('coffee_grinder_leg', (.2, .2, .22), .5)
    low, high = -.75, 1.7
    legs = [K.box(f'leg_{i}', (x-.025, y-.025, low+.0005), (x+.025, y+.025, -.0305), leg) for i, (x, y) in enumerate(((-.6, -.4), (.6, -.4), (-.6, .4), (.6, .4)))]
    shell = [K.box('floor', (-2, -2, low-.05), (2, 2, low), floor), K.box('ceiling', (-2, -2, high), (2, 2, high+.05), white), K.box('wall_0', (-2.05, -2, low), (-2, 2, high), white), K.box('wall_1', (2, -2, low), (2.05, 2, high), white),
             K.box('wall_2', (-2, -2.05, low), (2, -2, high), white), K.box('wall_3', (-2, 2, low), (2, 2.05, high), white), *[K.box(f'lamp_{i}', (x-.5, y-.12, high-.03), (x+.5, y+.12, high-.001), lamp) for i, (x, y) in enumerate(((-.3, .6), (.3, -.7)))]]
    return K.cut_up([top], .15)+K.cut_up([mat], .1)+legs+K.cut_up(shell, .4)
