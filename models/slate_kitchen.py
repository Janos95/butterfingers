"""Levers and lids that the jaws hold (DROID)."""
from math import cos, pi, sin

import numpy as np

from models import kit as K


@K.model
def lever_toaster(up=.006, down=.052, cord=True):
    """Black toaster for two slices with a chrome face ("Oster"), on z = 0; its face looks to -x. Origin: under the lever's slit, in the plane of the face. Joint `lever` slides down, 0 is where it stands at rest,
    `up` above it lifts small slices. Measured in DROID TRI+52ca9b6a+2023-12-06-10h-43m-30s: face 122 x 140 mm, recess 32 x 94 mm, the lever 45 mm wide and 24 mm thick where the jaws hold it, slanting (they come down at
    45 degrees). Guessed: the hollow behind the lever's lip, everything at the back."""
    black, dark = K.material('slate_gloss', (.016, .016, .018), .16), K.material('slate_slit', (.008, .008, .009), .7)
    chrome, satin = K.material('slate_chrome', (.78, .78, .77), .10, .95), K.material('slate_satin', (.60, .60, .57), .36, .55)
    knob = K.material('slate_lever', (.030, .030, .034), .42)
    c, w, h, L = -.008, .069, .189, .235                 # the body's middle, half width, height, length
    ring = lambda x, d: [(x, y, z) for y, z in K.rounded_rect((c-w+d, .010+d), (c+w-d, h-d), .026-d*.5, 8)]
    body = K.loft('body', [ring(L, .010), ring(L-.004, .003), ring(L-.012, 0), ring(.014, 0), ring(.006, .002), ring(.0025, .006)], black)
    for i, y in enumerate((-.036, .020)):
        K.cut(body, K.box(f'bread_{i}', (.050, y-.006, .070), (.195, y+.022, .30), dark))
    pocket = lambda n, m: K.loft(n, [[(x, y, z) for y, z in K.rounded_rect((-.016+d, .056+d), (.016-d, .151-d), .005, 5)] for x, d in ((-.02, 0), (.002, 0), (.015, .003))], m)
    plate = lambda n, x0, x1, lo, hi, r, m: K.loft(n, [[(x, y, z) for y, z in K.rounded_rect(lo, hi, r, 8)] for x in (x0, x1)], m)
    parts = [body]
    for n, x0, x1, lo, hi, r, m in (('face', -.0006, .0036, (-.065, .030), (.057, .170), .024, chrome), ('panel', -.0020, -.0008, (-.051, .044), (.043, .158), .014, satin)):
        p = plate(n, x0, x1, lo, hi, r, m)
        K.cut(p, pocket('hole', chrome))
        parts.append(p)
    K.cut(body, pocket('hole', chrome))
    K.cut(body, K.box('slit', (.014, -.0045, .062), (.046, .0045, .148), dark))
    parts += [K.box('buttons', (-.0036, .0225, .086), (-.0022, .0375, .126), dark, .0006, 1), K.box('track', (-.0026, -.026, .0485), (-.0022, .022, .0505), dark), K.move(K.revolve('dial', [(0, 0), (.0062, 0), (.0056, .009), (0, .0095)], dark, 24), (-.0022, .022, .0495), (0, -90, 0))]
    parts += [K.box(f'mark_{i}', (-.00235, *a), (-.0021, *b), dark) for i, (a, b) in enumerate((((.0265, .133), (.0275, .147)), ((.0220, .1395), (.0320, .1405)), ((.0305, .134), (.0315, .146))))]
    # the two bars over the slots, and feet
    parts += [K.sweep(f'bar_{i}', K.smooth([(.040, y, h-.002), (.052, y, h+.010), (.120, y, h+.012), (.190, y, h+.010), (.202, y, h-.002)], 5), K.circle(.0036, 10), chrome, (0, 1, 0)) for i, y in enumerate((-.056, .038))]
    parts += [K.box(f'foot_{i}', (x, y, .0003), (x+.018, y+.014, .0098), dark) for i, (x, y) in enumerate(((.02, -.060), (.02, .030), (.19, -.060), (.19, .030)))]
    if cord:
        parts.append(K.sweep('cord', K.smooth([(L-.004, -.02, .030), (L+.02, -.02, .018), (L+.04, -.045, .0048), (L+.03, -.11, .0044), (L-.02, -.175, .0044), (L-.10, -.215, .0044)], 6), K.circle(.0036, 8), dark, (0, 0, 1)))
    # the lever: section in x (out of the face is -x) and z, drawn along y; points every 5 mm on the two slanting faces that the jaws press
    s = [(.0125, .1300), (.0045, .1200), (-.0120, .1130), (-.0205, .1123), (-.0240, .1158), (-.0275, .1193), (-.0310, .1228), (-.0326, .1244), (-.0338, .1256), (-.0347, .1310), (-.0330, .1395), (-.0285, .1452), (-.0220, .1474), (-.0187, .1441), (-.0153, .1407), (-.0120, .1374), (-.0040, .1345), (.0045, .1340)]
    s = [(x+.0041, z-.0043) if x < -.005 else (x, z-.0043) for x, z in s]            # the jaws reach 6 mm further than the hand's own point
    ys = [(-.0225, .72), (-.0205, .90), (-.0170, 1), *[(-.0170+.00425*k, 1) for k in range(1, 8)], (.0170, 1), (.0205, .90), (.0225, .72)]
    lever = K.loft('lever', [[(x*(.80+.20*q) if x < 0 else x*q, y if x < 0 else y*.60, .1257+(z-.1257)*(.6+.4*q)) for x, z in s] for y, q in ys], knob)
    K.join(lever, K.box('stem', (.0060, -.0030, .1200), (.0400, .0030, .1300), dark))
    return parts+[lever], {'lever': dict(joint='slide', axis=[0., 0., -1.], limits=[-up, down], q0=0.)}


@K.model
def brita(lid=True):
    """Filter jug with a red lid, half full, as one closed piece: footprint about 15 cm, 26 cm high; handle to +x."""
    red, clear, grey = K.material('slate_red', (.72, .03, .05), .22), K.material('slate_smoke', (.34, .34, .36), .10, clear=.75), K.material('slate_handle', (.42, .43, .45), .4)
    ring = lambda z, a, b: [(x, y, z) for x, y in K.oval(0, 0, a, b, b, 2.6, 40)]
    jug = K.loft('jug', [ring(.0005, .056, .054), ring(.004, .060, .058), ring(.18, .076, .070), ring(.238, .081, .073)], clear)
    top = K.loft('lid', [ring(.2382, .079, .071), ring(.2400, .085, .076), ring(.2540, .085, .076), ring(.2620, .072, .064)], red)
    well = K.loft('well', [ring(.130, .042, .042), ring(.2378, .064, .058)], red)
    loop = K.sweep('grip', K.smooth([(.076, 0, .222), (.111, 0, .213), (.121, 0, .145), (.100, 0, .065), (.064, 0, .042)], 6), K.rounded_rect((-.011, -.007), (.011, .007), .005, 3), grey, (0, 1, 0))
    return [well, K.join(K.join(jug, top), loop)]


@K.model
def slate_kitchen(ground=-.86, h=1.55):
    """Corner of a dark kitchen: two runs of granite on red-brown cupboards, brown slate behind, a white sink at the left, window with a dark curtain over it, a bright one at the right. z = 0 is the counter's top.
    x goes along the back wall to the right corner, y to the back wall; the arm's base stands at 0, 0 in the open corner. From DROID TRI+52ca9b6a+2023-12-06-10h-43m-30s: fronts, walls, sockets, sink and the things that stand
    there lie on two square directions within 2 cm. Guessed: what is below the counter, behind the arm and above."""
    from models.dark_sink import _dark_stone, _slate
    from models.room import lamps
    stone = K.material('slate_stone', rough=.14, image=_dark_stone(K.TEX/'dark_sink_stone.png'))
    slate = K.material('slate_slate', rough=.6, image=_slate(K.TEX/'dark_sink_slate.png'))
    wood, dark = K.material('slate_cherry', (.33, .14, .075), .4), K.material('slate_shadow', (.05, .035, .03), .8)
    floor = K.material('slate_floor', (.42, .27, .16), .5)
    wall, white = K.material('slate_wall', (.50, .36, .28), .85), K.material('slate_ceramic', (.86, .82, .74), .2)
    plate = K.material('slate_socket', (.82, .80, .74), .4)
    steel, black = K.material('slate_steel', (.62, .62, .62), .25, .9), K.material('slate_black', (.02, .02, .022), .3)
    cloth = K.material('slate_curtain', (.045, .045, .070), .9)
    day = K.material('slate_day', (.93, .96, 1.), .9, emit=6.)
    W, E, F, G, L, S = .925, .960, .275, .270, -1.75, -1.75           # back wall, right wall, fronts of the two runs, ends
    x0, x1, y0, y1 = -1.150, -.440, .365, .745
    run = K.extrude('counter', [(L, F), (G, F), (G, S), (E-.0004, S), (E-.0004, W-.0004), (L, W-.0004)], -.035, 0, stone, .004, 2)
    K.cut(run, K.extrude('hole', K.rounded_rect((x0, y0), (x1, y1), .045, 8), -.1, .1, stone))
    parts = [K.box_uv(run, .6)]
    ring = lambda d, z, r: [(x, y, z) for x, y in K.rounded_rect((x0+d, y0+d), (x1-d, y1-d), max(.012, r), 8)]
    parts.append(K.loft('sink', [ring(.034, -.2152, .030), ring(.002, -.19, .04), ring(-.012, -.055, .05),
                                 ring(-.012, -.0356, .05), ring(.0, -.0356, .045), ring(.004, -.06, .045),
                                 ring(.012, -.17, .040), ring(.022, -.194, .035), ring(.045, -.202, .030)], white))
    parts.append(K.move(K.revolve('drain', [(0, 0), (.042, 0), (.044, .002), (.040, .003), (.030, .001), (0, .001)], steel, 32), ((x0+x1)/2, .53, -.2018)))
    # cupboards below: body, doors with small round pulls
    low = ground+.10
    parts += [K.box('body_a', (L, F+.045, low), (x0-.02, W-.0004, -.0354), wood),
              K.box('body_b', (x1+.02, F+.045, low), (E-.0004, W-.0004, -.0354), wood),
              K.box('body_s', (x0-.0198, F+.045, low), (x1+.0198, W-.0004, -.2202), wood),
              K.box('body_f', (x0-.0198, F+.045, -.2200), (x1+.0198, F+.060, -.0354), wood),
              K.box('body_c', (G+.045, S, low), (E-.0004, F+.0448, -.0354), wood),
              K.box('kick_a', (L, F+.10, ground), (E-.0004, W-.0004, low-.0004), dark),
              K.box('kick_c', (G+.10, S, ground), (E-.0004, F+.0998, low-.0004), dark)]
    def front(n, a, b, z0, z1, side):
        p = [K.box(n, (a+.004, F+.026, z0), (b-.004, F+.0446, z1), wood, .003, 2) if side == 'a' else K.box(n,
                   (G+.026, a+.004, z0), (G+.0446, b-.004, z1), wood, .003, 2)]
        i = [K.box(n+'_in', (a+.055, F+.0225, z0+.05), (b-.055, F+.0258, z1-.05), wood, .002,
                   1) if side == 'a' else K.box(n+'_in', (G+.0225, a+.055, z0+.05), (G+.0258, b-.055, z1-.05), wood, .002,
                   1)] if z1-z0 > .2 else []
        return p+i
    for i in range(4):
        a = L+.02+.48*i
        parts += front(f'door_a{i}', a, a+.48, low+.01, -.20, 'a')+front(f'drawer_a{i}', a, a+.48, -.19, -.045, 'a')
    for i in range(4):
        a = S+.02+.48*i
        parts += front(f'door_c{i}', a, a+.48, low+.01, -.20, 'c')+front(f'drawer_c{i}', a, a+.48, -.19, -.045, 'c')
    # slate on both walls, sockets, windows
    sheet = lambda n, lo, hi: K.box_uv(K.box(n, lo, hi, slate), 1.2)
    parts += [sheet('splash_a', (L, W, .0002), (E+.012, W+.012, .52)), sheet('splash_c', (E, S, .0002), (E+.012, W-.0002, .52)),
              K.box('socket_a', (.182, W-.007, .143), (.288, W-.0002, .258), plate, .002, 1),
              K.box('socket_c', (E-.007, .615, .140), (E-.0002, .690, .256), plate, .002, 1),
              K.box('switch_c', (E-.006, .440, .140), (E-.0002, .510, .250), steel, .002, 1)]
    parts += [K.box(f'hole_{i}', (x-.012, W-.0085, z), (x+.012, W-.0068, z+.022), plate, .001,
                    1) for i, (x, z) in enumerate(((.262, .163), (.262, .213)))]+[K.box('rocker', (.200, W-.0085, .172),
                    (.220, W-.0068, .230), plate, .001, 1)]
    parts += [K.box('wall_a', (L, W+.0002, .5202), (E+.1, W+.10, h), wall),
              K.box('wall_a_low', (L, W+.0122, ground), (E+.1, W+.10, .52), wall),
              K.box('wall_c', (E+.0002, S, .5202), (E+.10, W, h), wall),
              K.box('wall_c_low', (E+.0122, S, ground), (E+.10, W, .52), wall)]
    parts += [K.box('window_a', (-.79, W-.006, .20), (-.56, W-.0002, 1.25), day),
              K.box('window_c', (E-.006, -1.30, .20), (E-.0002, -.50, 1.20), day),
              K.box('sill_c', (E-.05, -1.34, .175), (E-.0002, -.46, .1998), plate, .003, 1)]
    n = 60
    xs = np.linspace(-1.70, -.80, n)
    parts.append(K.extrude('curtain',
                           [(x, W-.0070) for x in xs]+[(x, W-.040-.010*sin(24*pi*k/n)) for k, x in reversed(list(enumerate(xs)))],
                           .03, 1.35, cloth))
    parts += [K.box('curtain_r', (-.555, W-.030, .30), (-.42, W-.0002, 1.35), cloth, .004, 1)]
    # cupboards above: right of the window along the back wall, and in the corner
    parts += [K.box('upper_a', (-.30, W-.330, .56), (E-.0004, W-.0004, 1.30), wood, .003, 1),
              K.box('upper_edge', (-.30, W-.345, .535), (E-.0004, W-.0004, .5598), K.material('slate_edge', (.40, .34, .20), .5), .002, 1)]
    parts += [K.box(f'upper_door_{i}', (a+.004, W-.350, .575), (a+.406, W-.3302, 1.29), wood, .003, 2) for i, a in enumerate((-.29, .12, .53))]
    # things that stay: blender in the corner, paper roll, rack at the sink, knife block, jar of spices
    glass = K.material('slate_glass', (.55, .56, .57), .1, clear=.8)
    def turned(n, prof, m, xy, k=32):
        return K.move(K.revolve(n, prof, m, k), (*xy, .0003))
    parts += [turned('blender', [(0, 0), (.070, 0), (.072, .006), (.054, .130), (0, .130)], steel, (.745, .770)),
              turned('blender_jug', [(0, .1302), (.048, .1302), (.066, .300), (0, .300)], glass, (.745, .770)),
              turned('blender_lid', [(0, .3002), (.067, .3002), (.064, .325), (0, .325)], black, (.745, .770)),
              K.box('rack', (-.375, .600, .0003), (-.070, .880, .012), steel, .002, 1),
              K.box('rack_f', (-.375, .600, .0122), (-.070, .606, .095), steel, .001, 1),
              K.box('rack_b', (-.375, .874, .0122), (-.070, .880, .095), steel, .001, 1),
              K.box('rack_l', (-.375, .6062, .0122), (-.369, .8738, .095), steel, .001, 1),
              K.box('rack_r', (-.076, .6062, .0122), (-.070, .8738, .095), steel, .001, 1),
              K.move(K.revolve('purple_plate', [(0, 0), (.055, 0), (.085, .014), (.087, .017), (.054, .004), (0, .004)],
                               K.material('slate_violet', (.55, .16, .80), .4), 40), (-.350, .640, .185), (72, 0, 25)),
              K.box('knives', (.66, -1.30, .0003), (.76, -1.18, .200), K.material('slate_block', (.62, .42, .22), .5), .004, 2),
              turned('spices', [(0, 0), (.075, 0), (.075, .28), (.03, .30), (0, .30)], steel, (.74, -.98))]
    # the room behind
    X, Y = -2.6, -2.6
    parts += [K.box('floor', (X-.1, Y-.1, ground-.08), (E+.1, W+.1, ground-.0002), floor),
              K.box('ceiling', (X-.1, Y-.1, h), (E+.1, W+.1, h+.08), wall),
              K.box('side_l', (X-.1, Y-.1, ground), (X, W+.1, h), wall),
              K.box('side_f', (X, Y-.1, ground), (E+.1, Y, h), wall),
              K.box('back_l', (X, W+.0002, ground), (L-.0002, W+.1, h), wall), K.box('right_f', (E+.0002, Y, ground), (E+.1, S-.0002, h), wall)]
    return K.cut_up(parts)+lamps([(-.9, -.8), (.1, -1.4)], h)


@K.model
def slate_party_cup(rgb=(.80, .92, .12), r=.0450, foot=.0320, height=.082, wall=.0014):
    """Plastic cup for children: thin, wider at the top."""
    out = [(0, .0030), (foot-.004, .0030), (foot-.003, 0), (foot-.0005, .0004), (foot, .0016), (r, height-.0010), (r-.0002, height-.0002), (r-wall/2, height)]
    inner = [(r-wall, height-.0004), (foot-wall, .0062), (foot-wall-.0020, .0050), (0, .0048)]
    return [K.revolve('cup', out+inner, K.material('cup_%02x%02x%02x' % tuple(int(255*c) for c in rgb), rgb, .35), 48)]


@K.model
def slate_towel_roll(r=.046, height=.300):
    """Kitchen paper on its stand; one fixed piece."""
    paper, steel = K.material('slate_paper', (.90, .88, .82), .9), K.material('slate_wire', (.60, .60, .60), .25, .9)
    return [K.revolve('roll', [(.021, .010), (r, .010), (r, height), (.021, height)], paper, 40), K.revolve('stand', [(0, .0003), (.075, .0003), (.075, .006), (.006, .0065), (.006, height+.015), (0, height+.018)], steel, 32)]


@K.model
def slate_lever_tap(open_=21., aside=0., spout_at=-4., axis=(.686, .733, -.10), turn=27.):
    """The tap of steel_lever_tap (same kitchen, TRI, 640 Palo Alto Ave) as it stands in TRI+52ca9b6a+2023-10-17-13h-55m-37s: its lever leans over the spout and swings down sideways, the way a ball tap does, about one
    slanting axis. +x is where the open lever leans, `spout_at` the direction of the spout, z = 0 the foot. Joint `lever`: 0 = open, as at the start; `turn` degrees = shut, an end stop."""
    from models.lever_sink import PIN, steel_lever_tap
    (foot, spout, lever), _ = steel_lever_tap()
    K.move(spout, rot=(0, 0, 40+spout_at))
    lever.location = (0, 0, 0)
    K.move(lever, rot=(0, open_, 0))
    K.move(lever, rot=(0, 0, aside))
    lever.location = (0, 0, PIN)
    n = np.array(axis)/np.linalg.norm(axis)
    return [foot, spout, lever], dict(lever=dict(joint='hinge', axis=[float(v) for v in n], limits=[np.radians(-4), np.radians(turn)], q0=0.))


def _sleeve(path, n=1024, h=768):
    """Printed sleeve of the washing-up liquid: dark violet with pale blossoms, a green name on it."""
    from PIL import Image, ImageDraw, ImageFilter
    r = np.random.default_rng(119)
    im = Image.new('RGB', (n, h), (52, 22, 58))
    d = ImageDraw.Draw(im)
    for y0, y1, k in ((0, 400, 330), (650, h, 110)):
        for _ in range(k):
            x, y, s = r.uniform(0, n), r.uniform(y0, y1), r.uniform(16, 30)
            c = tuple(int(v) for v in np.array([176, 140, 190])*r.uniform(.75, 1.15))
            for w in (-n, 0, n):
                for a in np.arange(5)*2*pi/5+r.uniform(0, 6):
                    d.ellipse([x+w+.6*s*cos(a)-.45*s, y+.6*s*sin(a)-.45*s, x+w+.6*s*cos(a)+.45*s, y+.6*s*sin(a)+.45*s], fill=c)
                d.ellipse([x+w-.25*s, y-.25*s, x+w+.25*s, y+.25*s], fill=(60, 26, 70))
    for x in (90, 602):
        d.rounded_rectangle([x, 420, x+300, 500], 30, fill=(122, 168, 40))
        d.text((x+40, 425), 'Palma', fill=(235, 240, 210), font_size=64)
        d.rectangle([x+60, 540, x+240, 548], fill=(170, 150, 180))
        d.rectangle([x+60, 565, x+200, 573], fill=(170, 150, 180))
    im.filter(ImageFilter.GaussianBlur(1.2)).save(path)
    return path


@K.model
def violet_bottle(r=.0330, height=.236):
    """Bottle of washing-up liquid with a violet flowered sleeve and a clear cap, wider at its shoulder."""
    sleeve, cap = K.material('slate_sleeve', rough=.3, image=_sleeve(K.TEX/'slate_sleeve.png')), K.material('slate_cap', (.80, .82, .84), .2)
    n = 48; rows = [(0, .0290), (.003, .0318), (.020, .0322), (.060, .0300), (.100, .0305), (.140, r), (.170, .0320), (.188, .0262), (.198, .0165)]
    b = K.loft('bottle', [[(q*cos(a), q*sin(a), z) for a in (2*pi*k/n for k in range(n))] for z, q in rows], sleeve)
    uv = b.data.uv_layers.new(name='UVMap') if not b.data.uv_layers else b.data.uv_layers[0]
    for f in b.data.polygons:
        a = [np.arctan2(b.data.vertices[b.data.loops[i].vertex_index].co.y, b.data.vertices[b.data.loops[i].vertex_index].co.x)/(2*pi) for i in f.loop_indices]
        for i, u in zip(f.loop_indices, a):
            uv.data[i].uv = (u+(1 if max(a)-u > .5 else 0), b.data.vertices[b.data.loops[i].vertex_index].co.z/.198)
    return [b, K.revolve('cap', [(0, .1982), (.0150, .1982), (.0165, .200), (.0160, .224), (.0100, .232), (0, height)], cap, 32)]


@K.model
def white_pump(w=.082, d=.052, shoulder=.150, height=.214):
    """White flat hand soap with a pump and a printed flower; its broad side looks along y, the nozzle along +x."""
    white, green, orange, grey = K.material('slate_soap_white', (.86, .87, .85), .3), K.material('slate_soap_green', (.30, .45, .18), .5), K.material('slate_soap_blue', (.08, .30, .62), .5), K.material('slate_soap_grey', (.45, .48, .50), .5)
    ring = lambda a, b, q, z: [(x, y, z) for x, y in K.rounded_rect((-a, -b), (a, b), q, 7)]
    a, b = w/2, d/2
    body = K.loft('soap', [ring(a-.003, b-.003, .012, 0), ring(a, b, .014, .003), ring(a, b, .014, shoulder-.014), ring(a-.004, b-.003, .014, shoulder-.004), ring(a-.016, b-.010, .014, shoulder)], white)
    pump = K.revolve('pump', [(0, shoulder-.004), (.0170, shoulder-.004), (.0170, shoulder+.022), (.0150, shoulder+.025), (.0065, shoulder+.027), (.0065, height-.012), (0, height-.012)], white, 32)
    head = K.loft('head', [[(x, y, z+dz) for y, z in K.rounded_rect((-q, -t), (q, t), min(q, t)*.6, 4)] for x, q, t, dz in ((-.016, .009, .004, height-.007), (-.008, .0125, .006, height-.007), (.012, .0115, .006, height-.007), (.030, .006, .004, height-.006), (.046, .0045, .003, height-.010))], white)
    marks = [K.box(f'm{i}', (x0, s*(b+.0002)-.0002, z0), (x1, s*(b+.0002)+.0002, z1), m) for s in (1, -1) for i, (x0, x1, z0, z1, m) in enumerate(((-.018, .018, .126, .131, green), (-.006, .006, .106, .116, orange), (-.006, .006, .095, .1052, green), (-.014, .014, .076, .078, grey), (-.012, .012, .069, .071, grey), (-.014, .014, .050, .052, grey)))]
    return [K.join(K.join(body, pump), head)]+marks


@K.model
def scrubber(r=.044, height=.036, rgb=(.0, .36, .28)):
    """Round scouring sponge, green, with ribs round its side."""
    n = 64
    m = K.material('slate_scrub_%02x' % int(rgb[1]*255), rgb, .95)
    ring = lambda z, q, k: [((q+k*cos(16*a))*cos(a), (q+k*cos(16*a))*sin(a), z) for a in (2*pi*i/n for i in range(n))]
    return [K.loft('scrubber', [ring(0, r-.003, .0005), ring(.003, r, .0010), ring(height-.003, r, .0010), ring(height, r-.003, .0005)], m)]


@K.model
def flat_sponge(size=(.115, .075, .010), rgb=(.26, .56, .16)):
    """Thin light green sponge cloth."""
    a, b, c = size
    ring = lambda z, d: [(x, y, z) for x, y in K.rounded_rect((-a/2+d, -b/2+d), (a/2-d, b/2-d), .012, 6)]
    return [K.loft('sponge', [ring(0, .002), ring(.002, 0), ring(c-.002, 0), ring(c, .002)], K.material('slate_sponge_green', rgb, .95))]


@K.model
def sink_stuff():
    """What stands round the sink on 17 October and stays there: air gap, blue tape and a cup behind the tap, dish rack in the corner, toaster oven, tubs, clock and boxes on the wing. Origin of white_sink_room."""
    white, chrome, black, blue = K.material('slate_plastic', (.86, .87, .86), .35), K.material('rolltop_chrome', (.72, .72, .73), .18, .9), K.material('slate_black', (.02, .02, .022), .3), K.material('slate_yellow', (.72, .50, .06), .5)
    pink, green, clear = K.material('slate_pink', (.75, .10, .30), .5), K.material('slate_cloth_green', (.30, .55, .34), .9), K.material('slate_cloudy', (.78, .81, .80), .2)
    p, at = [], None
    def at(ob, x, y, z=.0002, turn=0):
        p.append(K.move(ob, (x, y, z), (0, 0, turn)))
    gap = K.revolve('air_gap', [(0, 0), (.0225, 0), (.0225, .050), (.0205, .062), (.0150, .068), (0, .0695)], chrome, 32)
    K.paint(gap, black, lambda c, n: .024 < c.z < .046 and n.x < -.80 and abs(c.y) < .008)
    at(gap, .548, .148, .0047)
    at(K.revolve('tape', [(.028, 0), (.044, 0), (.044, .046), (.028, .046)], blue, 40), .520, .062, .0047)
    at(K.revolve('jar', [(0, 0), (.020, 0), (.021, .044), (0, .046)], black, 24), .470, .092, .0047)
    # toaster oven, seen from its side: white, with slots
    oven = K.box('oven', (-.125, -.165, .016), (.125, .165, .215), white, .010, 3)
    at(oven, .405, 1.350, turn=-12)
    at(K.box('oven_glass', (-.1272, -.150, .040), (-.1252, .090, .190), black), .405, 1.350, turn=-12)
    for i in range(4):
        for j in (0, 1):
            at(K.box(f'vent_{i}{j}', (-.030, -.1662, .060+.018*i+.075*j*0), (.030, -.1652, .066+.018*i), black), .405+(.045 if j else -.045), 1.350-(.0094 if j else -.0094), turn=-12)
    for i, (x, y) in enumerate(((-.10, -.14), (.10, -.14), (-.10, .14), (.10, .14))):
        at(K.box(f'oven_foot_{i}', (x-.012, y-.012, 0), (x+.012, y+.012, .0158), black), .405, 1.350, turn=-12)
    # dish rack with its tray in the corner
    rack = K.box('rack', (-.140, -.180, .012), (.140, .180, .100), white, .018, 3)
    K.cut(rack, K.box('hollow', (-.130, -.170, .022), (.130, .170, .2), white, .014, 3))
    for i in range(8):
        for s in (-1, 1):
            K.cut(rack, K.box('slot', (s*.140-.03, -.150+.040*i, .038), (s*.140+.03, -.136+.040*i, .084), white))
    at(rack, .400, -.400, .0052)
    at(K.box('tray', (-.165, -.195, 0), (.165, .195, .005), white, .002, 1), .400, -.400)
    # wing: clock, box with a pink band, boxes at the end
    clock = K.revolve('clock', [(0, 0), (.070, 0), (.074, .006), (.074, .040), (.064, .046), (.058, .040), (0, .040)], black, 40)
    K.paint(clock, white, lambda c, n: c.z > .039 and (c.x**2+c.y**2)**.5 < .057)
    p.append(K.move(clock, (-.230, -.560, .080), (-78, 0, 0)))
    at(K.box('packet', (-.045, -.025, 0), (.045, .025, .070), pink, .001, 1), -.060, -.560); at(K.box('packet_top', (-.045, -.025, .0702), (.045, .025, .130), white, .001, 1), -.060, -.560)
    at(K.box('box_red', (-.07, -.05, 0), (.07, .05, .045), K.material('slate_red', (.72, .03, .05), .22), .003, 1), -.780, -.520); at(K.box('box_teal', (-.09, -.06, 0), (.09, .06, .030), K.material('slate_teal', (.20, .55, .60), .5), .003, 1), -.600, -.500)
    # left of the oven: a tub with a cloth, a glass
    tub = K.loft('tub', [[(x, y, z) for x, y in K.rounded_rect((-a, -b), (a, b), .02, 5)] for z, a, b in ((0, .085, .11), (.004, .090, .115), (.190, .105, .130))], white)
    at(tub, .330, 1.720); at(K.box('cloth', (-.115, -.140, .1902), (.115, .140, .204), green, .006, 2), .330, 1.720)
    at(K.revolve('glass', [(0, 0), (.030, 0), (.034, .100), (.0320, .100), (.0285, .006), (0, .006)], clear, 32), .190, 1.450)
    return p


def _speckle(path, rgb, spots, amount=.05, seed=5, n=1024):
    """Mottled laminate: a tone with soft clouds and fine grain."""
    from PIL import Image, ImageFilter
    r = np.random.default_rng(seed)
    a = np.zeros((n, n))
    for k, w in ((8, 1.), (16, .8), (64, .6), (256, .35)):
        im = Image.fromarray((255*np.kron(r.random((k, k)), np.ones((n//k, n//k)))).astype(np.uint8)).filter(ImageFilter.GaussianBlur(n/k/2.2))
        a += w*(np.asarray(im)/255.-.5)
    a = a[..., None]/a.std()*amount
    im = np.array(rgb)*(1+a)+np.array(spots)*np.clip(a-1.2*amount, 0, None)*2
    Image.fromarray(np.clip(im+r.normal(0, 2.2, (n, n, 1)), 0, 255).astype(np.uint8)).save(path)
    return path


def _slats(tag, x, y, turn, wood, g, high=.86):
    """Oak chair with upright slats, its back at +y before it is turned."""
    p = [K.box('seat', (-.21, -.21, .42), (.21, .20, .45), wood, .010, 2)]
    p += [K.box(f'leg_{i}', (a-.018, b-.018, 0), (a+.018, b+.018, .4198), wood, .003,
                1) for i, (a, b) in enumerate(((-.18, -.18), (.18, -.18), (-.18, .17), (.18, .17)))]
    p += [K.box(f'post_{i}', (a-.018, .2015, .40), (a+.018, .232, high-.075), wood, .004, 1) for i, a in enumerate((-.205, .205))]
    p += [K.box('crest', (-.235, .200, high-.0748), (.235, .236, high), wood, .010, 2),
          K.box('low_rail', (-.1868, .206, .52), (.1868, .228, .555), wood, .003, 1)]
    p += [K.box(f'slat_{i}', (a-.014, .209, .5552), (a+.014, .224, high-.0750), wood, .002, 1) for i, a in enumerate(np.linspace(-.145, .145, 6))]
    for o in p:
        o.name = f'{tag}_{o.name}'
        K.move(o, (x, y, g), (0, 0, turn))
    return p


@K.model
def slate_grey_table(ground=-.74, h=1.62):
    """Dining table with a grey mottled top and a light wooden edge, three oak chairs, a grey wall behind it, a kitchen door side and a dark training corner. z = 0 is the table's top, axes as the arm's; the table reaches from
    x = .33 to 1.15 and from y = -.595 to .62. Measured in ILIAD+50aee79f+2023-08-15-23h-30m-58s: the table's four edges (both cameras within 2 cm), chairs within 5 cm. Guessed: the walls' distance (one ray), all behind the arm."""
    from models.room import lamps
    top, oak = K.material('slate_laminate', rough=.35, image=_speckle(K.TEX/'slate_laminate.png', (138, 138, 134), (40, 42, 44))), K.material('slate_oak', (.62, .45, .26), .45)
    wall, white, dark, black = K.material('slate_grey_wall', (.42, .42, .41), .9), K.material('slate_white_front', (.74, .74, .72), .5), K.material('slate_carpet', (.055, .055, .06), .95), K.material('slate_black', (.02, .02, .022), .3)
    plate, beige, steel = K.material('slate_socket', (.82, .80, .74), .4), K.material('slate_beige', (.72, .66, .46), .5), K.material('slate_steel', (.62, .62, .62), .25, .9)
    x0, x1, y0, y1 = .330, 1.150, -.595, .620
    parts = [K.box_uv(K.box('top', (x0+.0062, y0+.0062, -.032), (x1-.0062, y1-.0062, 0), top), .9)]
    parts += [K.box('edge_a', (x0, y0, -.034), (x0+.006, y1, -.0004), oak, .002, 1), K.box('edge_b', (x1-.006, y0, -.034), (x1, y1, -.0004), oak, .002, 1), K.box('edge_c', (x0+.0062, y0, -.034), (x1-.0062, y0+.006, -.0004), oak, .002, 1), K.box('edge_d', (x0+.0062, y1-.006, -.034), (x1-.0062, y1, -.0004), oak, .002, 1)]
    parts += [K.box(f'leg_{i}', (x-.03, y-.03, ground), (x+.03, y+.03, -.0342), oak, .004, 1) for i, (x, y) in enumerate(((x0+.06, y0+.06), (x1-.06, y0+.06), (x0+.06, y1-.06), (x1-.06, y1-.06)))]
    parts += _slats('chair_a', 1.02, -.055, -90, oak, ground)+_slats('chair_b', .665, -.560, 180, oak, ground)+_slats('chair_c', .650, .580, 0, oak, ground)
    W, S = 1.500, -1.250                                  # the wall behind the table and where it ends
    parts += [K.box('wall', (W, S, ground), (W+.10, 2.4, h), wall), K.box('switches', (W-.007, -.330, .440), (W-.0002, -.215, .555), plate, .002, 1), K.box('switch_l', (W-.011, -.300, .485), (W-.0072, -.290, .510), plate), K.box('switch_r', (W-.011, -.255, .485), (W-.0072, -.245, .510), plate),
              K.box('thermostat', (W-.030, -.100, .425), (W-.0002, -.030, .560), beige, .004, 1), K.move(K.revolve('dial', [(0, 0), (.020, 0), (.018, .010), (0, .010)], beige, 28), (W-.0302, -.065, .470), (0, -90, 0))]
    # the other room: white fronts at the right, a sideboard with a microwave
    F = -1.500
    parts += [K.box(f'front_{i}', (a+.003, F-.04, ground+.05), (a+.497, F, h-.1), white, .002, 1) for i, a in enumerate((.40, .90))]+[K.box('front_side', (.16, F-.5, ground), (.398, F, h-.1), dark)]
    parts += [K.box(f'pull_{i}', (x-.018, F+.0002, .30), (x+.018, F+.003, .37), black) for i, x in enumerate((.78,))]
    parts += [K.box('low', (1.42, F-.60, ground), (2.10, F-.002, .02), white, .003, 1), K.box('low_top', (1.41, F-.62, .0202), (2.12, F+.01, .045), plate, .003, 1), K.box('micro', (1.46, F-.45, .0502), (1.90, F-.10, .28), steel, .004, 1), K.box('micro_glass', (1.48, F-.0998, .075), (1.78, F-.0970, .255), black)]
    # the dark corner behind the third chair: treadmill, a screen, bags
    parts += [K.box('screen', (.95, 1.25, -.05), (1.42, 1.33, .62), black, .004, 1), K.box('screen_foot', (.90, 1.15, ground), (1.46, 1.50, -.0502), K.material('slate_shelf', (.12, .11, .10), .7), .004, 1), K.box('mill', (-.35, 1.40, ground), (.30, 2.10, -.45), black, .01, 2), K.box('mill_post', (-.30, 1.50, -.4498), (.25, 1.58, .55), black, .01, 2),
              K.box('bag_a', (.40, 1.35, ground), (.80, 1.75, -.40), K.material('slate_bag', (.30, .10, .12), .9), .05, 3), K.box('bag_b', (.36, .95, ground), (.62, 1.20, -.58), K.material('slate_bag_white', (.70, .70, .72), .6), .04, 3)]
    X, Y0, Y1 = -2.2, -2.6, 2.4
    parts += [K.box('floor', (X-.1, Y0-.1, ground-.08), (2.6, Y1+.1, ground-.0002), dark), K.box('ceiling', (X-.1, Y0-.1, h), (2.6, Y1+.1, h+.08), wall), K.box('side_l', (X-.1, Y0, ground), (X, Y1, h), wall), K.box('side_a', (X, Y0-.1, ground), (2.5, Y0, h), wall), K.box('side_b', (X, Y1+.0002, ground), (2.5, Y1+.1, h), wall),
              K.box('side_r', (2.4, Y0, ground), (2.5, S-.0002, h), wall)]
    return parts+lamps([(.75, .35)], h)


@K.model
def snack_box(base=(.135, .087), rim=(.150, .102), height=.155, wall=.0022, fill=.065):
    """Tall clear box without its lid, half as wide as long, yellow curls in it (one piece with it). Length along x, on z = 0."""
    clear, curl = K.material('slate_clear_box', (.90, .92, .92), .06, clear=.94), K.material('slate_curl', (.95, .66, .05), .7)
    r = lambda z, a, b, q: [(x, y, z) for x, y in K.rounded_rect((-a/2, -b/2), (a/2, b/2), q, 6)]
    at = lambda z: tuple(p+(q-p)*z/height for p, q in zip(base, rim))
    rows = [r(0, base[0]-.006, base[1]-.006, .014), r(.003, *base, .016), r(.05, *at(.05), .017), r(.10, *at(.10), .018), r(height-.001, *rim, .019), r(height, rim[0]-.001, rim[1]-.001, .019)]
    inner = [r(height, rim[0]-2*wall+.001, rim[1]-2*wall+.001, .017), r(height-.001, rim[0]-2*wall, rim[1]-2*wall, .017), r(.05, at(.05)[0]-2*wall, at(.05)[1]-2*wall, .015), r(.0045, base[0]-2*wall, base[1]-2*wall, .014)]
    parts = [K.loft('box', rows+inner, clear)]
    g = np.random.default_rng(4)
    x1, y1 = base[0]/2-.0215, base[1]/2-.0215
    k = 0
    for z, n in ((.0130, 9), (.0270, 9), (.0410, 9), (fill-.010, 8)):
        cells = [(x, y) for x in np.linspace(-x1, x1, 3) for y in np.linspace(-y1, y1, 3)]
        for x, y in [cells[i] for i in g.permutation(9)[:n]]:
            a0, sweep, R = g.uniform(0, 6.28), g.uniform(3.4, 4.6), .0120
            line = [(R*cos(a0+t), R*sin(a0+t), .0025*sin(2*t)) for t in np.linspace(0, sweep, 9)]
            parts.append(K.move(K.sweep(f'curl_{k}', line, K.circle(.0062, 7), curl, (0, 0, 1)), (x+g.uniform(-.0015, .0015), y+g.uniform(-.0015, .0015), z+g.uniform(-.0015, .0015)), (g.uniform(-14, 14), g.uniform(-14, 14), 0)))
            k += 1
    return parts


@K.model
def pop_lid(size=(.164, .108), plug=(.132, .084), deep=.022, knob=.0245, top=.0455):
    """White lid of the clear box: a plug with a dark seal, over it a plate with a raised border and in a flat well the round button by which it is held. Length along x; z = 0 is the plug's underside, on which it lies on a table."""
    white, seal = K.material('slate_lid_white', (.88, .88, .87), .32), K.material('slate_seal', (.33, .33, .34), .5)
    r = lambda z, a, b, q: [(x, y, z) for x, y in K.rounded_rect((-a/2, -b/2), (a/2, b/2), q, 8)]
    a, b = size
    z = deep
    lid = K.loft('lid', [r(z, a-.004, b-.004, .020), r(z+.0015, a, b, .022), r(z+.0085, a, b, .022), r(z+.0105, a-.003, b-.003, .021), r(z+.0110, a-.016, b-.016, .017), r(z+.0100, a-.018, b-.018, .016), r(z+.0055, a-.022, b-.022, .014)], white)
    foot = K.loft('plug', [r(0, plug[0]-.004, plug[1]-.004, .014), r(.0015, *plug, .015), r(z+.001, *plug, .015)], white)
    ring = K.loft('seal', [r(.0070, plug[0]+.0002, plug[1]+.0002, .015), r(.0074, plug[0]+.0040, plug[1]+.0040, .017), r(.0126, plug[0]+.0040, plug[1]+.0040, .017), r(.0130, plug[0]+.0002, plug[1]+.0002, .015)], seal)
    q = knob
    rows = [(0, z+.004), (q, z+.004), (q, z+.0070), (q, z+.0100), (q, z+.0130), (q, z+.0160), (q, z+.0180), (q, top-.0035), (q-.0004, top-.0015), (q-.0018, top), (q-.0090, top+.0002), (0, top+.0002)]
    return [K.join(K.join(lid, foot), K.revolve('button', rows, white, 56)), ring]


@K.model
def blue_tea_box(size=(.136, .072, .083)):
    """Tea bags: a light blue carton with a white band."""
    a, b, c = size
    blue, white, ink = K.material('slate_tea_blue', (.38, .56, .78), .55), K.material('slate_tea_white', (.82, .84, .84), .55), K.material('slate_tea_ink', (.16, .22, .40), .55)
    box = K.box('tea', (-a/2, -b/2, 0), (a/2, b/2, c), blue, .0008, 1)
    K.paint(box, white, lambda f, n: n.z > .9)
    marks = [m for s in (1, -1) for m in (K.box('band', (-a/2+.006, min(s*b/2, s*(b/2+.0003)), .012), (a/2-.006, max(s*b/2, s*(b/2+.0003)), .036), white), K.box('name', (-a/2+.012, min(s*(b/2+.0004), s*(b/2+.0006)), .050), (-.008, max(s*(b/2+.0004), s*(b/2+.0006)), .066), white), K.box('line', (-a/2+.018, min(s*(b/2+.0007), s*(b/2+.0009)), .055), (-.014, max(s*(b/2+.0007), s*(b/2+.0009)), .061), ink))]
    return [box]+marks


@K.model
def silver_tin(r=.046, height=.072):
    """Round shiny tin with a domed lid and a waist."""
    m = K.material('slate_tin', (.74, .73, .70), .14, .95)
    return [K.revolve('tin', [(0, 0), (r-.004, 0), (r, .004), (r+.001, .030), (r-.003, .038), (r-.008, .042), (r-.007, .046), (r-.004, .050), (r-.004, .058), (r-.010, .066), (r-.024, height), (0, height+.002)], m, 48)]


@K.model
def slate_yellow_cloth():
    """A folded yellow-green towel: three layers, one fixed piece."""
    m = K.material('slate_cloth_yellow', (.62, .72, .10), .95)
    r = lambda z, a, b, q, dx=0: [(x+dx, y, z) for x, y in K.rounded_rect((-a/2, -b/2), (a/2, b/2), q, 6)]
    return [K.loft('towel', [r(0, .185, .185, .012), r(.004, .195, .192, .014), r(.012, .193, .190, .014), r(.013, .186, .186, .013), r(.014, .190, .180, .013, .002), r(.022, .188, .180, .013, .002), r(.026, .172, .168, .012, .002)], m)]


@K.model
def spoon_jar():
    """Old glass jar with a few large spoons in it and a white tissue box behind it (+x); fixed."""
    glass, steel, white, grey = K.material('slate_jar_glass', (.62, .68, .64), .08, clear=.85), K.material('slate_steel', (.62, .62, .62), .25, .9), K.material('slate_plastic', (.86, .87, .86), .35), K.material('slate_tissue_box', (.52, .56, .54), .7)
    out = [(0, 0), (.044, 0), (.048, .004), (.048, .080), (.038, .100), (.036, .112), (.038, .116)]
    jar = K.revolve('jar', out+[(.0355, .116), (.0335, .110), (.0355, .099), (.0455, .078), (.0455, .008), (0, .008)], glass, 36)
    parts = [jar]
    for i, (dx, dy, tx, ty) in enumerate(((-.014, .008, -9, 14), (.012, .010, 6, 16), (.004, -.012, -14, -10))):
        s = K.sweep(f'spoon_{i}', [(0, 0, 0), (0, 0, .07), (0, 0, .150)], K.rounded_rect((-.004, -.0015), (.004, .0015), .001, 2), steel, (0, 1, 0))
        bowl = K.loft(f'spoon_bowl_{i}', [[(w*cos(t), .0045*sin(t), z) for t in np.linspace(0, 2*pi, 16, endpoint=False)] for z, w in ((.146, .004), (.160, .015), (.180, .020), (.198, .014), (.204, .004))], steel)
        parts.append(K.move(K.join(s, bowl), (dx, dy, .0105), (tx, ty, 0)))
    t = K.box('tissues', (-.005, .118, 0), (.115, .238, .098), grey, .002, 1)
    puff = K.loft('puff', [[(a*cos(t)*(1+.2*cos(3*t)), b*sin(t)+.178, z) for t in np.linspace(0, 2*pi, 24, endpoint=False)] for z, a, b in ((.0982, .030, .010), (.120, .036, .016), (.150, .022, .020), (.165, .006, .006))], white)
    return parts+[t, K.move(puff, (.050, 0, 0))]


@K.model
def tall_glass_lid(r=.1020, band=.030, knob=.0270, top=.0825):
    """Lid of a pot: a tall steel band with two fields of drain holes (painted), a flat glass dome in it, a round black knob. It stands on its band on z = 0."""
    glass, steel, black, hole = K.material('slate_glass_clear', (.93, .95, .94), .05, clear=.95), K.material('slate_band', (.46, .45, .43), .28, .9), K.material('slate_knob', (.025, .025, .028), .45), K.material('slate_hole', (.80, .70, .50), .7)
    ring = K.revolve('band', [(r-.0045, .0004), (r-.0040, 0), (r-.0034, 0), (r-.0030, .0004), (r-.0022, band-.006), (r, band-.0045), (r, band-.0010), (r-.0010, band), (r-.0085, band+.0002), (r-.0088, band-.0012), (r-.0052, band-.0040), (r-.0052, .010)], steel, 64)
    dome = [(q, band+.0004+.0165*(1-(q/(r-.0070))**2)) for q in np.linspace(r-.0070, .0080, 9)]
    cup = K.revolve('dome', [(0, dome[-1][1])]+dome[::-1]+[(q, z-.0035) for q, z in dome[1:]]+[(0, dome[-1][1]-.0035)], glass, 64)
    z = dome[-1][1]
    grip = K.revolve('grip', [(0, z+.0003), (.0170, z+.0003), (.0160, z+.0030), (.0150, z+.0050), (knob-.004, z+.0075), (knob-.0012, z+.0095)]+[(knob, a) for a in np.linspace(z+.0125, top-.0040, 5)]+[(knob-.0012, top-.0012), (knob-.0040, top), (knob-.0080, top-.0016), (0, top-.0022)], black, 48)
    vent = K.move(K.revolve('vent', [(.0022, .0003), (.0052, .0003), (.0052, .0022), (.0022, .0022)], steel, 20), (.044, .038, band+.0004+.0165*(1-(.058/(r-.0070))**2)+.0006))
    dots = []
    for k, side in enumerate((0, 180)):
        for i in range(6):
            for j in range(3):
                a = side+(i-2.5)*4.2+(j % 2)*2.1
                dots.append(K.move(K.cylinder(f'dot_{k}{i}{j}', .0016, .0003, hole, 10), rot=(0, 90, 0)) if False else K.move(K.box(f'dot_{k}{i}{j}', (r-.0026, -.0016, .0075+.0052*j), (r-.0021, .0016, .0107+.0052*j), hole), rot=(0, 0, a)))
    return [K.join(K.join(ring, cup), grip), vent]+dots


@K.model
def cheese_packet(size=(.098, .060, .013)):
    """Small soft pouch, white with small print and blue ends."""
    a, b, c = size
    white, blue, ink, sky = K.material('slate_pack_white', (.80, .82, .84), .35), K.material('slate_pack_blue', (.05, .09, .45), .35), K.material('slate_pack_ink', (.38, .42, .52), .5), K.material('slate_pack_sky', (.35, .58, .78), .35)
    rows = []
    for x, h, w in ((-a/2, .0008, b/2), (-a/2+.006, .0010, b/2), (-a/2+.010, .0030, b/2-.001), (-a/2+.024, c/2, b/2-.004), (0, c/2, b/2-.005), (a/2-.024, c/2, b/2-.004), (a/2-.010, .0030, b/2-.001), (a/2-.006, .0010, b/2), (a/2, .0008, b/2)):
        rows.append([(x, w*cos(t)*(abs(cos(t))**-.35 if abs(cos(t)) > .05 else 1)*.999, c/2+h*sin(t)) for t in np.linspace(0, 2*pi, 20, endpoint=False)])
    p = K.loft('pouch', rows, white)
    K.paint(p, blue, lambda f, n: abs(f.x) > a/2-.009)
    K.paint(p, sky, lambda f, n: n.z > 0 and abs(f.x) < a/2-.024 and f.y > b/2-.022)
    return [p]+[K.box(f'print_{i}', (-.020+.0002*i, -.020+.0045*i, c-.0001), (.022-.004*(i % 3), -.0183+.0045*i, c+.0002), ink) for i in range(6)]


@K.model
def cutlery_sleeve(size=(.164, .044)):
    """White plastic cutlery in a thin clear sleeve, one stiff flat piece."""
    a, b = size
    film, white = K.material('slate_film', (.88, .90, .92), .15, clear=.70), K.material('slate_cutlery', (.90, .90, .89), .35)
    r = lambda z, d: [(x, y, z) for x, y in K.rounded_rect((-a/2+d, -b/2+d), (a/2-d, b/2-d), .003, 3)]
    spoon = [(-a/2+.012, .0035), (-a/2+.03, .0042), (.02, .0040), (.035, .0065), (.050, .0105), (.060, .0110), (.069, .0070), (.073, .0020)]
    def flat(n, prof, y, s):
        pts = [(s*x, y+w) for x, w in prof]+[(s*x, y-w) for x, w in prof[::-1]]
        return K.extrude(n, pts if s > 0 else pts[::-1], .0012, .0036, white)
    return [K.loft('film', [r(0, .0006), r(.0004, 0), r(.0046, 0), r(.0050, .0006)], film), flat('spoon', spoon, -.0095, 1), flat('fork', spoon, .0100, -1)]


@K.model
def dessert_cup(r=.0365, foot=.0290, height=.078):
    """Blue paper tub of dessert, its foil lid peeled half back."""
    blue, dark, foil, red = K.material('slate_tub_blue', (.05, .22, .36), .5), K.material('slate_tub_dark', (.03, .10, .18), .5), K.material('slate_foil', (.74, .74, .76), .25, .7), K.material('slate_tub_red', (.45, .10, .12), .5)
    tub = K.revolve('tub', [(0, .003), (foot-.003, .003), (foot-.002, 0), (foot, .0004)]+[(foot+(r-.002-foot)*z/height, z) for z in np.linspace(.012, height-.006, 7)]+[(r, height-.0055), (r+.0010, height-.0030), (r, height-.0010), (r-.0025, height), (0, height)], blue, 48)
    K.paint(tub, foil, lambda f, n: f.z > height-.0052)
    K.paint(tub, dark, lambda f, n: .012 < f.z < .036 and f.x < -.004)
    K.paint(tub, foil, lambda f, n: .040 < f.z < .062 and f.x > .008)
    flap = K.loft('flap', [[(x+dx, y, z+dz) for x, dx, dz in ((0, 0, 0), (0, .0009, .0004))for y in ((-w, w) if dx == 0 else (w, -w))] for z, w, x in ((height+.0002, .020, .012), (height+.018, .026, .014), (height+.034, .021, .022), (height+.044, .010, .034))], foil)
    marks = [K.move(K.box(f'mark_{i}', (.004*i-.022, -.0040, height+.0002), (.004*i-.0195, .0045, height+.0006), red), rot=(0, 0, 25*i)) for i in range(5)]
    return [K.join(tub, flap)]+marks


@K.model
def pink_case(size=(.120, .090, .013)):
    """Flat pink case with a dark window on top."""
    a, b, c = size
    pink, dark = K.material('slate_case_pink', (.78, .50, .44), .55), K.material('slate_case_dark', (.045, .035, .035), .5)
    r = lambda z, d, q: [(x, y, z) for x, y in K.rounded_rect((-a/2+d, -b/2+d), (a/2-d, b/2-d), q, 6)]
    return [K.loft('case', [r(0, .0015, .009), r(.0015, 0, .010), r(c-.0015, 0, .010), r(c, .0015, .009)], pink), K.extrude('window', K.rounded_rect((-.030, -.024), (.034, .026), .004, 4), c+.0002, c+.0008, dark)]


@K.model
def birch_dining_room(ground=-.735, h=1.62):
    """Light birch dining table, four chairs, and on its far half a water boiler, a mug, a snack bag and paper towels that stay there; white walls with a door, a brown couch, a stove with a yellow towel. z = 0 is the
    table's top; it reaches from x = .225 to 1.80 and from y = -.375 to .360. Measured in IPRL+2fe9715d+2023-08-21-17h-16m-44s from both room cameras (edges within 3 cm, chairs within 5). Guessed: the walls' distance, the table's far end."""
    from models.room import lamps
    birch, edge, oak = K.material('slate_birch', rough=.38, image=_speckle(K.TEX/'slate_birch.png', (203, 168, 112), (30, 20, 8), .020, 8)), K.material('slate_birch_edge', (.62, .42, .24), .45), K.material('slate_chair_wood', (.66, .45, .25), .45)
    wall, white, floor, brown = K.material('slate_cream', (.72, .68, .60), .9), K.material('slate_door', (.80, .79, .74), .5), K.material('slate_boards', (.30, .19, .12), .5), K.material('slate_couch', (.27, .17, .10), .6)
    black, steel, plastic, foil, print_ = K.material('slate_black', (.02, .02, .022), .3), K.material('slate_steel', (.62, .62, .62), .25, .9), K.material('slate_plastic', (.86, .87, .86), .35), K.material('slate_snack', (.60, .46, .22), .25, .5), K.material('slate_snack_dark', (.16, .05, .03), .4)
    x0, x1, y0, y1 = .225, 1.800, -.375, .360
    top = K.extrude('top', K.rounded_rect((x0+.004, y0+.004), (x1-.004, y1-.004), .030, 6), -.030, 0, birch)
    parts = [K.box_uv(top, .9), K.cut(K.extrude('rim', K.rounded_rect((x0, y0), (x1, y1), .034, 6), -.031, -.0006, edge), K.extrude('in', K.rounded_rect((x0+.0042, y0+.0042), (x1-.0042, y1-.0042), .030, 6), -.05, .02, edge))]
    parts += [K.box(f'leg_{i}', (x-.03, y-.03, ground), (x+.03, y+.03, -.0312), oak, .004, 1) for i, (x, y) in enumerate(((x0+.09, y0+.08), (x1-.09, y0+.08), (x0+.09, y1-.08), (x1-.09, y1-.08)))]
    for i, (x, y, t) in enumerate(((.690, -.480, 180), (1.270, -.480, 180), (.770, .470, 0), (1.330, .470, 0))):
        parts += _slats(f'chair_{i}', x, y, t, oak, ground, .85)
    at = lambda ob, x, y, z=.0002, t=0: parts.append(K.move(ob, (x, y, z), (0, 0, t)))
    # what stands on the far half
    oval = lambda z, a, b: [(x, y, z) for x, y in K.oval(0, 0, a, b, b, 2.4, 36)]
    at(K.loft('boiler', [oval(0, .098, .098), oval(.006, .104, .102), oval(.20, .112, .108), oval(.235, .112, .108), oval(.262, .085, .085), oval(.268, .05, .05)], plastic), 1.330, -.200)
    at(K.box('boiler_front', (-.030, .1062, .060), (.030, .1120, .130), black, .004, 1), 1.330, -.200, 0)
    mug = K.revolve('mug', [(0, 0), (.036, 0), (.040, .004), (.042, .085), (.0395, .085), (.0372, .008), (0, .008)], plastic, 36)
    at(K.join(mug, K.sweep('ear', K.smooth([(.040, 0, .068), (.064, 0, .062), (.066, 0, .034), (.039, 0, .022)], 5), K.rounded_rect((-.005, -.003), (.005, .003), .002, 2), plastic, (0, 1, 0))), 1.120, -.170, t=30)
    bag = K.loft('snacks', [[(x+dx, y, z) for x, y in K.rounded_rect((-a, -b), (a, b), .02, 5)] for z, a, b, dx in ((0, .125, .105, 0), (.006, .135, .112, 0), (.030, .120, .100, .005), (.048, .085, .080, .012), (.056, .060, .050, .015))], foil)
    K.paint(bag, print_, lambda f, n: f.x < -.01 and n.z > .2)
    at(bag, 1.000, .125, t=25)
    at(K.revolve('towels', [(.020, .012), (.062, .012), (.062, .290), (.020, .290)], K.material('slate_paper', (.90, .88, .82), .9), 40), 1.300, .110); at(K.revolve('towel_stand', [(0, 0), (.078, 0), (.078, .008), (.007, .0085), (.007, .310), (0, .312)], steel, 32), 1.300, .110)
    # walls and what is before them
    N, S, E = 1.750, -1.950, 2.500
    parts += [K.box('wall_n', (-1.9, N, ground), (E, N+.1, h), wall), K.box('wall_s', (-1.9, S-.1, ground), (E, S, h), wall), K.box('wall_e', (E, S-.1, ground), (E+.1, N+.1, h), wall), K.box('wall_w', (-2.0, S-.1, ground), (-1.9002, N+.1, h), wall)]
    parts += [K.box('door_n', (.52, N-.030, ground), (1.12, N-.0002, 1.25), white, .003, 1), K.box('door_s', (1.15, S+.0002, ground), (1.80, S+.030, 1.25), white, .003, 1), K.box('gap_s', (.62, S+.0002, ground), (.98, S+.006, 1.20), K.material('slate_hall', (.10, .12, .13), .8)),
              K.move(K.uv_sphere('knob_s', .025, black, 16, 10) if hasattr(K, 'uv_sphere') else K.revolve('knob_s', [(0, -.02), (.018, -.012), (.024, 0), (.018, .012), (0, .02)], steel, 20), (1.22, S+.060, .15)), K.move(K.revolve('knob_n', [(0, -.02), (.018, -.012), (.024, 0), (.018, .012), (0, .02)], steel, 20), (1.05, N-.060, .15))]
    parts += [K.box('couch', (-.85, S+.0302, ground), (.52, S+.75, -.30), brown, .04, 3), K.box('couch_back', (-.85, S+.0302, -.2998), (.52, S+.25, .12), brown, .05, 3), K.box('couch_arm', (.5202, S+.0302, ground), (.64, S+.75, -.10), brown, .04, 3)]
    parts += [K.box('stove', (-.22, N-.66, ground), (.40, N-.0004, .10), black, .004, 1), K.box('stove_top', (-.23, N-.67, .1002), (.41, N-.0004, .125), steel, .003, 1), K.box('oven_glass', (-.17, N-.6640, -.50), (.35, N-.6604, -.06), K.material('slate_ovenglass', (.05, .05, .055), .1)), K.box('oven_bar', (-.17, N-.720, -.010), (.35, N-.700, .010), steel, .004, 1),
              K.box('yellow_towel', (.08, N-.735, -.30), (.24, N-.7204, .020), K.material('slate_towel_y', (.78, .66, .20), .95), .003, 1), K.box('drawers', (.4102, N-.62, ground), (.51, N-.0312, .10), oak, .003, 1)]
    post = K.revolve('stand_post', [(0, ground+.0002), (.16, ground+.0002), (.16, ground+.03), (.020, ground+.05), (.018, 1.10), (0, 1.11)], K.material('slate_dark_wood', (.10, .045, .03), .4), 20)
    parts.append(K.move(post, (1.42, N-.30, 0)))
    parts += [K.box('floor', (-2.0, S-.1, ground-.08), (E+.1, N+.1, ground-.0002), floor), K.box('ceiling', (-2.0, S-.1, h+.0002), (E+.1, N+.1, h+.08), wall)]
    return K.cut_up(parts)+lamps([(.70, .55), (.70, -1.0)], h)
