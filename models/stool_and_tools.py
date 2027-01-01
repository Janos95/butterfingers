"""Stool and tools."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K
from models.kit import model

PEG_AT, PEG, PEG_TALL, HOLE = .120, .0036, .011, .0045    # stool: pegs' distance from the middle, radius and height above the seat's inner floor; radius of the bars' lower holes
FLOOR, TUBE = .0035, .010                                 # seat's thickness; radius of the leg tubes


@model
def stool_assembly_table(size=(1.6, 1.0), height=.74, rgb=(.60, .59, .57)):
    """Plain grey desk top. Origin on its top, in the middle."""
    w, d = size
    top = K.extrude('desk_top', K.subdivide([(-w/2, -d/2), (w/2, -d/2), (w/2, d/2), (-w/2, d/2)], .10), -.025, 0, K.material('assembly_desk', rgb, .5))
    leg = K.material('assembly_desk_leg', (.25, .25, .26), .5)
    return [top]+[K.box(f'desk_leg_{i}', (x-.03, y-.03, -height), (x+.03, y+.03, -.0252), leg, .003, 2) for i, (x, y) in enumerate(((s*(w/2-.05), t*(d/2-.05)) for s in (-1, 1) for t in (-1, 1)))]


@model
def small_stool_seat():
    """Seat of a small round stool (IKEA MARIUS, 32 cm), upside down: a shallow dish with eight finger holes, each with a collar, and four hollow pegs at 0, 90, 180 and 270 degrees. Origin: middle, on the table."""
    white, z = K.material('assembly_seat', (.91, .90, .86), .42), FLOOR
    prof = [(0, 0), (.040, 0), (.080, 0), (.110, 0), (.132, 0), (.144, .0005), (.153, .0018), (.1590, .0046), (.1600, .0065), (.1590, .0075), (.1572, .0072), (.1510, .0048), (.142, .0038), (.131, z), (.110, z), (.080, z), (.040, z), (0, z)]
    seat = K.revolve('seat', prof, white, 96)
    for k in range(8):
        a = radians(24.5+45*(k//2)*2) if k % 2 == 0 else radians(65.5+45*(k//2)*2)
        c = (.085*cos(a), .085*sin(a), 0)
        collar = K.revolve('collar', [(.0135, .0012), (.0205, .0012), (.0205, z+.0040), (.0195, z+.0050), (.0160, z+.0050), (.0145, z+.0038), (.0145, .0015)], white, 32)
        K.join(seat, K.move(collar, c))
        K.cut(seat, K.move(K.revolve('through', [(0, -.01), (.0146, -.01), (.0146, .02), (0, .02)], white, 32), c))
    w = PEG*1.012                                         # twelve sides, as wide as the round one in the mean: few points, few contacts
    for k in range(4):
        a = radians(90*k)
        peg = K.revolve('peg', [(0, .001), (w, .001), (w, z+PEG_TALL-.0006), (w-.0006, z+PEG_TALL), (.0016, z+PEG_TALL), (.0016, z+.002), (0, z+.002)], white, 12)
        K.join(seat, K.move(peg, (PEG_AT*cos(a), PEG_AT*sin(a), 0)))
    label = K.box('label', (-.030, -.128, z-.0004), (.022, -.112, z+.0002), K.material('assembly_label', (.97, .97, .97), .5))
    return [K.join(seat, label)]


def _bar(name, upper, mat, dark):
    """One tube bent to a U that stands with its legs up: along x, its underside at z = 0; flat in the middle, where the other one crosses it, upper or lower half. Holes 120 mm from the middle: 9 mm from below, 5.4 mm through the top."""
    R, bend, splay, top = TUBE, .045, radians(84.5), .432  # legs lean out by 5.5 degrees; height of the feet
    line = [(x, 0.) for x in np.r_[0, .008, .016, .024, .032, .040, .050:.1201:.010, .130, .140]]
    x0 = .1435
    for a in np.linspace(0, splay, 9)[1:]:
        line.append((x0-.0035+bend*sin(a), bend*(1-cos(a))))
    d = np.array([cos(splay), sin(splay)])
    end = np.array(line[-1])
    n = 12
    far = (top-R-end[1])/d[1]
    line += [tuple(end+d*far*k/n) for k in range(1, n+1)]
    line = [(-x, z) for x, z in line[:0:-1]]+line
    P = np.array(line)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    loops = []
    for (x, z), (tx, tz) in zip(P, T):
        s = float(np.clip((abs(x)-.014)/.032, 0, 1)) if z < 1e-6 else 1.
        s = s*s*(3-2*s)                                   # 0: flattened, 1: round
        h, w = .0049+(R-.0049)*s, .0125+(R-.0125)*s       # half height, half width
        mid = R+(1-s)*(R/2 if upper else -R/2)
        nx, nz = -tz, tx                                  # the section's upward direction
        loops.append([(x+nx*h*sin(a), w*cos(a), z+mid*1.+nz*h*sin(a)) for a in np.arange(16)*pi/8-pi/2])
    bar = K.loft(name, loops, mat)
    for s in (-1, 1):
        K.cut(bar, K.move(K.revolve('hole', [(0, -.01), (HOLE*1.012, -.01), (HOLE*1.012, .0135), (.0027, .0142), (.0027, .03), (0, .03)], mat, 12), (s*PEG_AT, 0, 0)))
    return bar


@model
def stool_legs():
    """Both leg tubes of the stool, upside down, crossed and held by one bolt in the middle. Origin: on the axis of the bolt, underside of the tubes. The first (`legs`) lies along x with its flat on top, the second
    (`second`, joint angle 0) along y. Both turn about the bolt."""
    white, steel = K.material('assembly_tube', (.93, .93, .92), .22), K.material('assembly_bolt', (.62, .62, .62), .3, .9)
    a, b = _bar('legs', True, white, None), _bar('second', False, white, None)
    head = K.revolve('head', [(0, .0195), (.0075, .0195), (.0075, .0212), (.0062, .0226), (.0040, .0232), (.0026, .0232), (.0022, .0218), (0, .0218)], steel, 24)
    K.join(a, head)
    K.move(b, rot=(0, 0, 90))
    return [a, b], dict(second=dict(joint='hinge', axis=[0., 0., 1.], limits=[radians(-30), radians(30)], q0=0.))


@model
def steel_rice_cooker():
    """Large black electric pot, 30 cm wide, steel body and black lid. Origin: middle, on the table. Only seen."""
    steel, black = K.material('assembly_steel', (.45, .44, .44), .35, .8), K.material('assembly_black', (.02, .02, .025), .25)
    return [K.revolve('pot', [(0, 0), (.138, 0), (.142, .006), (.142, .150), (0, .150)], steel, 64), K.revolve('lid', [(0, .1502), (.153, .1502), (.158, .160), (.156, .190), (.140, .215), (.095, .232), (.04, .238), (0, .238)], black, 64),
            K.box('panel', (-.055, -.160, .085), (.055, -.128, .148), black, .006, 3)]


NECK, TIP = .0048, .0032                                  # whiteboard marker: radius of its neck and of the felt


@model
def capped_board_marker():
    """Fat whiteboard marker without its cap, standing on its flat end: barrel 17 mm thick and 91 high, dome to 97, neck 9.6 mm thick to 112, felt tip to 115. Origin: middle of its foot."""
    white, green, felt = K.material('assembly_barrel', (.90, .91, .92), .35), K.material('assembly_label_green', (.02, .16, .10), .45), K.material('assembly_felt', (.02, .05, .05), .9)
    r = .0085
    dome = [(NECK+(r-NECK)*cos(a), .091+.006*sin(a)) for a in np.radians([0, 25, 45, 65, 90])]
    body = K.revolve('body', [(0, 0), (r-.0008, 0), (r, .0008), (r, .024), (r, .048), (r, .072), *dome, (NECK, .1115), (NECK-.0005, .1120), (0, .1120)], white, 24)
    tip = K.revolve('tip', [(0, .1110), (TIP, .1110), (TIP, .1140), (TIP-.0008, .1150), (0, .1150)], felt, 12)
    arc = lambda q, a, b: [(q*cos(radians(k)), q*sin(radians(k))) for k in np.linspace(a, b, 19)]
    label = lambda a, b, lo, hi, m, up=.00006: K.extrude('label', arc(r+up, a, b)+arc(r-.0005, b, a), lo, hi, m)
    for x in (tip, label(-95, 95, .021, .083, green), label(-60, 5, .046, .080, white, .0001), label(-160, -125, .024, .080, green)):
        K.join(body, x)
    return [body]


@model
def board_cap(mouth=.0077, bore=.0051, long=.028):
    """Its green cap, 28 mm: a sleeve that is open at both ends and in it a tube, closed on top, that takes the neck with .3 mm of play (guess); a cone leads from the mouth into it. Origin: middle of the mouth, which is down."""
    green, r, q = K.material('assembly_cap_green', (.01, .30, .10), .35), .0088, .0083
    side = [(q+(r-q)*z/long, z) for z in (.0004, .008, .015, .022, long-.0003)]
    prof = [(0, .0215), (bore-.0006, .0215), (bore, .0209), (bore, .0085), (bore+.0005, .0074), (mouth-.0004, .0020), (mouth, 0), (q-.0003, 0), *side, (r-.0002, long), (r-.0010, long), (r-.0012, long-.0006),
            (r-.0014, .0160), (bore+.0012, .0160), (bore+.0009, .0245), (bore+.0003, .0250), (0, .0250)]
    return [K.revolve('cap', prof, green, 24)]


@model
def thick_crayon(length=.105, r=.0042, rgb=(.10, .45, .06)):
    """Thick crayon, lying along x. Origin: under its middle, on the table."""
    p = K.revolve('pencil', [(0, -length/2), (r, -length/2), (r, length/2-.014), (.0015, length/2), (0, length/2)], K.material('thick_crayon', rgb, .4), 16)
    K.move(p, rot=(0, 90, 0))
    return [K.move(p, (0, 0, r))]


@model
def white_card(size=(.090, .062), t=.0006, rgb=(.93, .93, .92)):
    """A white card. Origin: under its middle."""
    return [K.box('card', (-size[0]/2, -size[1]/2, 0), (size[0]/2, size[1]/2, t), K.material('white_card', rgb, .7))]


@model
def rubber():
    """The pencil's white rubber, 10 mm long, on its side along x. Origin: on the table."""
    r = K.revolve('rubber', [(0, -.005), (.0021, -.005), (.0024, -.0047), (.0024, .0047), (.0021, .005), (0, .005)], K.material('rubber', (.92, .92, .90), .7), 20)
    K.move(r, rot=(0, 90, 0))
    return [K.move(r, (0, 0, .0024))]


TOWER = dict(rear=-.2175, front=.2175, side=.175, top=.169, bezel=.190, rail=.1669, ledge=.1580, tabs=(-.130, -.045, .045, .130))
COVER = dict(x0=-.2170, x1=.1893, side=.1748, t=.0014, deep=.0090, wall=.1620, back=-.2023, grip=(-.150, .020))


@model
def black_tower():
    """Black computer tower lying on its right side with its left side open (HP, 435 x 350 x 169 mm). Origin: middle of the side it lies on; x to the front, y to its top edge.
    Behind the front there is a ledge, and in the front's back wall four slots for the tabs of the side cover; the cover's other three edges go down inside the frame."""
    T = TOWER
    black, steel, dark = K.material('assembly_tower_black', (.022, .022, .025), .45), K.material('assembly_tower_steel', (.62, .63, .64), .4, .6), K.material('assembly_tower_inside', (.05, .055, .06), .7)
    r, f, s, h = T['rear'], T['front'], T['side'], T['rail']
    front = K.box('front', (T['bezel'], -s, 0), (f, s, T['top']), black)
    for y in T['tabs']:
        K.cut(front, K.box('slot', (T['bezel']-.005, y-.013, .1583), (T['bezel']+.012, y+.013, .1624), black))
    parts = [front, K.box('floor', (r, -s, 0), (T['bezel']-.0002, s, .006), black)]
    for i, y in enumerate((-s, s-.012)):
        parts += [K.box(f'side_{i}', (r, y, .0062), (T['bezel']-.0002, y+.012, h-.0012), black), K.box(f'rim_{i}', (r, y, h-.0011), (T['bezel']-.0002, y+.012, h), steel)]
    back = K.box('back_wall', (r, -s+.0122, .0062), (r+.0145, s-.0122, h), steel)
    for i in range(7):
        y = -.135+.045*i
        K.cut(back, K.extrude('notch', K.rounded_rect((r+.004, y-.009), (r+.0105, y+.009), .003, 4), h-.004, h+.01, steel))
    parts += [back, K.box('ledge', (T['bezel']-.018, -s+.0122, .120), (T['bezel']-.0002, s-.0122, T['ledge']), steel),
              K.box('inside', (r+.0147, -s+.0122, .0062), (T['bezel']-.0002, s-.0122, .070), dark), K.box('front_inside', (T['bezel']-.018, -s+.0122, .0702), (T['bezel']-.0002, s-.0122, .1198), dark)]
    return parts


@model
def tower_cover():
    """Side cover of the tower: a black steel sheet, 406 x 350 mm, edges turned down 9 mm, a sunk handle near the rear edge and four tabs that stick out 8 mm at the front, under the sheet. Same origin as the tower, when it is on."""
    C, T = COVER, TOWER
    black, steel, dark = K.material('assembly_cover_black', (.022, .022, .025), .40), K.material('assembly_tower_steel', (.62, .63, .64), .4, .6), K.material('assembly_handle', (.012, .012, .013), .3)
    z1, z0, s, w = T['top'], T['top']-C['t'], C['side'], C['wall']
    low, t = z0-C['deep'], .0014
    (hx, hy), a, d = C['grip'], .034, .026
    sheet = K.box('cover', (C['x0'], -s, z0), (C['x1'], s, z1), black)
    K.cut(sheet, K.box('hole', (hx-a+.0002, hy-a+.0002, z0-.01), (hx+a-.0002, hy+a-.0002, z1+.01), black))
    x0, x1 = C['back'], T['bezel']-.0030
    sheet = K.group('cover', [sheet, *[K.box('flange', (x0+t+.0002, y, low), (x1-t-.0002, y+t, z0+.0002), black) for y in (-w, w-t)],
                              K.box('back_flange', (x0, -w, low), (x0+t, w, z0+.0002), black), K.box('front_flange', (x1-t, -w, low), (x1, w, z0+.0002), black),
                              *[K.box('tab', (x1-.0002, y-.012, .1600), (T['bezel']+.008, y+.012, .1616), black) for y in T['tabs']]])
    tub = K.box('handle', (hx-a-.0016, hy-a-.0016, z1-d-.0016), (hx+a+.0016, hy+a+.0016, z1+.0008), dark)
    K.cut(tub, K.box('room', (hx-a, hy-a, z1-d), (hx+a, hy+a, z1+.01), dark))
    tub = K.group('handle', [tub, K.box('bar', (hx-.0045, hy-a-.0006, z1-d-.0006), (hx+.0045, hy+a+.0006, z1-.001), dark)])
    return [sheet, tub]


@model
def yellow_tray(size=(.74, .50), wall=.022, high=.055):
    """Yellow wooden tray with a grip hole at each end and a black rubber mat; origin on the mat, in the middle."""
    wood, mat = K.material('assembly_tray', (.66, .56, .27), .6), K.material('assembly_mat', (.03, .032, .034), .9)
    w, d = size[0]/2, size[1]/2
    parts = [K.box('tray_floor', (-w-wall, -d-wall, -.014), (w+wall, d+wall, -.0042), wood), K.box('mat', (-w+.001, -d+.001, -.0040), (w-.001, d-.001, 0), mat)]
    for i, u in enumerate((-1, 1)):
        parts.append(K.box(f'long_{i}', (-w-wall, u*(d+wall/2)-wall/2, -.0040), (w+wall, u*(d+wall/2)+wall/2, high), wood, .003, 2))
        end = K.box(f'end_{i}', (u*(w+wall/2)-wall/2, -d+.0002, -.0040), (u*(w+wall/2)+wall/2, d-.0002, high+.02), wood, .003, 2)
        K.cut(end, K.box('grip', (u*(w+wall/2)-wall, -.09, .025), (u*(w+wall/2)+wall, .09, .052), wood))
        parts.append(end)
    return parts


PRESS = dict(rim=.205, neck=.0305, lug=.0327, lugs=5, wide=44, cap_in=.0332, cap_lug=.0310, cap_wide=20)   # AeroPress: height of the upturned rim, radii; angles of the lugs in degrees


def _ring(name, r0, r1, a0, a1, z0, z1, mat, step=4.):
    """Piece of a ring between two angles in degrees."""
    n = max(1, round((a1-a0)/step))
    t = [radians(a0+(a1-a0)*i/n) for i in range(n+1)]
    return K.extrude(name, [(r1*cos(a), r1*sin(a)) for a in t]+[(r0*cos(a), r0*sin(a)) for a in t[::-1]], z0, z1, mat)


@model
def aeropress():
    """AeroPress coffee maker, upside down on its plunger and full of coffee: grey tube, six-sided flange just below the open end, and round the open end five lugs, each with a stop below its first end. Origin: middle of its foot; the open end is up.
    Lug k begins at 72 k degrees (stop there) and is 44 degrees long."""
    grey, dark, coffee = K.material('assembly_press', (.20, .19, .185), .22), K.material('assembly_plunger', (.12, .115, .11), .25), K.material('assembly_coffee', (.42, .20, .08), .3)
    P, r, L = PRESS, PRESS['rim'], PRESS['lug']
    n, f = P['neck'], r-.014
    tube = K.revolve('tube', [(.0285, .060), (.0335, .060), (.0335, f+.0002), (n, f+.0002), (n, r-.0006), (n-.0006, r), (.0285, r)], grey, 60)
    hexa = K.extrude('flange', [(.0560*cos(pi/3*i+.3), .0560*sin(pi/3*i+.3)) for i in range(6)], f-.0045, f, grey, .001, 1)
    K.cut(hexa, K.revolve('hole', [(0, f-.02), (.0333, f-.02), (.0333, f+.02), (0, f+.02)], grey, 60))
    parts = [tube, hexa]
    for k in range(P['lugs']):
        parts.append(_ring('lug', n-.0004, L, 72*k, 72*k+P['wide'], r-.0042, r-.0016, grey))
        parts.append(_ring('stop', n-.0004, L-.0001, 72*k+.2, 72*k+5, r-.0078, r-.0040, grey, 5.))
    body = K.group('tube', parts)
    return [body, K.revolve('coffee', [(0, .062), (.0284, .062), (.0284, r-.011), (0, r-.011)], coffee, 40),
            K.revolve('plunger', [(0, 0), (.0400, 0), (.0410, .001), (.0410, .005), (.0400, .006), (.0265, .0075), (.0265, .0598), (0, .0598)], dark, 48)]


@model
def press_cap():
    """Black filter cap of the AeroPress, 72 mm wide: a disc with small holes and a skirt with five lugs inside its lower edge, each 20 degrees long; the first lies about angle 0. Origin: middle of the disc's inner face, skirt down."""
    black, hole = K.material('assembly_cap_black', (.025, .025, .027), .42), K.material('assembly_cap_hole', (.20, .19, .17), .6)
    P = PRESS
    i, w = P['cap_in'], .0360
    cap = K.revolve('cap', [(0, 0), (i, 0), (i, -.0084), (w-.0006, -.0084), (w, -.0078), (w, .0014), (w-.0012, .0026), (0, .0026)], black, 60)
    cap = K.group('cap', [cap, *[_ring('lug', P['cap_lug'], i+.0004, 72*k-P['cap_wide']/2, 72*k+P['cap_wide']/2, -.0072, -.0047, black) for k in range(5)]])
    dots = [(x*.0058+(y % 2)*.0029, y*.0050) for x in range(-6, 7) for y in range(-6, 7)]
    dots = [K.move(K.revolve('dot', [(0, .0024), (.0011, .0024), (.0011, .00268), (0, .00268)], hole, 6), (x, y, 0)) for x, y in dots if x*x+y*y < .0270**2]
    return [cap, K.group('holes', dots)]


@model
def steel_rice_cooker():
    """Steel pot of a rice cooker with a black rim, glass-like dark lid and black knob, 29 cm wide. Origin: middle of its foot."""
    steel, black, lid = K.material('assembly_cooker', (.50, .49, .47), .28, .9), K.material('assembly_cooker_black', (.03, .03, .032), .4), K.material('assembly_cooker_lid', (.42, .40, .36), .12)
    return [K.revolve('pot', [(0, .004), (.120, .004), (.130, .012), (.132, .155), (0, .155)], steel, 72), K.revolve('rim', [(.115, .1552), (.140, .1552), (.145, .162), (.143, .172), (.120, .172)], black, 72),
            K.revolve('lid', [(0, .1554), (.1148, .1554), (.1148, .170), (.09, .182), (.05, .192), (0, .196)], lid, 60), K.revolve('knob', [(0, .1962), (.012, .1962), (.012, .205), (.024, .212), (.022, .226), (0, .229)], black, 32)]


@model
def kitchen_top():
    """Grey speckled granite counter with a black glass hob let in, and dark tiles behind. Origin: on the glass, where the coffee maker stands; x to the right, y to the wall."""
    path = K.TEX/'assembly_granite.jpg'
    if not path.exists():
        from PIL import Image
        g = np.random.default_rng(4)
        a = np.array(Image.fromarray((g.random((300, 300))*255).astype(np.uint8)).resize((900, 900), 3), float)/255
        b = np.array(Image.fromarray((g.random((90, 90))*255).astype(np.uint8)).resize((900, 900), 3), float)/255
        v = np.clip(.50+1.1*(a-.5)+.5*(b-.5), .06, .92)
        Image.fromarray((np.stack([v, v*.985, v*.97], 2)*255).astype(np.uint8)).save(path, quality=88)
    stone, glass = K.material('assembly_granite', rough=.3, image=path), K.material('assembly_hob_glass', (.018, .018, .02), .12)
    tile, joint, front = K.material('assembly_dark_tile', (.23, .20, .18), .35), K.material('assembly_joint', (.12, .11, .10), .8), K.material('assembly_cupboard', (.62, .58, .52), .5)
    parts = [K.box_uv(K.box('counter', (-.75, -.27, -.043), (.85, .40, -.003), stone), .45), K.box('hob', (-.115, -.215, -.0028), (.465, .300, 0), glass), K.box('cupboards', (-.75, -.24, -.90), (.85, .40, -.0432), front), K.box('wall', (-.75, .4005, -.90), (.85, .42, .85), joint)]
    for j in range(5):
        for i in range(-1, 8):
            x0, x1 = max(-.748, -.75+.21*i+(j % 2)*.105), min(.848, -.75+.21*(i+1)-.004+(j % 2)*.105)
            if x1-x0 > .02:
                parts.append(K.box(f'tile_{j}{i}', (x0, .394, -.0025+.105*j), (x1, .4003, -.0025+.105*j+.101), tile))
    return parts


TANK = dict(wide=.055, long=.165, high=.115, wall=.002, sill=.063, window=.011, half=.007, at=(-.018, .062))      # ink tank: its size, back wall, windows in it (height of the lower edge, height, half width, middles)
PLATE = dict(t=.010, y=(-.120, .008), z=(.016, .102), hook=.075, tall=.009, stem=.004, half=.006, gap=.0130, lip=.0020, mid=-.0725)     # plate on the printer's side: thickness, extent; hooks: height of the lower edge, height of lip and stem, half width, where the lip begins


@model
def ink_tank():
    """Black outside ink tank of a printer (four colours, refilled by hand, 55 x 165 x 115 mm). Origin: lower edge of the side that faces the printer, in the middle; x away from the printer, y to the back.
    Its back wall has two windows for the hooks on the printer."""
    from PIL import Image, ImageDraw, ImageFont
    T = TANK
    w, h, k, t = T['wide'], T['long']/2, T['high'], T['wall']
    black = K.material('assembly_tank_black', (.022, .022, .024), .38)
    back = K.box('back', (0, -.0473, .054), (t, h-.0122, .088), black)
    for y in T['at']:
        K.cut(back, K.box('window', (-.01, y-T['half'], T['sill']), (.01, y+T['half'], T['sill']+T['window']), black))
    parts = [K.box('body', (.0125, -.0474, 0), (w, h-.0121, k-.0102), black, .002, 2), K.box('front_end', (0, -h, 0), (w, -.0475, k-.0102), black, .003, 3), K.box('rear_end', (0, h-.012, 0), (w, h, k-.0102), black, .003, 3),
             K.box('lid', (0, -h, k-.010), (w, h, k), black, .004, 3), back]
    colours = [('BK', (.10, .10, .11), (.03, .03, .03)), ('Y', (.62, .60, .30), (.92, .80, .02)), ('C', (.22, .45, .58), (.02, .38, .75)), ('M', (.60, .28, .42), (.85, .06, .22))]
    n = (h-.0122+.0473)/4
    for i, (s, pale, full) in enumerate(colours):
        y = -.0473+n*i
        parts += [K.box(f'ink_{s}', (.0080, y+.0004, .003), (.0123, y+n-.0004, k-.0104), K.material(f'assembly_ink_{s}', pale, .25)), K.box(f'plug_{s}', (.0036, y+n/2-.004, .040), (.0078, y+n/2+.004, .049), K.material(f'assembly_plug_{s}', full, .4), .001, 2)]
        path = K.TEX/f'assembly_letter_{s}.png'
        im = Image.new('RGB', (128, 128), tuple(int(255*c) for c in full)); d = ImageDraw.Draw(im)
        d.text((64, 64), s, font=ImageFont.load_default(66 if s == 'BK' else 96), fill=(20, 20, 20) if s == 'Y' else (235, 235, 235), anchor='mm'); im.save(path)
        c = (.028, -.048+.034*i)
        parts.append(K.fit_uv(K.box(f'label_{s}', (c[0]-.0065, c[1]-.0065, k+.0001), (c[0]+.0065, c[1]+.0065, k+.0004), K.material(f'assembly_letter_{s}', rough=.4, image=path)), (c[0]-.0065, c[1]-.0065), (c[0]+.0065, c[1]+.0065)))
    parts.append(K.box('red_plug', (.020, -h-.006, .008), (.028, -h-.0002, .020), K.material('assembly_red_plug', (.85, .16, .05), .4), .001, 2))
    return parts


@model
def open_printer():
    """White ink-jet printer (Canon, 426 x 310 mm) with its scanner taken off, and on its right side the black plate with two hooks for the ink tank. Origin: on the table, at the middle of its right side; x to the right, y to the back."""
    P = PLATE
    white, steel, dark, grey = K.material('assembly_printer_white', (.86, .86, .82), .4), K.material('assembly_printer_steel', (.60, .62, .64), .3, .7), K.material('assembly_printer_dark', (.035, .035, .04), .5), K.material('assembly_printer_grey', (.45, .48, .50), .5)
    black, tube = K.material('assembly_plate_black', (.022, .022, .024), .4), K.material('assembly_ink_tube', (.26, .17, .14), .35)
    a, b = (-.426, -.155), (0, .155)
    shell = K.extrude('shell', K.rounded_rect(a, b, .055, 8), .004, .118, white)
    K.cut(shell, K.extrude('room', K.rounded_rect((a[0]+.004, a[1]+.004), (b[0]-.004, b[1]-.004), .051, 8), .050, .2, white))
    parts = [shell, K.box('front_deck', (-.355, -.146, .0502), (-.075, -.095, .096), white, .003, 2), K.box('back_deck', (-.360, .095, .0502), (-.075, .146, .108), white, .003, 2),
             K.box('rail', (-.410, .060, .0502), (-.012, .078, .104), steel), K.box('rail_foot', (-.410, .030, .0502), (-.012, .0598, .072), steel), K.box('bar', (-.415, .012, .084), (-.0045, .018, .090), dark),
             K.box('platen', (-.345, -.070, .0502), (-.110, .005, .066), grey), K.box('pump', (-.100, -.080, .0502), (-.020, .008, .078), dark, .003, 2), K.box('pump_top', (-.085, -.060, .0782), (-.050, -.030, .086), grey, .002, 2),
             K.box('carriage', (-.335, -.055, .0665), (-.265, .0115, .102), dark, .003, 2)]
    parts.append(K.group('ribs', [K.box('rib', (-.340+.012*i, -.068, .0662), (-.337+.012*i, .003, .0695), dark) for i in range(7, 19)]))
    for i in range(4):
        path = [(-.300, -.020-.0032*i, .1050), (-.24, -.018-.0032*i, .1052), (-.16, -.006-.0032*i, .1045), (-.09, .004-.0032*i, .1040), (-.0046, .010-.0032*i, .1035)]
        parts.append(K.sweep(f'tube_{i}', K.smooth(path, 6), [(.0014*cos(q), .0014*sin(q)) for q in np.arange(8)*pi/4], tube if i % 2 else K.material('assembly_ink_tube_grey', (.30, .30, .33), .35), up=(0, 0, 1)))
    ribbon = [(-.30, .10900), (-.23, .1125), (-.17, .128), (-.150, .136), (-.158, .1445), (-.185, .144), (-.26, .128), (-.33, .1225)]
    s = [tuple(p) for p in K.smooth([(x, z, 0) for x, z in ribbon], 5)]
    parts.append(K.sweep('ribbon', [(x, .110, z) for x, z, _ in s], [(-.009, -.0003), (.009, -.0003), (.009, .0003), (-.009, .0003)], white, up=(0, 1, 0)))
    y0, y1 = P['y']
    plate = K.box('side_plate', (.0002, y0, P['z'][0]), (P['t'], y1, P['z'][1]), black, .001, 2)
    z, u = P['hook'], P['half']
    for q in TANK['at']:
        y = P['mid']+q
        prof = [(P['t']-.002, z), (P['gap']+P['lip'], z), (P['gap']+P['lip'], z+P['tall']), (P['gap'], z+P['tall']), (P['gap'], z+P['stem']), (P['t']-.002, z+P['stem'])]
        K.join(plate, K.extrude('hook', prof[::-1], y-u, y+u, black, axes='xzy'))
    return parts+[plate]


@model
def pale_white_cloth(size=(1.5, 1.1)):
    """A table with a pale lilac cloth on it; at its back the taken-off dark glass plate of the scanner. Origin: on the cloth."""
    cloth, wood = K.material('assembly_cloth', (.70, .67, .74), .85), K.material('assembly_under_table', (.30, .24, .20), .6)
    w, d = size[0]/2, size[1]/2
    parts = [K.box('cloth', (-w, -d, -.004), (w, d, 0), cloth, .0015, 2), K.box('table', (-w+.01, -d+.01, -.034), (w-.01, d-.01, -.0042), wood)]
    parts += [K.box(f'leg_{i}{j}', (i*(w-.07)-.03, j*(d-.07)-.03, -.74), (i*(w-.07)+.03, j*(d-.07)+.03, -.0342), wood) for i in (-1, 1) for j in (-1, 1)]
    return parts+[K.box('scanner_frame', (-.44, .245, .0002), (-.03, .53, .030), K.material('assembly_printer_white', (.86, .86, .82), .4), .004, 2), K.box('scanner_glass', (-.415, .27, .0302), (-.09, .505, .0312), K.material('assembly_scan_glass', (.03, .035, .04), .08))]


STROKE = .0495                                            # way of the AeroPress's plunger


@model
def press_maker():
    """AeroPress coffee maker as a loose thing, upside down on its plunger: tube with flange, lugs and stops as aeropress, open at the upper end; the plunger slides in the tube (axis up, STROKE), at 0 drawn out, on it a cake of coffee.
    Origin: middle of the plunger's foot, drawn out; the open end is up at PRESS['rim']."""
    grey, dark, coffee = K.material('assembly_press', (.20, .19, .185), .22), K.material('assembly_plunger', (.12, .115, .11), .25), K.material('assembly_coffee', (.30, .14, .06), .6)
    P, r, L = PRESS, PRESS['rim'], PRESS['lug']
    n, f = P['neck'], r-.014
    tube = K.revolve('tube', [(.0285, .060), (.0335, .060), (.0335, f+.0002), (n, f+.0002), (n, r-.0006), (n-.0006, r), (.0285, r)], grey, 32)
    hexa = K.extrude('flange', [(.0560*cos(pi/3*i+.3), .0560*sin(pi/3*i+.3)) for i in range(6)], f-.0045, f, grey, .001, 1)
    K.cut(hexa, K.revolve('hole', [(0, f-.02), (.0333, f-.02), (.0333, f+.02), (0, f+.02)], grey, 32))
    parts = [tube, hexa]
    for k in range(P['lugs']):
        parts.append(_ring('lug', n-.0004, L, 72*k, 72*k+P['wide'], r-.0042, r-.0016, grey, 14.7))
        parts.append(_ring('stop', n-.0004, L-.0001, 72*k+.2, 72*k+5, r-.0078, r-.0040, grey, 5.))
    top = r-.0008-STROKE
    plunger = K.revolve('plunger', [(0, 0), (.0400, 0), (.0410, .001), (.0410, .005), (.0400, .006), (.0265, .0075), (.0265, top-.0125), (.0281, top-.012), (.0281, top-.006), (.0276, top-.0058), (.0276, top-.0006), (.0270, top), (0, top)], dark, 28)
    K.paint(plunger, coffee, lambda c, n: c.z > top-.0059)
    return [K.group('tube', parts), plunger], dict(plunger=dict(joint='slide', axis=[0., 0., 1.], limits=[0., STROKE], q0=0.))


@model
def filter_cap():
    """press_cap with fewer triangles, .8 mm of play beside the lugs: the holes are a picture on a thin disc. Same origin."""
    from PIL import Image, ImageDraw
    black, P, w = K.material('assembly_cap_black', (.025, .025, .027), .42), PRESS, .0360
    i, path = .0335, K.TEX/'assembly_cap_holes.png'
    im = Image.new('RGB', (512, 512), (24, 24, 26)); d = ImageDraw.Draw(im)
    for x in range(-6, 7):
        for y in range(-6, 7):
            a, b = x*.0058+(y % 2)*.0029, y*.0050
            if a*a+b*b < .0270**2:
                u, v = 256+a/.030*256, 256+b/.030*256
                d.ellipse((u-9.5, v-9.5, u+9.5, v+9.5), fill=(74, 70, 64))
    im.save(path)
    cap = K.revolve('cap', [(0, 0), (i, 0), (i, -.0084), (w-.0006, -.0084), (w, -.0078), (w, .0014), (w-.0012, .0026), (0, .0026)], black, 32)
    cap = K.group('cap', [cap, *[_ring('lug', P['cap_lug'], i+.0004, 72*k-P['cap_wide']/2, 72*k+P['cap_wide']/2, -.0072, -.0047, black, 10.) for k in range(5)]])
    disc = K.revolve('holes', [(0, .0024), (.0300, .0024), (.0300, .0028), (0, .0028)], K.material('assembly_cap_holes', rough=.42, image=path), 40)
    return [cap, K.fit_uv(disc, (-.030, -.030), (.030, .030))]


@model
def clear_glass_mug():
    """Mug of clear glass with a handle, 86 mm wide, 96 mm high. Origin: middle of its foot; the handle points to +x."""
    glass = K.material('assembly_mug_glass', (.95, .97, .96), .05, clear=.97)
    mug = K.revolve('mug', [(0, 0), (.036, 0), (.0395, .003), (.0430, .012), (.0430, .0945), (.0415, .096), (.0400, .0945), (.0400, .012), (.0365, .008), (0, .008)], glass, 40)
    path = K.smooth([(.0424, 0, .078), (.058, 0, .080), (.070, 0, .070), (.072, 0, .050), (.066, 0, .030), (.054, 0, .022), (.0422, 0, .024)], 5)
    return [K.join(mug, K.sweep('handle', path, [(.0055*cos(a), .0042*sin(a)) for a in np.arange(10)*pi/5], glass, up=(0, 1, 0)))]


SLOTS = dict(y=(-.046, -.0866), board=.016, floor=.0185, x=(-.1355, -.0495), gap=.0022, plane=-.1888, ledge=.1215)     # tower: middle of the two card slots, top of the main board, bottom of the slot's groove, its ends, its width; inner face of the wall for the cards' brackets, height of the ledge that carries them


@model
def open_tower():
    """The tower of black_tower with its inside: main board with two long card slots, wall and ledge for the brackets of the cards at the back, a black lever that is swung down over them (hinge, 0 shut, up to 100 degrees), power supply, fan,
    cooler, memory, drives. Same origin."""
    T, S = TOWER, SLOTS
    black, steel, dark = K.material('assembly_tower_black', (.022, .022, .025), .45), K.material('assembly_tower_steel', (.62, .63, .64), .4, .6), K.material('assembly_tower_inside', (.05, .055, .06), .7)
    blue, slot, gold, white = K.material('assembly_main_board', (.05, .10, .22), .5), K.material('assembly_slot', (.03, .03, .033), .5), K.material('assembly_cooler_gold', (.80, .74, .60), .35, .7), K.material('assembly_socket_white', (.80, .80, .78), .5)
    r, f, s, h = T['rear'], T['front'], T['side'], T['rail']
    front = K.box('front', (T['bezel'], -s, 0), (f, s, T['top']), black)
    for y in T['tabs']:
        K.cut(front, K.box('slot', (T['bezel']-.005, y-.013, .1583), (T['bezel']+.012, y+.013, .1624), black))
    parts = [front, K.box('floor', (r, -s, 0), (T['bezel']-.0002, s, .006), steel)]
    for i, y in enumerate((-s, s-.012)):
        parts += [K.box(f'side_{i}', (r, y, .0062), (T['bezel']-.0002, y+.012, h-.0012), black), K.box(f'rim_{i}', (r, y, h-.0011), (T['bezel']-.0002, y+.012, h), steel)]
    back = K.box('back_wall', (r, -s+.0122, .0062), (r+.0145, s-.0122, h), steel)
    for i in range(7):
        y = -.135+.045*i
        K.cut(back, K.extrude('notch', K.rounded_rect((r+.004, y-.009), (r+.0105, y+.009), .003, 4), h-.004, h+.01, steel))
    parts += [back, K.box('ledge', (T['bezel']-.018, -s+.0122, .120), (T['bezel']-.0002, s-.0122, T['ledge']), steel), K.box('front_inside', (T['bezel']-.018, -s+.0122, .0062), (T['bezel']-.0002, s-.0122, .1198), dark)]
    # main board and the two slots
    p = S['plane']
    parts.append(K.box('main_board', (p+.0012, -.158, .0110), (.055, .076, S['board']), blue))
    x0, x1 = S['x']
    for i, y in enumerate(S['y']):
        g, z = S['gap']/2, S['board']+.0002
        w = [(-.0038, z), (.0038, z), (.0038, .0270), (g+.0008, .0270), (g, .0258), (g, S['floor']), (-g, S['floor']), (-g, .0258), (-g-.0008, .0270), (-.0038, .0270)]
        ends = [K.box('end', (a, y-.0038, z), (b, y+.0038, .0270), slot) for a, b in ((x0-.0040, x0-.0002), (x1+.0002, x1+.0040))]
        parts += [K.extrude(f'slot_{i}', [(y+a, b) for a, b in w], x0, x1, slot, axes='yzx'), K.group(f'slot_ends_{i}', ends)]
    parts.append(K.box('small_slot', (-.105, -.0700, .0162), (-.070, -.0635, .0265), slot))
    # wall for the brackets: ledge with a peg beside each bracket's tab, below a pocket for each bracket's tongue
    wall = K.box('bracket_wall', (r+.0147, -.152, .0062), (p, -.020, S['ledge']), steel)
    parts.append(wall)
    pegs = [K.box('peg', (r+.0149, y+d-.0008, S['ledge']+.0002), (p-.0006, y+d+.0008, S['ledge']+.0014), steel) for y in S['y'] for d in (-.0112, .0112)]
    pockets = [K.box('pocket', a, b, steel) for y in S['y'] for a, b in (((p+.0022, y-.0090, .0162), (p+.0038, y+.0090, .0240)), ((p+.0002, y-.0100, .0162), (p+.0038, y-.0092, .0240)), ((p+.0002, y+.0092, .0162), (p+.0038, y+.0100, .0240)))]
    parts += [K.group('pegs', pegs), K.group('pockets', pockets)]
    parts += [K.box(f'cover_line_{i}', (p+.0001, y-.0006, .030), (p+.0004, y+.0006, .1195), dark) for i, y in enumerate((-.1070, -.0663, -.0257))]
    # what else is in there
    parts += [K.box('power_supply', (r+.0147, .0850, .0062), (-.062, s-.0124, .148), steel, .002, 2), K.box('supply_label', (-.150, .100, .1482), (-.095, .140, .1485), white),
              K.box('fan', (r+.0147, -.0080, .0162), (-.176, .0780, .108), slot, .002, 2), K.box('cooler', (-.120, .008, .0162), (-.062, .072, .092), gold, .0015, 2), K.box('cooler_fan', (-.0615, .008, .0162), (-.036, .072, .088), slot, .0015, 2),
              K.group('memory', [K.box('m', (-.018+.0095*i, -.055, .0162), (-.0135+.0095*i, .072, .050), slot) for i in range(4)]),
              K.box('drives', (.078, -.050, .0062), (.170, .0720, .128), dark, .002, 2), K.box('drive_top', (.078, .0750, .0062), (.170, s-.0124, .150), steel, .002, 2), K.revolve('battery', [(0, .0162), (.010, .0162), (.010, .019), (0, .019)], white, 28)]
    K.move(parts[-1], (-.120, -.012, 0))
    cable = [K.material('assembly_cable_yellow', (.85, .70, .05), .45), slot, K.material('assembly_cable_brown', (.30, .16, .10), .5)]
    for i, m in enumerate((cable[0], cable[1], cable[0], cable[2])):
        d = .006*i
        path = [(-.058, .110+d, .080+d), (-.02, .100+d, .105+d), (.020, .092-d, .100), (.045+d, .060, .070), (.064, .020-d, .040), (.066, -.060-d, .030)]
        parts.append(K.sweep(f'cable_{i}', K.smooth(path, 5), [(.0024*cos(q), .0024*sin(q)) for q in np.arange(7)*2*pi/7], m, up=(.1, .2, 1)))
    lever = K.box('lever', (-.1995, -.1500, .1231), (-.1885, -.0190, .1335), slot, .001, 2)
    K.join(lever, K.move(K.revolve('knuckle', [(0, -.0055), (.0060, -.0055), (.0060, .0055), (0, .0055)], slot, 20), (-.194, -.0145, .1290), (0, pi/2, 0)))
    lever.data.transform(__import__('mathutils').Matrix.Translation((.194, .0145, -.1290))); lever.location = (-.194, -.0145, .1290)
    return parts+[lever], dict(lever=dict(joint='hinge', axis=[-1., 0., 0.], limits=[0., radians(100)], angle=97.))


@model
def graphics_card():
    """Low graphics card (green board 158 x 69 mm, black cooler on one side) with a full-height steel bracket. Drawn where it sits in the tower when the slot is at y = 0: same x and z as the tower; the cooler is towards -y."""
    S = SLOTS
    green, gold, steel, black = K.material('assembly_card_green', (.05, .30, .14), .45), K.material('assembly_card_gold', (.83, .66, .18), .35, .6), K.material('assembly_bracket', (.70, .71, .72), .35, .7), K.material('assembly_card_black', (.025, .025, .028), .4)
    p, x0, x1, t = S['plane'], *S['x'], .0008
    board = K.box('board', (p+.0014, -t, .0288), (-.030, t, .0875), green)
    tab = K.extrude('fingers', [(y, z) for y, z in ((-.0002, S['floor']+.0001), (.0002, S['floor']+.0001), (t, S['floor']+.0011), (t, .0287), (-t, .0287), (-t, S['floor']+.0011))], x0+.0005, x1-.0005, gold, axes='yzx')
    q = p+.0004
    bracket = K.group('bracket', [K.box('plate', (q, -.0092, .0250), (q+.0009, .0092, S['ledge']+.0011), steel), K.box('tongue', (q, -.0072, .0170), (q+.0009, .0072, .0252), steel), K.box('tab', (p-.0105, -.0092, S['ledge']+.0002), (q+.0002, .0092, S['ledge']+.0011), steel)])
    shroud = K.box('shroud', (-.150, -.0158, .036), (-.034, -.0010, .0840), black, .0015, 2)
    mark = K.extrude('mark', [(-.139, -.0125), (-.131, -.0125), (-.135, -.0055)], .0841, .0844, K.material('assembly_card_yellow', (.95, .80, .05), .4))
    label = K.box('label', (-.118, -.0105, .0841), (-.072, -.0065, .0844), K.material('assembly_card_label', (.55, .56, .57), .4))
    chips = [K.box(f'sticker_{i}', a, b, K.material('assembly_card_white', (.92, .92, .90), .5)) for i, (a, b) in enumerate((((-.070, t+.0001, .040), (-.060, t+.0004, .066)), ((-.048, t+.0001, .034), (-.043, t+.0004, .074))))]
    return [board, tab, bracket, shroud, mark, label, *chips]


FAN = dict(seat=(0, 0, 235.), tilt=60., pin=29., shaft=4., cap=46., foot=26.)      # mm: middle of the motor's face, lean of the shaft from upright; along the shaft from that face: the cross pin, the hub's front and its back end when it sits


def _mm(name, profile, mat, n=64):
    return K.revolve(name, [(a*.001, b*.001) for a, b in profile], mat, n)


@model
def desk_fan_grille(wires=60):
    """Rear grille of the fan, 40 cm, as fan_grille with fewer faces in its middle plate. z = 0 the back of that plate; the wires and the ring that the hand takes bow to +z."""
    white, grey = K.material('grinder_grille', (.895, .89, .86), .34, .15), K.material('grinder_grille_plate', (.745, .76, .77), .42, .33)
    bore = 20.4/cos(pi/48)
    plate = _mm('plate', [(bore+.8, 0), (33, 0), (60, 0), (60, 3), (36, 3), (36, 14.5), (33, 14.5), (33, 3), (bore, 3), (bore, .8)], grey, 48)
    for a in (90., 210., 330.):
        r = 2.4/cos(pi/12)
        K.cut(plate, K.move(_mm('hole', [(0, -1), (r+1.5, -1), (r+.5, 0), (r, .5), (r, 4), (0, 4)], grey, 12), (.028*cos(radians(a)), .028*sin(radians(a)), 0)))
    plate.name = 'plate'
    parts = [plate]
    path = K.smooth([(58, 0, 1.9), (90, 0, 1.9), (125, 0, 2.4), (160, 0, 9), (185, 0, 24), (197, 0, 45)], 2)
    for i in range(wires):
        parts.append(K.move(K.sweep(f'wire_{i}', [(q[0]*.001, 0, q[2]*.001) for q in path], [(.0012*cos(2*pi*k/5), .0012*sin(2*pi*k/5)) for k in range(5)], white, up=(0, 1, 0)), rot=(0, 0, 360*(i+.5)/wires)))
    for name, r, z, t in (('ring_1', 125, 5., 1.5), ('ring_2', 172, 17.5, 1.5), ('rim', 197, 45.5, 3.)):
        parts.append(_mm(name, [(r+t*cos(2*pi*k/6), z+t*sin(2*pi*k/6)) for k in range(6)], white, 72))
    return parts


@model
def fan_stand():
    """Table fan without everything in front: fan_motor with a bearing for a loose shaft (fan_shaft) in it, without the collar (fan_collar). z = 0 the table, the origin below the middle of the motor's face."""
    from models.fan_workshop import support
    white = K.material('grinder_fan_white', (.93, .93, .94), .30)
    # Keep the original motor face, bearing and stops, down to the tessellation.
    body = _mm('body', [(0, -19.6), (52, -19.6), (53, -19), (53, -14),
                        (49, -14), (49, -8), (52.6, -8), (51, -6), (48, -3), (45, 0),
                        (15, 0), (4.12, 0), (4.12, -12), (12, -12),
                        (12, -16.3), (0, -16.3)], white, 64)
    parts = [body]
    for i, a in enumerate((90., 210., 330.)):
        parts.append(K.move(_mm(f'pin_{i}', [(0, .02), (2., .02), (2., 4.5), (1., 6.5), (0, 6.5)], white, 20), (.028*cos(radians(a)), .028*sin(radians(a)), 0)))
    for ob in parts:
        K.move(ob, [a*.001 for a in FAN['seat']], (0, FAN['tilt'], 0))
    return parts + support(white)


@model
def fan_collar():
    """Collar with the thread for the ring nut (pitch 4 mm, one turn), z = 0 the motor's face, up along the shaft."""
    from models.threads import ridge
    white = K.material('grinder_fan_white', (.86, .86, .83), .4)
    return [_mm('collar', [(4.4, .02), (19.7, .02), (19.7, 3.4), (18.3, 4.0), (18.3, 13.2), (17.5, 14), (10, 14), (9, 17), (4.4, 17)], white, 64), ridge('thread', .0183, .0014, .0022, .004, 1., 0., .0056, white, 32)]


@model
def fan_shaft():
    """The motor's shaft, loose in its bearing: flange inside the motor, cross pin through it at FAN['pin'], a thread for the cap at the front end (pitch 2 mm). z = 0 the motor's face."""
    from models.threads import ridge
    steel = K.material('grinder_fan_steel', (.72, .72, .74), .3, .8)
    shaft = _mm('shaft', [(0, -16), (10, -16), (10, -12.3), (4, -12.3), (4, 45.4), (3.1, 46.6), (3.1, 54.2), (2.4, 55), (0, 55)], steel, 28)
    pin = K.sweep('pin', [(-.0100, 0, .029), (.0100, 0, .029)], K.circle(.0015, 12), steel, up=(0, 0, 1))
    return [K.join(shaft, pin), ridge('thread', .0031, .0008, .0011, .002, 1.25, 0., .0486, steel, 24, .0004)]


@model
def fan_nut():
    """White ring nut that holds the rear grille: 50 mm across its flats, 20 mm high. z = 0 its lower face, which presses on the grille's plate."""
    from models.threads import ridge
    white, dark = K.material('assembly_nut_white', (.88, .88, .86), .42), K.material('assembly_nut_holes', (.10, .10, .10), .8)
    foot = _mm('foot', [(20.2, 0), (25.0, 0), (25.3, .4), (25.3, 5.), (20.2, 5.)], white, 48)
    hexa = K.extrude('hexagon', [(.0250/cos(pi/6)*cos(pi/3*i), .0250/cos(pi/6)*sin(pi/3*i)) for i in range(6)], .0050, .0200, white, .0012, 2)
    K.cut(hexa, _mm('hole', [(0, 4), (20.2, 4), (20.2, 16.5), (14.5, 16.5), (14.5, 22), (0, 22)], white, 48))
    parts = [K.join(foot, hexa), ridge('thread', .0202, -.0014, .0022, .004, 1., 0., .0020, white, 32)]
    return parts+[K.move(_mm(f'dot_{i}', [(0, 0), (1.1, 0), (1.1, .15), (0, .15)], dark, 10), (.0165*cos(pi/6*i), .0165*sin(pi/6*i), .02002)) for i in range(12)]


@model
def fan_blade(play=.00015):
    """Fan blade, 33 cm, five wings, grey behind and blue in front. z = 0 the back end of the hub's tube, +z the front. Across that end runs a slot for the shaft's cross pin, 3.6 mm wide, 4.5 mm deep; the hub's front (20 mm) carries the cap."""
    from models.fan_workshop import blade_paint, blade_uv, camber, round_outer
    white, wing = K.material('assembly_blade_white', (.91, .915, .92), .32), blade_paint()
    b = 1000*(FAN['shaft']*.001+play)
    tube = _mm('tube', [(b+.5, 0), (10.5, 0), (10.5, 16.6), (34, 16.6), (34, 5), (36, 5), (36, 18.8), (34.8, 20), (b+.4, 20), (b, 19.6), (b, .5)], white, 60)
    K.cut(tube, K.box('slot', (-.012, -.0018, -.001), (.012, .0018, .0045), white))
    round_outer(tube, .036)
    parts = [tube, *[K.box(f'rib_{i}', (.0103, -.0009, .007), (.0343, .0009, .0168), white) for i in range(5)]]
    for i, rib in enumerate(parts[1:]):
        K.move(rib, rot=(0, 0, 72*i+36))
    prof = [(35, 11, 30, 0), (50, 13, 27, 1), (80, 22, 24, 5), (115, 29, 21, 12), (145, 26, 18, 21), (160, 17, 16, 27), (165, 7, 15, 30)]      # radius, half chord, twist, sweep (degrees)
    for i in range(5):
        loops = []
        for r, c, tw, sw in prof:
            loop = []
            for u, h in ((-1, .4), (-.5, 1.1), (0, 1.3), (.5, 1.1), (1, .4), (1, -.4), (.5, -.9), (0, -.7), (-.5, -.9), (-1, -.4)):
                a = radians(72*i+sw); t = radians(tw); y, z = u*c*cos(t)-h*sin(t), u*c*sin(t)+h*cos(t)+8.-.08*(r-35)
                loop.append(((r*cos(a)-y*sin(a))*.001, (r*sin(a)+y*cos(a))*.001, z*.001))
            loops.append(loop)
        w = K.loft(f'wing_{i}', loops, white)
        K.paint(w, wing, lambda c, n: n.z > .3 and c.x**2+c.y**2 > .060**2)
        blade_uv(w, i)
        camber(w)
        parts.append(w)
    return parts


@model
def fan_cap():
    """Small white cap that is screwed onto the shaft in front of the blade, 28 mm wide, 20 mm high. z = 0 the face that lies on the hub."""
    from models.fan_workshop import round_outer
    from models.threads import ridge
    white = K.material('assembly_nut_white', (.88, .88, .86), .42)
    cap = _mm('cap', [(4.8, 0), (13.4, 0), (14, .6), (14, 18.6), (12.8, 20), (0, 20), (0, 12), (4.2, 12), (4.2, .8)], white, 32)
    round_outer(cap, .014)
    grips = [K.move(K.box(f'grip_{i}', (.0135, -.0007, .003), (.0146, .0007, .0175), white), rot=(0, 0, 22.5*i)) for i in range(16)]
    return [cap, *grips, ridge('thread', .0042, -.0008, .0011, .002, 1., 0., .0024, white, 24, .0004)]


ROW_X = [-67+42*i+s*9.5 for i in range(4) for s in (-1, 1)]    # mm, the eight contacts of the power strip along the case


def _bx(name, lo, hi, mat): return K.box(name, [a*.001 for a in lo], [a*.001 for a in hi], mat)


def _contact(name, brass, x=0, z=0, squeeze=0.):
    """A pair of brass feet with a bridge: 52 mm long, 14.5 mm high; every foot a stiff side (-x) and a springy one (+x), 9.4 x 8 mm with a tapered end. Stiff parts, then the springy side of the front and of the back foot."""
    parts, leaves = [_bx(f'{name}_bridge', (x-1.6, -26, z+14), (x+1.6, 26, z+14.5), brass)], []
    for s in (-1, 1):
        y = 22*s
        shape = lambda n, q: K.extrude(f'{name}_{n}{s}', [((x+u)*.001, (z+v)*.001) for u, v in q], (y-4)*.001, (y+4)*.001, brass, axes='xzy')
        parts.append(shape('foot', [(-3.4, 0), (3.3, 0), (3.3, 13), (4.1, 13), (4.1, 14), (-4.1, 14), (-4.1, 2.5)]))
        leaves.append(shape('leaf', [(u-squeeze, v) for u, v in ((3.8, .6), (4.1, .6), (5.3, 4.), (4.9, 12.6), (4.5, 12.6), (4.9, 4.))]))
    return parts, leaves


@K.model
def row_case():
    """Open housing of a power strip for four sockets, 270 x 80 x 20 mm, after mint_strip of the preparation: per socket a block with two pairs of slots, right a lilac tray for the board, left the switch. The first four contacts are fixed in it."""
    white, lilac = K.material('assembly_case', (.86, .85, .83), .45), K.material('assembly_lilac', (.68, .48, .76), .5)
    brass = K.material('assembly_brass', (.72, .55, .27), .34, .8)
    parts = [_bx('floor', (-135, -40, 0), (135, 40, 2), white), _bx('end', (133, -38, 2), (135, 38, 20), white),
             _bx('switch', (-120, -12, 2), (-100, 12, 16), lilac), _bx('tray', (83, -29, 2), (121, 29, 12), lilac)]
    for s in (-1, 1):
        parts += [_bx(f'rim{s}', (-135, 39*s-1, 2), (135, 39*s+1, 20), white), _bx(f'entry{s}', (-135, 21*s-17, 2), (-133, 21*s+17, 20), white),
                  _bx(f'guide{s}', (102+17*s-1, -29, 12), (102+17*s+1, 29, 14.6), lilac), *[_bx(f'stop{s}_{x}', (x, 28*s-1, 12), (x+4.5, 28*s+1, 14.6), lilac) for x in (84, 115.5)]]
    for i in range(4):
        x = -67+42*i
        well = _bx(f'socket{i}', (x-18, -32, 2), (x+18, 32, 16), white)
        for s in (-1, 1):
            K.cut(well, _bx('slot', (x+9.5*s-4.5, -10, 1), (x+9.5*s+4.5, 10, 17), white))
            for v in (-22, 22): K.cut(well, _bx('slot', (x+9.5*s-4.5, v-4.5, 1), (x+9.5*s+4.5, v+4.5, 17), white))
        parts.append(well)
    for i in range(4): parts += sum(_contact(f'fixed{i}', brass, ROW_X[i], 2, .85), [])
    return parts


@K.model
def row_contact():
    """One of the loose contacts; the springy side of each foot gives way on a slide (front: y < 0)."""
    parts, (front, back) = _contact('contact', K.material('assembly_brass', (.72, .55, .27), .34, .8))
    joint = dict(joint='slide', axis=[1., 0., 0.], limits=[-.0011, 0.], q0=0.)
    front.name, back.name = 'front', 'back'
    return [K.group('body', parts), front, back], dict(front=joint, back=dict(joint))


@K.model
def row_board():
    """The small green board, 31 x 53 x 1.6 mm, z = 0 its underside."""
    green, tin, black = K.material('assembly_pcb', (.04, .43, .26), .5), K.material('assembly_solder', (.69, .69, .66), .3, .7), K.material('assembly_chip', (.05, .05, .05), .5)
    return [_bx('pcb', (-15.5, -26.5, 0), (15.5, 26.5, 1.6), green), _bx('chip', (-4, -6, 1.6), (4, 6, 3.4), black)]+[
        _bx(f'pad{i}_{j}', (i-1, j-1, 1.6), (i+1, j+1, 2.2), tin) for i in (-12, 12) for j in range(-21, 22, 7)]
