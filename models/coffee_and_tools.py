"""Coffee and tools."""
from math import cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K, textures as T

MM = .001


def _slices(ob, axis, values):
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    n = [0, 0, 0]
    n[axis] = 1
    for v in values:
        co = [0, 0, 0]
        co[axis] = v
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:]+bm.edges[:]+bm.faces[:], plane_co=co, plane_no=n)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


# ---- the coffee machine with its clear tank (HoloAssist z128-aug-10-22-nespresso, CDLA-Permissive-2.0)
# Outer sizes of the machine: measured by the builder of capsule_in_coffee_machine in another film of the same type (110 x 323 x 232).
# Frame: on the counter below the lever's axis, +x from the nose to the tank, +z up.
SEAL = 138., 0., 18.                                     # middle of the red seal in the tongue behind the machine, its height
BORE, MOUTH, NOZZLE, TIP = 5.2, 6.2, 4.4, 3.6            # radii: hole, its flared mouth, the tank's nozzle, the end of the nozzle
FLOOR = 25.                                              # underside of the tank's floor above its lower edge
LONG = 14.                                               # length of the nozzle below it


def _barrel(a=52, b=41, p=2.6, n=48, z=191.):
    return [(a*np.sign(cos(t))*abs(cos(t))**(2/p), z+b*np.sign(sin(t))*abs(sin(t))**(2/p)) for t in 2*pi*(np.arange(n)+.5)/n]


def _box(name, lo, hi, mat, r=0.):
    return K.box(name, [c*MM for c in lo], [c*MM for c in hi], mat, r*MM, 2)


def _krups(path):
    w, h = 420, 400
    im = Image.new('RGB', (w, h), (14, 14, 15))
    d = ImageDraw.Draw(im)
    d.rectangle([4, 4, w-5, h-5], outline=(40, 40, 42), width=3)
    for y in (125, 275):
        d.ellipse([230, y-48, 326, y+48], outline=(190, 195, 195), width=12)
    name = Image.new('L', (h, 90))
    ImageDraw.Draw(name).text((h//2, 45), 'KRUPS', fill=235, font=ImageFont.load_default(76), anchor='mm')
    im.paste((225, 225, 225), (40, 0), name.rotate(-90, expand=True))
    im.save(path)
    return path


@K.model
def black_machine():
    """Black capsule machine without its tank: behind it, on the counter, a black tongue with a red ring in it, into which the tank's nozzle goes."""
    black, dark = K.material('coffee_pack_black', (.030, .030, .032), .42), K.material('coffee_pack_dark', (.020, .020, .021), .55)
    chrome, red = K.material('coffee_pack_chrome', (.80, .80, .80), .12, 1.), K.material('coffee_pack_seal', (.85, .13, .06), .5)
    parts = [K.extrude('barrel', K.mm(_barrel()), -61*MM, 100*MM, black, .002, 2, axes='yzx'), _box('body', (-50, -51.5, 2), (99, 51.5, 151.5), black, 2)]
    cheek = K.material('coffee_pack_cheek', (.045, .045, .047), .45)
    for s in (1, -1):
        parts.append(_box(f'cheek_{s}', (-52, min(51.4*s, 55*s), 5), (88, max(51.4*s, 55*s), 153), cheek, 1.))
        for k in range(12):
            z = 18+k*11
            parts.append(_box(f'rib_{s}_{k}', (-46, min(54.9*s, 56*s), z), (82, max(54.9*s, 56*s), z+5), dark))
    parts += [_box('feet', (-45, -45, 0), (90, 45, 2.1), dark), _box('spout', (-76, -13, 128), (-49.9, 13, 149), dark, 3)]
    tray = [(-49.9, -50), (-49.9, 50)]+[(-100-51*sin(a), 50*cos(a)) for a in pi*np.arange(0, 25)/24]
    parts.append(K.extrude('tray', K.mm(tray), 0, .040, black, .002, 2))
    grille = K.material('coffee_pack_grille', (.09, .09, .095), .35)
    for i in range(12):
        y = -41+82*i/11
        x = -100-46*(1-(y/50)**2)**.5
        parts.append(_box(f'grille_{i}', (x+3, y-1.6, 39.9), (-54, y+1.6, 43), grille))
    parts.append(K.extrude('nose', K.mm([(y, z+195) for y, z in K.rounded_rect((-27.5, -21), (27.5, 21), 13, 6)]),
                           -.090, -.0605, black, .003, 2, axes='yzx'))
    arc = [(y, 191+42*(1-(abs(y)/53)**2.6)**(1/2.6)) for y in np.linspace(-20, 20, 11)]
    plate = K.extrude('plate', K.mm([(y, z-2.5) for y, z in arc]+arc[::-1]), .056, .097,
                      K.material('coffee_pack_plate', rough=.3, image=_krups(K.TEX/'coffee_pack_krups.png')),
                      axes='yzx')
    parts.append(K.fit_uv(plate, (.056, -.020), (.097, .020)))
    r, y0, zl = 57., 57., 190.
    hoop = [(0, y0, zl), (-30, y0, zl+1),
            (-65, y0, zl+2.6)]+[(-65-r*sin(t), r*cos(t), zl+2.6+2.4*sin(t)) for t in pi*np.arange(1, 16)/16]+[(-65, -y0, zl+2.6),
            (-30, -y0, zl+1), (0, -y0, zl)]
    parts.append(K.sweep('hoop', K.mm(hoop), [(4*MM*a, 4*MM*b) for a, b in K.circle(1, 10)], chrome, up=(0, 0, 1)))
    # the tongue: 35 mm wide, round at its end, its top slopes up to the machine; seal in a collar
    x, y, z = SEAL
    outline = [(98.5, -17.5), (x-2, -17.5)]+[(x-2+17.5*sin(t), -17.5*cos(t)) for t in pi*np.arange(1, 16)/16]+[(x-2, 17.5), (98.5, 17.5)]
    tongue = K.extrude('tongue', K.mm(outline), 0, (z-3)*MM, dark, .002, 2)
    K.join(tongue, K.move(K.revolve('collar', K.mm([(0, 8), (8.5, 8), (8.5, z-1), (7.6, z-.2), (0, z-.2)]), dark, 40), (x*MM, y*MM, 0)))
    K.cut(tongue, K.move(K.revolve('hole', K.mm([(0, 4), (7.0, 4), (7.0, 60), (0, 60)]), dark, 40), (x*MM, y*MM, 0)))
    ring = K.revolve('seal', K.mm([(BORE, 4.1), (6.95, 4.1), (6.95, z-.6), (6.8, z), (MOUTH+.2, z), (MOUTH, z-.2), (BORE, z-1.6)]), red, 40)
    return parts+[tongue, K.move(ring, (x*MM, y*MM, 0))]


def _dee(a, x0, x1, r=6., n=24):
    """Outline of the tank: flat towards the machine, half round behind; half width a, corners r. x from the machine's axis."""
    c = x1-a
    corner = lambda sx: [(x0+r-r*sin(t), sx*(a-r+r*cos(t))) for t in pi/2*np.arange(0, 5)/4]
    out = [(c+a*sin(t), -a*cos(t)) for t in pi*np.arange(0, n+1)/n]
    return out+corner(1)+corner(-1)[::-1]


BACK, REAR, WIDE = 101.5, 173., 48.                      # the tank's flat side, its roundest point, half its width
RIM = 222.                                               # top of its wall


@K.model
def clear_tank():
    """The clear tank, 98 x 72 x 222, walls 2 mm, its black lid on a hinge. Origin on the counter under its nozzle, axes as the machine's. It stands on its lower edge; the floor lies 25 mm higher and the
    nozzle hangs below it. The flat side is open at the bottom, for the machine's tongue. Joint `lid`: 0 = shut."""
    clear, black = K.material('coffee_pack_clear', (.95, .97, .98), .05, clear=.94), K.material('coffee_pack_lid', (.022, .022, .024), .3)
    at = (-SEAL[0]*MM, 0, 0)
    tank = K.extrude('tank', K.mm(_dee(WIDE, BACK, REAR)), 0, RIM*MM, clear)
    K.cut(tank, K.extrude('in', K.mm(_dee(WIDE-2, BACK+2, REAR-2, 4.5)), (FLOOR+2.5)*MM, .4, clear))
    K.cut(tank, K.extrude('under', K.mm(_dee(WIDE-2, BACK+2, REAR-2, 4.5)), -.1, FLOOR*MM, clear))
    K.cut(tank, _box('gate', (90, -21, -10), (110, 21, 22), clear))
    x = SEAL[0]*MM
    nozzle = K.revolve('nozzle', K.mm([(0, FLOOR+1), (NOZZLE+1.5, FLOOR+1), (NOZZLE+1.5, FLOOR-1), (NOZZLE, FLOOR-2),
                                       (NOZZLE, FLOOR-6), (NOZZLE, FLOOR-LONG+1.2), (TIP, FLOOR-LONG),
                                       (0, FLOOR-LONG)]), clear, 32)
    K.join(tank, K.move(nozzle, (x, 0, 0)))
    _slices(tank, 2, [MM*z for z in (60, 100, 140, 170, 190, 195, 200, 205, 210, 215)])
    K.move(tank, at)
    # lid: a cap with a rim 9 mm deep, hinged at its upper edge, so that open it lies on the machine
    zh, xh = RIM+9.6, BACK+3.
    lid = K.extrude('lid', K.mm(_dee(WIDE+.8, BACK+1, REAR+.8)), (RIM+.4)*MM, (RIM+9)*MM, black, .0015, 2)
    K.cut(lid, K.extrude('hollow', K.mm(_dee(WIDE-3, BACK+13, REAR-3, 2.)), (RIM-1)*MM, (RIM+7)*MM, black))
    K.move(lid, ((-xh)*MM, 0, -zh*MM))
    lid.location = ((xh-SEAL[0])*MM, 0, zh*MM)
    return [tank, lid], {'lid': dict(joint='hinge', axis=[0., -1., 0.], limits=[0., pi], q0=0.)}


def _pack(path):
    im = Image.new('RGB', (800, 300), (196, 58, 26))
    d = ImageDraw.Draw(im)
    d.polygon([(0, 0), (800, 0), (800, 110), (520, 150), (260, 95), (0, 140)], fill=(26, 22, 22))
    d.text((430, 215), 'CAFE ROYAL', fill=(240, 226, 210), font=ImageFont.load_default(64), anchor='mm')
    im.save(path)
    return path


@K.model
def coffee_pack(size=(.205, .075, .038)):
    """Flat cardboard pack of capsules, orange and black."""
    L, W, H = size
    b = K.box('pack', (-L/2, -W/2, 0), (L/2, W/2, H), K.material('coffee_pack_pack', rough=.55, image=_pack(K.TEX/'coffee_pack_pack.png')), .0008, 1)
    return [K.fit_uv(b, (-L/2, -W/2), (L/2, W/2))]


@K.model
def steel_counter(x0=-.95, x1=.75, y0=-.24, y1=.42, ground=-.90, rgb=(.56, .56, .55), front=(.10, .10, .105)):
    """A counter of brushed steel against a white wall, plain room behind the viewer. Top at z = 0."""
    steel, cupboard = K.material('coffee_pack_steel', rgb, .38, .55), K.material('coffee_pack_front', front, .45)
    wall, floor = K.material('coffee_pack_wall', (.80, .80, .79), .85), K.material('coffee_pack_floor', rough=.5, image=T.concrete(K.TEX/'concrete.jpg'))
    X0, X1, Y0, h = -2.2, 2.2, -2.6, 1.7
    parts = [K.box('counter', (x0, y0, -.03), (x1, y1, 0), steel, .002, 2), K.box('cupboard', (x0+.02, y0+.03, ground), (x1-.02, y1, -.0301), cupboard),
             K.box_uv(K.box('floor', (X0-.2, Y0-.2, ground-.1), (X1+.2, y1+.2, ground-.0001), floor),
                      2.4), K.box('wall_far', (X0-.2, y1+.0005, ground), (X1+.2, y1+.2, h), wall),
             K.box('wall_near', (X0-.2, Y0-.2, ground), (X1+.2, Y0, h), wall), K.box('wall_l', (X0-.2, Y0, ground),
                   (X0, y1, h), wall), K.box('wall_r', (X1, Y0, ground), (X1+.2, y1, h), wall),
             K.box('ceiling', (X0-.2, Y0-.2, h), (X1+.2, y1+.2, h+.1), wall)]
    from models.room import lamps
    loop = [(.06, .415, .10), (.055, .40, .05), (.045, .385, .012), (.0, .375, .0036), (-.07, .365, .0036),
            (-.13, .345, .0036), (-.165, .30, .0036), (-.155, .25, .0036), (-.115, .225, .0036), (-.075, .222, .0036),
            (-.052, .215, .0036)]
    parts.append(K.sweep('cord', K.smooth(loop, 5), [(.0034*a, .0034*b) for a, b in K.circle(1, 10)],
                         K.material('coffee_pack_cord', (.03, .03, .03), .5), up=(0, 0, 1)))
    return K.cut_up(parts, .25)+lamps([(-.9, -.6), (.9, -.6), (0., -1.7)], h)


# ---- bread from a plate into a toaster oven (DROID ILIAD+j807b3f8+2023-06-15-13h-39m-51s, CC BY 4.0). Spatula and slice: shapes measured for spatula_bread.
@K.model
def flat_spatula(handle_l=.170, blade_l=.132, handle_w=.0250, blade_w=.070, t=.0050, neck=.050):
    """Flat wooden spatula with three slots, along +x, origin under the end of its handle. The last 45 mm of the blade are bevelled down to .8 mm."""
    wood = K.material('coffee_pack_spatula_wood', (.76, .60, .36), .50)
    x1, x2, hw, bw = handle_l, handle_l+blade_l, handle_w/2, blade_w/2
    sp = K.extrude('spatula', [(0, -hw), (x1, -hw), (x1+neck*.5, -hw-.006), (x1+neck, -bw), (x2, -bw*.92),
                               (x2, bw*.92), (x1+neck, bw), (x1+neck*.5, hw+.006), (x1, hw),
                               (0, hw)], 0., t, wood, .0008, 1)
    K.cut(sp, K.extrude('bevel', [(x2-.045, t+.01), (x2+.01, t+.01), (x2+.01, .0007), (x2, .0008), (x2-.045, t)], -bw-.02, bw+.02, wood, axes='xzy'))
    for y in (-.014, 0., .014):
        K.cut(sp, K.box('slot', (x2-.075, y-.0025, -.01), (x2-.022, y+.0025, .02), wood))
    K.cut(sp, K.box('hole', (.010, -.003, -.01), (.016, .003, .02), wood))
    return [K.dense(sp, .0045, (.02, -1, -1), (.165, 1, 1))]     # points where the jaws hold it


@K.model
def white_slice(wide=.1016, high=.127, thick=.017, shoulder=-.001):
    """Slice of white bread: straight foot at -y, shoulders and a round crown at +y. Its edges are rounded 7.5 mm: real bread is soft there and lets a thin blade slip under. Origin in the middle of its underside."""
    crumb, crust = K.material('coffee_pack_crumb', (.93, .90, .78), .85), K.material('coffee_pack_crust', (.80, .47, .12), .7)

    def outline(cut):
        w, h, b = wide/2-cut, high-2*cut, shoulder
        side = [(w-.0005, .25*h), (w-.002, .45*h), (w+b*.6, .58*h), (w+b, .70*h), (w+b-.004, .85*h), (w-.012, .95*h), (w*.5, h)]
        top = K.smooth(side+[(0, h+.001)]+[(-x, y) for x, y in side[::-1]], 3)
        return [(x, y-h/2) for x, y in [(-w, .003), (-w+.002, 0),
                 *((q*w*.8, 0) for q in (-1, -.75, -.5, -.25, 0, .25, .5, .75, 1)), (w-.002, 0), (w, .003),
                 *map(tuple, top)]]
    return [K.extrude('bread', outline(0), 0., thick, crust, .0075, 4), K.extrude('crumb_top', outline(.0088), thick-.002, thick+.0004, crumb, .0002, 1)]


@K.model
def white_salt(size=(.036, .036, .062)):
    """White square salt cellar."""
    a, b, h = size
    return [K.box('salt', (-a/2, -b/2, 0), (a/2, b/2, h), K.material('white_salt', (.86, .87, .88), .35), .004, 2)]


@K.model
def yellow_corn(length=.095, r=.021):
    """Yellow toy fruit, lying along x."""
    n = 14
    prof = [(max(0., r*sin(pi*k/n)**.6) if 0 < k < n else 0., -length/2+length*k/n) for k in range(n+1)]
    return [K.move(K.revolve('corn', prof, K.material('yellow_corn', (.90, .72, .03), .4), 28), (0, 0, r), (0, 90, 0))]


# ---- two hooked forks that balance on a toothpick (Arvind Gupta, Floating Forks, YouTube hHGxJd3c1kA, CC BY)
CROSS, FALL, SPREAD, PICK = (.0600, -.0021, -.0190), 26.7, 38., .0011      # where the forks cross, seen from the end of their toothpick; how steep they hang; half the angle between them; radius of a toothpick
PIN = .1550+.0530                                        # height of the standing toothpick's tip over the table


def _bend(ob, matrix, curve):
    """Bends a flat piece (x along it, z its thickness) by curve(x) and sets it at its place."""
    from mathutils import Matrix, Vector
    for v in ob.data.vertices:
        v.co = Vector((v.co.x, v.co.y, v.co.z+float(curve(v.co.x))))
    ob.data.transform(Matrix([list(map(float, r)) for r in matrix]+[[0, 0, 0, 1]]))
    return ob


def fork_frame(side):
    """x from the tines to the handle, y up along the fork's width, z its thickness: rotation of one of the two hanging forks, and the place of its tines' tips."""
    p, b = radians(SPREAD)*side, radians(FALL)
    s = np.array([-cos(b)*cos(p), cos(b)*sin(p), -sin(b)])
    n = np.array([sin(p), cos(p), 0.])*side
    w = np.cross(n, s)
    w = w if w[2] > 0 else -w
    n = np.cross(s, w)
    return np.column_stack([s, w, n]), np.array(CROSS)-s*.026


@K.model
def fork_pair(length=.194):
    """Two steel forks hooked into each other by their tines, a toothpick through both, one body. Origin: the underside of the toothpick's free end; the toothpick runs from there towards +x and 11 degrees down,
    the handles come back below it on both sides (towards -x)."""
    steel, wood = K.material('coffee_pack_fork_steel', (.60, .59, .56), .28, .9), K.material('coffee_pack_pick', (.80, .66, .42), .6)
    x = [0, .012, .030, .048, .062, .075, .090, .110, .150, .194]
    z = [.0050, .0018, -.0010, -.0022, -.0010, .0032, .0050, .0036, .0010, 0]
    curve = lambda v: np.interp(v, x, z)
    half = [(.045, .0128), (.056, .0125), (.066, .0085), (.074, .0045), (.084, .0040), (.100, .0066), (.130, .0082),
            (.170, .0088), (.186, .0076), (length-.001, .0040)]
    parts = []
    for side in (1, -1):
        R, t = fork_frame(side)
        t = t+R[:, 1]*.0015*side
        M = np.column_stack([R, t])
        body = K.extrude(f'fork_{side}', half+[(a, -b) for a, b in half[::-1]], 0, .0022, steel, .0005, 1)
        pieces = [K.dense(body, .0055, (-1, -1, 9))]
        for k in range(4):
            y = -.0112+k*.00747
            pieces.append(K.dense(K.extrude('tine',
                                            [(0, y-.0006), (.010, y-.0014), (.0462, y-.0015), (.0462, y+.0015), (.010, y+.0014), (0, y+.0006)],
                                            .0002, .0020, steel), .006, (-1, 9, 9)))
        for ob in pieces:
            parts.append(_bend(ob, M, curve))
    a = radians(11.)
    way = np.array([cos(a), 0, -sin(a)])
    start = np.array([0, 0, PICK/cos(a)])
    parts.append(K.sweep('pick', [tuple(start+way*.070*k/22) for k in range(23)], K.circle(PICK, 14), wood, up=(0, 1, 0)))
    ob = parts[0]
    for q in parts[1:]:
        ob = K.join(ob, q)
    return [ob]


@K.model
def pin_bottle(wide=.057, body=.112, top=.155):
    """Small square bottle of clear plastic, a third full of orange sand, mint green cap, a toothpick standing in it. Origin under its middle."""
    clear, sand, mint, wood = K.material('coffee_pack_bottle', (.95, .96, .98), .08,
            clear=.9), K.material('coffee_pack_sand', (.80, .36, .07), .9), K.material('coffee_pack_mint',
            (.68, .86, .78), .4), K.material('coffee_pack_pick', (.80, .66, .42), .6)
    a = wide/2
    ring = lambda h, z, r: [(x, y, z) for x, y in K.rounded_rect((-h, -h), (h, h), r, 6)]
    hull = K.loft('bottle', [ring(a-.003, 0, .010), ring(a, .003, .012), ring(a, body-.004, .012),
                             ring(a-.002, body+.004, .0125), ring(.0125, top-.019, .0124),
                             ring(.0125, top-.012, .0124)], clear)
    K.cut(hull, K.loft('in', [ring(a-.0042, .0012, .010), ring(a-.0012, .0042, .011), ring(a-.0012, body-.004, .011),
                              ring(a-.0032, body+.0035, .0115), ring(.0113, top-.0195, .0112),
                              ring(.0113, top+.01, .0112)], clear))
    fill = K.loft('sand', [ring(a-.0046, .0016, .0098), ring(a-.0016, .0046, .0108), ring(a-.0016, .058, .0108)], sand)
    cap = K.revolve('cap', [(0, top-.020), (.0150, top-.020), (.0150, top-.0012), (.0138, top), (0, top)], mint, 36)
    pin = K.revolve('pin',
                    [(0, top-.003), (PICK, top-.003)]+[(PICK, top+(PIN-top-.009)*k/8) for k in range(1, 9)]+[(.00072, PIN-.0002), (.00058, PIN), (0, PIN)],
                    wood, 14)
    return [hull, fill, cap, pin]


@K.model
def violet_table(half=.55, ground=-.74):
    """Table under violet paper that rises behind it as the background; plain room."""
    violet, wall, floor = K.material('coffee_pack_violet', (.27, .16, .42), .7), K.material('coffee_pack_wall',
                                     (.80, .80, .79), .85), K.material('coffee_pack_floor', rough=.5,
                                     image=T.concrete(K.TEX/'concrete.jpg'))
    X, Y0, Y1, h = 2.0, -2.2, 1.3, 1.7
    parts = [K.box('top', (-half, -.45, -.03), (half, .45, 0), violet, .002, 1), K.box('paper', (-half, .4505, -.03), (half, .454, .62), violet)]
    parts += [K.box(f'leg_{i}', (x-.025, y-.025, ground), (x+.025, y+.025, -.0301), wall) for i,
              (x, y) in enumerate(((-.48, -.38), (.48, -.38), (-.48, .38), (.48, .38)))]
    parts += [K.box_uv(K.box('floor', (-X, Y0, ground-.1), (X, Y1, ground-.0001), floor), 2.4),
              K.box('wall_far', (-X, Y1+.0005, ground), (X, Y1+.1, h), wall),
              K.box('wall_near', (-X, Y0-.1, ground), (X, Y0-.0005, h), wall),
              K.box('wall_l', (-X-.1, Y0, ground), (-X-.0005, Y1, h), wall), K.box('wall_r', (X+.0005, Y0, ground),
                    (X+.1, Y1, h), wall), K.box('ceiling', (-X, Y0, h+.0005), (X, Y1, h+.1), wall)]
    from models.room import lamps
    return K.cut_up(parts, .25)+lamps([(-.8, -.4), (.8, -.4), (0., -1.4)], h)


# ---- a filter paper pressed flat in a glass funnel (WetLabRoboData long_horizon3, episode 3, CC BY 4.0)
FRIT, BRIM, IN0, IN1 = .135, .182, .0200, .0225          # height of the white glass frit's top, of the funnel's rim; inner radii at the frit and at the rim


@K.model
def frit_funnel():
    """Clear fritted funnel in a clamp over a small round flask; the clamp's rod goes to a stand at +x. Origin on the table under its axis."""
    glass, white, red, steel, black = K.material('coffee_pack_glass', (.985, .99, .99), .03,
            clear=.985), K.material('coffee_pack_frit', (.90, .90, .88), .8), K.material('coffee_pack_red',
            (.70, .05, .06), .5), K.material('coffee_pack_steel', (.70, .71, .72), .3,
            .9), K.material('coffee_pack_black', (.06, .06, .065), .5)
    w = .0018
    cup = K.revolve('funnel', [(0, FRIT-.0056), (IN0, FRIT-.0056),
                               (IN0, FRIT+.002)]+[(IN0+(IN1-IN0)*k/4, FRIT+.002+(BRIM-.003-FRIT-.002)*k/4) for k in range(1, 5)]+[(IN1+.0003, BRIM),
                               (IN1+w+.0006, BRIM), (IN1+w+.0004, BRIM-.003), (IN0+w, FRIT+.002),
                              (IN0+w, FRIT-.010), (.0085, FRIT-.028), (.0050, FRIT-.034), (.0050, .055), (0, .055)], glass, 48)
    frit = K.revolve('frit', [(0, FRIT-.0055), (IN0-.00005, FRIT-.0055), (IN0-.00005, FRIT)]+[(IN0*k/4, FRIT) for k in (3, 2, 1)]+[(0, FRIT)], white, 48)
    flask = K.revolve('flask', [(0, 0), (.026, 0), (.032, .006), (.031, .020), (.020, .043), (.0125, .052),
                                (.0120, .086), (.0106, .086), (.0110, .052), (.0186, .042), (.0296, .019),
                                (.030, .008), (.025, .0016), (0, .0016)], glass, 40)
    parts = [cup, frit, flask]
    for s in (-1, 1):
        parts.append(K.box(f'jaw{s}', (-.012, s*.0225-.004, .108), (.026, s*.0225+.004, .124), red, .002, 2))
    parts += [K.box('fork', (.0265, -.027, .112), (.034, .027, .120), steel, .0015, 1),
              K.move(K.revolve('arm', [(0, 0), (.0055, 0), (.0055, .227), (0, .227)], steel, 20), (.0343, 0, .116), (0, 90, 0))]
    parts += [K.box('boss', (.262, -.012, .100), (.292, .014, .132), steel, .002, 1),
              K.box('foot', (.215, -.085, 0), (.345, .085, .016), black, .002, 1),
              K.revolve('pole', [(0, .0161), (.006, .0161), (.006, .099), (0, .099)], steel, 20)]
    K.move(parts[-1], (.277, .001, 0))
    return parts


@K.model
def tip_box(wide=.082, long=.120, high=.046):
    """Pink rack for pipette tips, 8 by 12 holes, open below. Origin in the middle under it, long side along y."""
    pink = K.material('coffee_pack_pink', (.80, .02, .24), .45)
    box = K.box('rack', (-wide/2, -long/2, 0), (wide/2, long/2, high), pink, .002, 2)
    for i in range(8):
        for j in range(12):
            K.cut(box, K.extrude('hole',
                                 [(.0092*(i-3.5)+.0029*cos(pi*(k+.5)/4), .0092*(j-5.5)+.0029*sin(pi*(k+.5)/4)) for k in range(8)],
                                 high-.006, high+.01, pink))
    return [box]


@K.model
def cork_ring(r=.040, hole=.015, high=.030):
    """Cork ring for round flasks."""
    cork = K.material('coffee_pack_cork', (.62, .43, .24), .85)
    return [K.revolve('ring',
                      [(hole+.004, 0), (r-.002, 0), (r, .002), (r, high-.003), (r-.003, high), (hole+.012, high), (hole+.002, high-.010), (hole, .004)],
                      cork, 48)]


@K.model
def black_rod(long=.180, a=.009):
    """Square black plastic rod along x, origin in its middle, underside at 0."""
    return [K.dense(K.box('rod', (-long/2, -a/2, 0), (long/2, a/2, a), K.material('coffee_pack_rod', (.035, .035, .04), .45), .0006, 1), .0045)]


@K.model
def wooden_lab_table():
    """Oiled wooden bench, plain room."""
    from models.office_oven import _beech
    wall = K.material('coffee_pack_wall', (.80, .80, .79), .85)
    wood, floor = K.material('coffee_pack_bench', rough=.5,
                             image=_beech(K.TEX/'office_oven_beech.jpg')), K.material('coffee_pack_floor', rough=.5,
                             image=T.concrete(K.TEX/'concrete.jpg'))
    X, Y0, Y1, h, ground = 2.0, -2.2, 1.9, 1.7, -.74
    parts = [K.box_uv(K.box('top', (-.75, -.42, -.03), (.60, .75, 0), wood, .002, 1), .7)]
    parts += [K.box(f'leg_{i}', (x-.025, y-.025, ground), (x+.025, y+.025, -.0301), wall) for i,
              (x, y) in enumerate(((-.68, -.35), (.53, -.35), (-.68, .68), (.53, .68)))]
    parts += [K.box_uv(K.box('floor', (-X, Y0, ground-.1), (X, Y1, ground-.0001), floor), 2.4),
              K.box('wall_far', (-X, Y1+.0005, ground), (X, Y1+.1, h), wall),
              K.box('wall_near', (-X, Y0-.1, ground), (X, Y0-.0005, h), wall),
              K.box('wall_l', (-X-.1, Y0, ground), (-X-.0005, Y1, h), wall), K.box('wall_r', (X+.0005, Y0, ground),
                    (X+.1, Y1, h), wall), K.box('ceiling', (-X, Y0, h+.0005), (X, Y1, h+.1), wall)]
    from models.room import lamps
    return K.cut_up(parts, .25)+lamps([(-.8, -.4), (.8, -.4), (0., 1.2)], h)


# ---- the green table of the jeans (RoboTurk episode 1154, MIT), 980 x 740
@K.model
def coffee_green_table():
    green = K.material('laundry_felt', (.072, .24, .223), .95)
    from models.room import lamps
    dark, wall, floor = K.material('coffee_pack_dark', (.020, .020, .021), .55), K.material('coffee_pack_wall',
                                   (.80, .80, .79), .85), K.material('coffee_pack_floor', rough=.5,
                                   image=T.concrete(K.TEX/'concrete.jpg'))
    parts = [_box('felt', (-490, -370, -30), (490, 370, 0), green, 5), _box('under', (-300, -200, -740), (300, 200, -30.1), dark, 5)]
    parts += [K.box_uv(_box('floor', (-1900, -1700, -840), (1900, 1600, -740.1), floor), 2.4),
              _box('wall_far', (-1900, 1600.5, -740), (1900, 1700, 1700), wall)]
    return K.cut_up(parts, .25)+lamps([(-.8, -.4), (.8, -.4), (0., 1.2)], 1.7)


# ---- the computer that is put together (IndEgo, Mistake_Detection task 22, CC BY 4.0). Millimetres.
# Shell and side cover: those of models/stool_and_tools.py (a computer of the same kind), frame as there: middle of the side it lies on, x to the front, y to its top edge, z up. The memory bar and its slot: memory_slot.py.
BOARD = 16.                                              # top of the main board
SATA, DISK, FAN, CELL, RAM = (33., -112.), (75., -35., 36.), (-72., -50.), (-68., -108.), (-4., -5.)      # sockets: on the board, in the face of the disk, of the fan; holder of the battery; memory slot
SOLE = 2.                                                # floor of each socket over the board


def _tongue(z0, z1, mat, grow=0.):
    """The L of a SATA socket; grown it is the slot in the plug."""
    return [_box('l', (-5-grow, -.6-grow, z0), (5+grow, .6+grow, z1), mat), _box('l', (4-grow, -1.75-grow, z0), (5+grow, -.6-grow+.05, z1), mat)]


def _bevelled(name, a, b, mat, top=(0, 0, 0, 0), deep=.9):
    """A box whose upper edges are bevelled over the last `deep` mm: by how much at -x, +x, -y, +y."""
    (x0, y0, z0), (x1, y1, z1) = a, b
    ring = lambda z, l, r, f, k: [(x*MM, y*MM, z*MM) for x, y in ((x0+l, y0+f), (x1-r, y0+f), (x1-r, y1-k), (x0+l, y1-k))]
    return K.loft(name, [ring(z0, 0, 0, 0, 0), ring(z1-deep, 0, 0, 0, 0), ring(z1, *top)], mat)


def _sata_socket(name, mat):
    """Its mouth looks to +z, its floor is z = 0. The side of the catch (-y) is open in the middle. Tongue and walls are bevelled at the mouth as in real ones, so that a plug within half a millimetre finds its way."""
    e = .45
    walls = [((-8.5, -4., -SOLE), (8.5, 4.2, 0), None), ((-8.5, -4., -.05), (-6.85, 4.2, 5.3), (0, e, 0, 0)),
             ((6.85, -4., -.05), (8.5, 4.2, 5.3), (e, 0, 0, 0)), ((-6.9, 2.85, -.05), (6.9, 4.2, 5.3), (0, 0, e, 0)),
             ((-6.9, -4., -.05), (-3.2, -2.85, 5.3), (0, 0, 0, e)), ((3.2, -4., -.05), (6.9, -2.85, 5.3), (0, 0, 0, e))]
    tongue = [_bevelled('l', (-5, -.6, -.05), (5, .6, 5.), mat, (e, e, .35, .35)), _bevelled('l', (4, -1.75, -.05), (5, -.55, 5.), mat, (.2, e, e, 0))]
    return [_box(name, a, b, mat) if t is None else _bevelled(name, a, b, mat, t) for a, b, t in walls]+tongue


def _sata_plug(long, shell):
    """Mouth down at z = 0, narrow for 5.5 mm, then the body that one holds; a groove across its -y side takes the catch."""
    body = K.extrude('plug', K.mm([(-3.5, 6.4), (-2.6, 5.5), (-2.6, .4), (-2.3, 0), (2.3, 0), (2.6, .4), (2.6, 5.5),
                                   (3.5, 5.5), (3.5, long), (-3.5, long), (-3.5, 10.5), (-2.4, 9.4), (-2.4, 8.),
                                   (-3.5, 8.)]), -6.6*MM, 6.6*MM, shell, axes='yzx')
    for s in (-1, 1):
        K.join(body, _box('cheek', (min(s*6.5, s*7.), -3.5, 6.4), (max(s*6.5, s*7.), 3.5, long), shell))
    for b in _tongue(-1., 5.8, shell, .25):
        K.cut(body, b)
    return body


def _catch(name, at, reach, wide, nose, mat, turn=(0, 0, 0)):
    """Thin upright spring with a nose towards +y. The hinge is at its foot. nose: heights of its lower face, of its tip and of the end of its slope over the foot; reach: from the middle of the spring to the tip."""
    lo, tip, end = nose
    ob = K.extrude(name,
                   K.mm([(-.6, 0), (.6, 0), (.6, lo), (reach, lo), (reach, tip), (.6, end), (.6, end+1.5), (-.6, end+1.5)]),
                   -wide/2*MM, wide/2*MM, mat, axes='yzx')
    K.move(ob, rot=turn)
    ob.location = [c*MM for c in at]
    return ob


@K.model
def red_plug():
    """Plug of a red SATA cable whose cable leaves it to the side (+y), as it stands in its socket. Origin: middle of its mouth."""
    black = K.material('coffee_pack_plug_black', (.030, .030, .034), .45)
    p = _sata_plug(20., black)
    return [K.join(p, _box('neck', (-4., 3.4, 9.), (4., 22., 17.), black))]   # the sleeve covers the first 10 mm of the cable


@K.model
def disk_plug():
    """The straight plug at the other end of the cable, lying: its mouth looks to +x, the groove for the catch is on top. Origin: middle of its mouth."""
    black = K.material('coffee_pack_plug_black', (.030, .030, .034), .45)
    p = K.join(_sata_plug(24., black), _box('sleeve', (-4., -3.4, 23.9), (4., 3.4, 34.), black))
    return [K.move(K.move(p, rot=(0, 0, 90)), rot=(0, -90, 0))]


@K.model
def fan_plug():
    """White plug of a fan with four holes, mouth down, groove for the catch on its -y side. Origin: middle of its mouth."""
    white = K.material('coffee_pack_plug_white', (.86, .85, .80), .45)
    p = K.extrude('plug',
                  K.mm([(-2., 0), (2., 0), (2.9, .9), (2.9, 13.), (-2.9, 13.), (-2.9, 8.5), (-1.8, 7.4), (-1.8, 6.), (-2.9, 6.), (-2.9, .9)]),
                  -5.1*MM, 5.1*MM, white, axes='yzx')
    for k in range(4):
        x = -3.81+2.54*k
        q = lambda r, z: [((x+a*r)*MM, b*r*MM+0., z*MM) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        K.cut(p, K.loft('hole', [q(1.25, -.1), q(1.15, 0.), q(.62, 1.1), q(.62, 10.6)], white))
    return [K.join(p, _box('sleeve', (-2.4, -2.4, 12.9), (2.4, 2.4, 18.), K.material('coffee_pack_sleeve', (.05, .05, .055), .5)))]


@K.model
def coffee_cell():
    """Coin battery CR2032, plus side up. Origin: middle of its underside."""
    steel, dark = K.material('coffee_cell', (.80, .80, .79), .28, .9), K.material('coffee_pack_cell_mark', (.35, .35, .35), .4, .5)
    c = K.revolve('cell', K.mm([(0, 0), (8.3, 0), (8.5, .3), (9.6, .3), (10, .7), (10, 2.8), (9.6, 3.2), (0, 3.2)]), steel, 48)
    return [c, _box('plus', (-1.6, 3.2, 3.2002), (1.6, 4., 3.24), dark),
            _box('plus_', (-.4, 2., 3.2002), (.4, 3.19, 3.24), dark),
            _box('plus__', (-.4, 4.01, 3.2002), (.4, 5.2, 3.24), dark)]


@K.model
def red_bin():
    """Low red storage bin, 170 x 120 mm outside, open on top. Origin: under the middle of its floor."""
    red = K.material('coffee_pack_bin', (.72, .035, .04), .4)
    o, i = K.rounded_rect((-.085, -.060), (.085, .060), .006, 4), K.rounded_rect((-.0825, -.0575), (.0825, .0575), .004, 4)
    b = K.extrude('bin', o, 0, .019, red)
    return [K.cut(b, K.extrude('room', i, .002, .06, red))]


@K.model
def open_computer():
    """The computer lying open. Joints: the spring catches of three sockets and of the battery's holder (0 = home, they yield up to 20 degrees) and the two clips of the memory slot (0 shut)."""
    from mathutils import Matrix
    from models import stool_and_tools, memory_slot
    T_ = stool_and_tools.TOWER
    M = 1000.
    black, steel, dark = K.material('assembly_tower_black', (.022, .022, .025),
                                    .45), K.material('assembly_tower_steel', (.62, .63, .64), .4,
                                    .6), K.material('assembly_tower_inside', (.05, .055, .06), .7)
    green, slot, white = K.material('coffee_pack_main_board', (.03, .10, .07), .5), K.material('assembly_slot',
                                    (.03, .03, .033), .5), K.material('assembly_socket_white', (.80, .80, .78), .5)
    blue, silver, orange = K.material('coffee_pack_blue', (.10, .30, .72), .45), K.material('coffee_pack_silver',
                                      (.70, .71, .72), .35, .7), K.material('coffee_pack_orange', (.80, .30, .06), .5)
    r, f, s, h, z_ = (T_[k]*M for k in ('rear', 'front', 'side', 'rail', 'bezel'))
    front = _box('front', (z_, -s, 0), (f, s, T_['top']*M), black)
    for y in T_['tabs']:
        K.cut(front, _box('slot', (z_-5, y*M-13, 158.3), (z_+12, y*M+13, 162.4), black))
    parts = [front, _box('floor', (r, -s, 0), (z_-.2, s, 6), steel)]
    for i, y in enumerate((-s, s-12)):
        parts += [_box(f'side_{i}', (r, y, 6.2), (z_-.2, y+12, h-1.2), black), _box(f'rim_{i}', (r, y, h-1.1), (z_-.2, y+12, h), steel)]
    parts += [_box('back_wall', (r, -s+12.2, 6.2), (r+14.5, s-12.2, h), steel),
              _box('ledge', (z_-18, -s+12.2, 120), (z_-.2, s-12.2, T_['ledge']*M), steel),
              _box('front_inside', (z_-18, -s+12.2, 6.2), (z_-.2, s-12.2, 119.8), dark)]
    board = _box('main_board', (-200, -160, 11), (55, 92, BOARD), green)
    K.cut(board, K.move(K.revolve('c', K.mm([(0, 5), (12.9, 5), (12.9, 30), (0, 30)]), green, 40), (CELL[0]*MM, CELL[1]*MM, 0)))   # the floor of the battery's holder goes through it: thicker than a push can press through
    parts.append(board)
    B = BOARD+.01
    # power supply, bay with the blue lever, disk
    parts += [_box('supply', (-202, 96, 6.2), (-62, s-12.4, 148), silver, 2), _box('supply_label', (-190, 104, 148.01), (-100, 150, 148.4), white),
              _box('bay', (109, 12, 6.2), (171, s-12.4, 150), silver, 2), _box('bay_lever', (112, 40, 150.01),
                   (150, 95, 153), blue, 1), _box('bay_dot', (116, 105, 150.01), (128, 117, 150.6),
                   K.material('coffee_pack_yellow', (.85, .72, .06), .5))]
    x, y, z = DISK
    parts += [_box('disk', (x+SOLE+.01, -118, z-9), (171, -8, z+19), silver, 1),
              _box('disk_label', (x+16, -110, z+19.01), (160, -20, z+19.3), white),
              _box('disk_foot', (x+12, -112, 6.2), (170, -14, z-9.01), blue)]
    parts += [_box('disk_power', (x-8, -112, z-4), (x+SOLE, -84, z+4), slot)]
    path = [(x-8, -98, z), (x-14, -98, z-3), (x-13, -86, 18), (x-12, -60, 9.5), (x-12, 0, 9.5), (x-12, 70, 9.5),
            (66, 98, 30), (40, 116, 80), (-20, 126, 108), (-60, 130, 112)]
    parts.append(K.sweep('disk_lead', K.smooth(K.mm(path), 6), K.circle(.0022, 8), slot, up=(.1, .2, 1)))
    # cooler with its fan, on top round and black
    parts += [_box('cooler', (-122, -22, B), (-46, 54, 46), silver, 1.5), _box('cooler_fan', (-120, -20, 46.01), (-48, 52, 62), slot, 3)]
    ring = K.revolve('fan_ring', K.mm([(31, 62.01), (34, 62.01), (34, 63.5), (31, 63.5)]), dark, 40)
    parts.append(K.move(ring, (-.084, .016, 0)))
    parts.append(K.move(K.revolve('fan_hub', K.mm([(0, 62.01), (14, 62.01), (14, 63.5), (0, 63.5)]), dark, 32), (-.084, .016, 0)))
    parts += [K.group('fan_blades', [K.move(_box('b', (15, -5, 62.01), (30, 5, 63.), dark), rot=(0, 0, 51.4*k)) for k in range(7)])]
    K.move(parts[-1], (-.084, .016, 0))
    parts.append(_box('fan_exit', (-76, -26, 52), (-68, -22.02, 59), slot))
    # card slots, small things on the board
    parts += [_box('card_slot_0', (-180, -145, B), (-112, -138, B+9), blue),
              _box('card_slot_1', (-180, -118, B), (-112, -111, B+9), slot),
              _box('card_slot_2', (-180, -90, B), (-135, -83, B+9), slot)]
    parts += [_box('chip_big', (-30, -148, B), (-8, -126, B+2.5), silver), _box('power_4', (22, 60, B), (34, 72, B+14), white)]
    for i, d in enumerate((0, 3)):
        m = (K.material('coffee_pack_lead_yellow', (.80, .66, .06), .5), slot)[i]
        parts.append(K.sweep(f'power_lead_{i}',
                             K.smooth(K.mm([(26+d, 66, 30), (26+d, 68, 52), (12, 95+d, 75), (-30, 120+d, 90), (-61, 124+d, 92)]), 6),
                             K.circle(.0014, 8), m, up=(.1, .2, 1)))
    for i, (cx, cy) in enumerate(((44, -140), (48, -84), (14, -92), (46, 20), (40, 40), (-150, 30), (-140, 60), (-170, -20), (-150, -45), (-30, 72))):
        parts.append(K.move(K.revolve(f'can_{i}', K.mm([(0, B), (3.5, B), (3.5, B+9), (0, B+9)]), (silver, slot)[i % 2], 16), (cx*MM, cy*MM, 0)))
    # sockets
    q = [K.move(o, (SATA[0]*MM, SATA[1]*MM, (BOARD+SOLE+.01)*MM)) for o in _sata_socket('sata', orange)]
    for i, o in enumerate(q): o.name = f'sata_{i}'
    parts += q
    q = [K.move(K.move(o, rot=(0, 0, 90)), rot=(0, -90, 0)) for o in _sata_socket('disk_socket', slot)]
    for i, o in enumerate(q): K.move(o, [c*MM for c in DISK]); o.name = f'disk_socket_{i}'
    parts += q
    x, y = FAN
    pin = K.material('coffee_pack_pin', (.80, .66, .30), .3, .8)
    parts.append(_box('fan_socket', (x-5.4, y-3.4, B), (x+5.4, y+3.4, BOARD+SOLE), white))
    for k in range(4):
        c, z = x-3.81+2.54*k, BOARD+SOLE
        ring = lambda a, z1: [((c+u*a)*MM, (y+v*a)*MM, z1*MM) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        parts.append(K.loft(f'fan_pin_{k}', [ring(.32, z+.01), ring(.32, z+9.4), ring(.12, z+10.)], pin))
    # holder of the battery: two hooks at +y, open at both sides for the fingers, spring catch at -y
    x, y = CELL
    bottom = K.revolve('cell_floor', K.mm([(0, 11), (12.8, 11), (12.8, BOARD+1.2), (0, BOARD+1.2)]), slot, 40)
    arc = lambda r0, r1, a0, a1: [(rr*cos(radians(a)), rr*sin(radians(a))) for rr,
                                  A in ((r1, np.linspace(a0, a1, 9)), (r0, np.linspace(a1, a0, 9))) for a in A]
    wall = lambda n, r0, r1, a0, a1, z0, z1: K.extrude(n, K.mm(arc(r0, r1, a0, a1)), z0*MM, z1*MM, slot)
    z = BOARD
    q = [bottom, wall('cell_wall_back', 10.3, 12.8, 50, 130, z+1.21, z+4.75),
         wall('cell_hook_a', 8.7, 12.8, 50, 78, z+4.76, z+5.9),
         wall('cell_hook_b', 8.7, 12.8, 102, 130, z+4.76, z+5.9),
         wall('cell_wall_c', 10.3, 12.8, 222, 252, z+1.21, z+4.2), wall('cell_wall_d', 10.3, 12.8, 288, 318, z+1.21, z+4.2)]
    parts += [K.move(o, (x*MM, y*MM, 0)) for o in q]
    # memory slot (memory_slot.py), here blue as in the film
    k0 = len(parts)
    X, Y = RAM
    bb = lambda lo, hi: _box('s', (X+lo[0], Y+lo[1], BOARD+.01+lo[2]), (X+hi[0], Y+hi[1], BOARD+.01+hi[2]), blue)
    body = [bb((-3.3, -75, 0), (3.3, 75, memory_slot.SEAT))]
    for e in (1, -1):
        body += [bb((min(e*.8, e*3.3), -67.3, memory_slot.SEAT-.3), (max(e*.8, e*3.3), 67.3, 8)),
                 K.extrude('s', K.mm([(Y+a, BOARD+.01+b) for a, b in [(e*66.95, memory_slot.SEAT-.3),
                                       (e*75, memory_slot.SEAT-.3), (e*75, 10), (e*67.35, 10),
                                       (e*66.95, 9.4)]]), (X-3.3)*MM, (X+3.3)*MM, blue, axes='yzx')]
        for t in (1, -1):
            o = [(X+t*3.3, 7.7), (X+t*3.3, 21), (X+t*1.3, 21), (X+t*.8, 20.3), (X+t*.8, 7.7)]
            u = sorted((Y+e*61., Y+e*67.2))
            body.append(K.extrude('s', K.mm([(a, BOARD+.01+b) for a, b in o]), u[0]*MM, u[1]*MM, blue, axes='xzy'))
            u = sorted((e*67.1, e*75))
            body.append(bb((min(t*1.8, t*3.3), u[0], 9.7), (max(t*1.8, t*3.3), u[1], 21)))
    body.append(bb((-1., memory_slot.KEY-1., memory_slot.SEAT-.3), (1., memory_slot.KEY+1., memory_slot.SEAT+3.5)))
    for i, o in enumerate(body): o.name = f'memory_slot_{i}'
    parts += body
    joints = {}
    for e, n in ((-1, 'clip_a'), (1, 'clip_b')):
        ob = memory_slot._latch(n, e, .55)
        ob.location = (X*MM, (Y+e*memory_slot.PIN[0])*MM, (BOARD+.01+memory_slot.PIN[1])*MM)
        parts.append(ob)
        joints[n] = dict(joint='hinge', axis=[-float(e), 0., 0.], limits=[0., .62], q0=.55)
    # the spring catches
    spring = K.material('coffee_pack_spring', (.75, .74, .70), .3, .8)
    z = BOARD+SOLE
    for n, at, args, axis, turn in (('catch_board', (SATA[0], SATA[1]-5.2, z-.9), (2.5, 5., (9.2, 9.8, 12.)), (1, 0, 0), (0, 0, 0)),
                                    ('catch_disk', None, (2.5, 5., (9.2, 9.8, 12.)), (0, 1, 0), None),
                                    ('catch_fan', (FAN[0], FAN[1]-4.6, z-.9), (2.5, 6., (7.2, 7.7, 9.6)), (1, 0, 0),
                                     (0, 0, 0)), ('catch_cell', (CELL[0], CELL[1]-11.5, z-1.7),
                                     (2.6, 7., (4.45, 4.8, 7.)), (1, 0, 0), (0, 0, 0))):
        if at is None:                                   # as the one on the board, turned with its socket
            ob = _catch(n, (0, 0, 0), *args, spring)
            K.move(ob, rot=(0, 0, 90))
            K.move(ob,
                        rot=(0, -90, 0))
            ob.location = [c*MM for c in (DISK[0]+.9, DISK[1], DISK[2]+5.2)]
        else:
            ob = _catch(n, at, *args, spring)
        parts.append(ob)
        joints[n] = dict(joint='hinge', axis=[float(a) for a in axis], limits=[0., .35], q0=0.)
    return parts, joints
