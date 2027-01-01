"""Tweezers, washers and their box (washers_tweezers), a remote control and its batteries (remote_batteries). Sizes and sources: the sims."""
from math import cos, pi

from models import kit as K

# ---- tweezers: x = the way the jaws close, z along the tool, tips at the lowest z, y across the legs. Drawn with the tips 5 mm apart, outer faces of the legs parallel where they are held.
HINGE, TIP, TOP = .040, -.088, .052                      # m from the place where they are held
LEG = [  # z, inner x, outer x, width; mm
    (52, -.05, 1.1, 7.0), (46, -.05, 1.2, 8.0), (40, -.05, 1.25, 8.0), (34, .75, 2.0, 8.4), (27, 2.2, 3.5, 8.8),
    (20, 3.6, 4.85, 9.2), (14, 4.3, 5.5, 9.5), (9.5, 4.3, 5.5, 9.5), (5, 4.3, 5.5, 9.5), (0, 4.3, 5.5, 9.5),
    (-5, 4.3, 5.5, 9.5), (-9.5, 4.3, 5.5, 9.4), (-14, 4.3, 5.5, 9.2), (-26, 4.15, 5.35, 8.0), (-42, 3.7, 4.9, 6.0),
    (-58, 3.2, 4.35, 4.2), (-72, 2.8, 3.85, 2.8), (-82, 2.55, 3.55, 2.0), (-88, 2.5, 3.4, 1.8)]


def leg(name, side, mat, rows):
    loops = []
    for z, a, b, w in rows:
        c, h = .15, w/2                                  # edges broken by .15 mm; a middle point on both faces
        p = [(a, -h+c), (a+c, -h), (b-c, -h), (b, -h+c), (b, 0), (b, h-c), (b-c, h), (a+c, h), (a, h-c), (a, 0)]
        loops.append([(side*x/1e3, y/1e3, z/1e3) for x, y in p])
    return K.loft(name, loops, mat)


@K.model
def washer_tweezers():
    steel = K.material('washer_steel', (.62, .62, .62), .32, .9)
    still, turns = leg('leg', -1, steel, LEG), leg('spring', 1, steel, LEG)
    K.move(turns, (0, 0, -HINGE))
    turns.location = (0, 0, HINGE)
    return [still, turns], {'spring': dict(joint='hinge', axis=[0., -1., 0.], limits=[-.0390, .0546])}


@K.model
def steel_washer(outer=.016, hole=.0084, thick=.0016, n=24):
    """A plain steel washer, M8 (DIN 125: 16 x 8.4 x 1.6 mm), lying on z = 0."""
    a, b, c, t = hole/2, outer/2, .0002, thick
    return [K.revolve('washer', [(a+c, 0), (b-c, 0), (b, c), (b, t-c), (b-c, t), (a+c, t), (a, t-c), (a, c)],
                      K.material('washer_zinc', (.80, .81, .82), .30, .85), n)]


@K.model
def washer_box(l=.185, w=.122, h=.060, wall=.002):
    """A blue plastic tray with walls that lean out and a rim that folds outward."""
    blue = K.material('washer_blue', (.10, .33, .80), .35)
    loop = lambda x, y, r, z: [(p, q, z) for p, q in K.rounded_rect((-x/2, -y/2), (x/2, y/2), r, 5)]
    foot = .82
    outer = K.loft('box', [loop(l*foot, w*foot, .012, 0), loop(l*.93, w*.93, .014, h-.012),
                           loop(l*.935, w*.935, .014, h-.010), loop(l, w, .016, h-.010), loop(l, w, .016, h)], blue)
    inner = K.loft('inner', [loop(l*foot-2*wall, w*foot-2*wall, .010, wall), loop(l*.935-2*wall, w*.935-2*wall, .013, h+.001)], blue)
    return [K.cut(outer, inner)]


# ---- remote control and batteries
SEAT, HALF, SLOT1, SLOT2 = .0092, .02465, -.06065, -.04995          # of the batteries in the remote: height of their axes, half the length of the bay, and where they lie along the remote


@K.model
def battery(length=.0444, d=.0104):
    """AAA (IEC R03: at most 44.5 x 10.5 mm). Along x, plus end at +x, origin in the middle."""
    from PIL import Image, ImageDraw, ImageFont
    r, can = d/2, length-.001
    prof = [(0, 0), (.0046, 0),
            (r, .0004)]+[(r, z) for z in (.0045, .009, .0135, .018, .0222, .0264, .0309, .0354, .0399)]+[(r, can-.0004),
            (.0046, can), (.0019, can), (.0019, length-.0003), (.0016, length), (0, length)]
    s = [0.]
    for a, b in zip(prof, prof[1:]):
        s.append(s[-1]+((a[0]-b[0])**2+(a[1]-b[1])**2)**.5)
    lo, hi = s[2]/s[-1], s[12]/s[-1]                     # the label along v
    W, H = 512, 1024
    im = Image.new('RGB', (W, H), (190, 190, 186))
    dr = ImageDraw.Draw(im)
    at = lambda z: int(H*(1-(lo+(hi-lo)*z)))
    dr.rectangle((0, at(.48), W, at(0)), fill=(26, 26, 30))
    dr.rectangle((0, at(.53), W, at(.48)), fill=(200, 200, 205))
    dr.rectangle((0, at(1), W, at(.53)), fill=(62, 40, 150))
    for k in range(2):
        x = W//4+k*W//2
        for w, h in ((78, 22), (22, 100)):               # white plus and minus; the picture is 512 wide on 32.7 mm, 1024 high on some 57
            dr.rectangle((x-w/2, at(.86)-h*.5, x+w/2, at(.86)+h*.5), fill=(255, 255, 255))
        dr.rectangle((x-39, at(.10)-13, x+39, at(.10)+13), fill=(255, 255, 255))
        t = Image.new('RGB', (330, 74), (26, 26, 30))
        ImageDraw.Draw(t).text((8, 6), 'AAA 1.5V', font=ImageFont.load_default(62), fill=(235, 235, 235))
        t = t.rotate(90, expand=True)
        im.paste(t, (x-t.width//2, at(.31)-t.height//2))
    f = K.TEX/'battery.png'
    im.save(f)
    ob = K.revolve('battery', prof, K.material('battery_label', (.8, .8, .8), .35, .25, image=f), 32)
    return [K.move(K.move(ob, (0, 0, -length/2)), rot=(0, 90, 0))]


def mark(kind, x, y, z, size, mat):
    a, b, up = size/2, size*.13, .00004                  # printed: .04 mm proud of the plastic
    bars = [K.box('mark', (x-b, y-a, z-.0004), (x+b, y+a, z+up), mat)]
    if kind == '+':
        bars.append(K.box('mark', (x-a, y-b, z-.0003), (x+a, y+b, z+up*.6), mat))
    return bars


def coil(name, z0, z1, r0, r1, turns, mat, wire=.0006):
    """A conical spring as one closed solid along z, wound so tightly in its shape that no hole is left between the turns."""
    prof, n = [(0, z0)], turns*4
    for k in range(n+1):
        t = k/n
        prof.append((r0+(r1-r0)*t-wire*.55*(1+cos(2*pi*k/4))*.5*(0 < k < n), z0+(z1-z0)*t))
    return K.revolve(name, prof+[(0, z1)], mat, 24)


@K.model
def battery_remote():
    """Remote control of an air conditioner, on its face, cover off: 140 x 52 x 18 mm, the bay for two AAA across its end. x along it, bay at -x; slot 1 is the outer one, its plus contact at -y; slot 2 the other way round."""
    white, dark = K.material('battery_white', (.90, .90, .89), .45), K.material('battery_print', (.06, .06, .07), .6)
    metal = K.material('battery_contact', (.72, .72, .70), .3, .9)
    body = K.extrude('remote', K.rounded_rect((-.070, -.026), (.070, .026), .009, 6), 0, .018, white, .0012, 2)
    body = K.cut(body, K.box('step', (-.080, -.03, .015), (-.026, .03, .03), white))
    x0, x1, z0 = SLOT1-.00535, SLOT2+.00535, SEAT-.0052
    body = K.cut(body, K.box('bay', (x0, -HALF, z0), (x1, HALF, .03), white))
    for side, x in ((-1, SLOT1), (1, SLOT2)):            # the edge over each plus contact is broken: the battery's end slides over it
        w = K.extrude('edge', [(HALF-.0003, .0128), (HALF+.0011, .0155), (HALF+.0011, .02), (HALF-.0003, .02)], x-.0052, x+.0052, white, axes='yzx')
        if side < 0:
            K.move(w, (2*x, 0, 0), (0, 0, 180))
        body = K.cut(body, w)
    body = K.cut(body, K.box('hole', (-.0350, -.004, .011), (-.0310, .003, .02), dark))
    mid = (SLOT1+SLOT2)/2
    ridge = K.extrude('ridge', [(mid-.0022, z0-.0005), (mid+.0022, z0-.0005), (mid, z0+.0020)], -.018, .018, white, axes='xzy')
    parts, joints = [K.join(body, ridge)], {}
    for k, (side, x) in enumerate(((-1, SLOT1), (1, SLOT2))):
        for a, b, kind in ((side*(HALF-.0072), side, '+'), (-side*(HALF-.0125), -side, '-')):
            parts += mark(kind, x+(.0025 if kind == '-' else 0), a, z0, .0050, dark)
            parts += mark(kind, (-.0680 if k == 0 else -.0405), b*.0190, .015, (.0032 if k == 0 else .0060), dark)
        y0, y1 = sorted((side*(HALF-.00012), side*(HALF+.0006)))
        parts.append(K.box('plate', (x-.0035, y0, z0+.0012), (x+.0035, y1, .0125), metal, .0001, 1))
        turn = (-90, 0, 0) if side > 0 else (90, 0, 0)   # z of the coil towards the battery: from the minus wall, towards the plus contact
        stub = coil('stub', -.0006, .0036, .0045, .0037, 3, metal)
        parts.append(K.move(stub, (x, -side*HALF, SEAT), turn))
        cap = coil(f'spring{k+1}', -.0049, 0, .0037, .00265, 3, metal)
        K.move(cap, rot=turn)
        cap.location = (x, -side*(HALF-.0090), SEAT)     # its front, 9 mm from the wall when nothing presses
        parts.append(cap)
        joints[f'spring{k+1}'] = dict(joint='slide', axis=[0., -float(side), 0.], limits=[0., .0054])
    for i, p in enumerate(parts):
        if p.name.split('.')[0] in ('mark', 'plate', 'stub'):
            p.name = f'{p.name.split(".")[0]}{i}'
    return parts, joints


@K.model
def remote_battery_cover():
    """The remote's battery cover, as it lies there: 47 x 52 x 9 mm."""
    return [K.extrude('cover', K.rounded_rect((-.0235, -.026), (.0235, .026), .009, 6), 0, .009, K.material('battery_white', (.90, .90, .89), .45), .002, 3)]


@K.model
def brown_table(x0=-.45, x1=.65, y0=-.45, y1=.45):
    """A brown desk, its top at z = 0."""
    from models import textures as T
    top = K.box('top', (x0, y0, -.03), (x1, y1, 0), K.material('battery_walnut', rough=.35, image=T._save(K.TEX/'battery_walnut.jpg', walnut())), .003, 2)
    K.box_uv(top, 1.3)
    steel = K.material('battery_leg', (.10, .10, .11), .5)
    return [top]+[K.box(f'leg_{i}{j}', (x-.02, y-.02, -.7398), (x+.02, y+.02, -.0302),
                        steel) for i, x in enumerate((x0+.06, x1-.06)) for j, y in enumerate((y0+.06, y1-.06))]


def walnut():
    import numpy as np
    from models import textures as T
    n = 1024
    t = .55*T._noise(n, n, (48, 2), 4)+.45*T._noise(n, n, (160, 3), 2)
    return T._mix([.47, .28, .17], [.27, .145, .085], np.clip((t-.25)*2, 0, 1))
