"""Showers for the hard tasks: the stick-shaped one of the bathtub's rim, and the things that lie on that rim."""
from math import cos, pi, sin

import numpy as np

from models import kit as K
from models.cradle_phone_and_bath import _nozzles


@K.model
def rim_shower(length=.177, foot=.028, top=.026, nut=(.0080, .0058, .018), tips=.0014):
    """Black stick-shaped hand shower, standing: a cylinder that narrows a little to its flat top, its foot rounded. On one side (+x) the grey rubber strip, as high as the tips of its nozzles (`tips`).
    The origin is the plane of the foot; below it the hose's nut, which narrows from the first radius to the second over its length."""
    black, grey = K.material('tap_matt', (.026, .027, .030), .42), K.material('nozzles', rough=.6, image=_nozzles(K.TEX/'nozzles.png'))
    rad = lambda z: (foot+(top-foot)*z/length)/2
    ring = lambda z, r: [(r*cos(t), r*sin(t), z) for t in np.linspace(0, 2*pi, 48, endpoint=False)]
    round_foot = [(5e-3*(1-sin(a)), 5e-3*(1-cos(a))) for a in np.radians((0, 22, 45, 68, 90))]           # inwards, up
    zs = [*np.arange(.012, length-.004, .007), length-.0012]
    body = K.loft('shower', [ring(-nut[2], nut[1]-.0008), ring(-nut[2]+.0008, nut[1]), ring(-nut[2]*.55, nut[0]), ring(0,
                                  nut[0])]+[ring(z, rad(0)-d) for d, z in round_foot]+[ring(z,
                                  rad(z)) for z in zs]+[ring(length, rad(length)-.0012)], black)
    z0, z1, h = .050, length-.012, .0080
    levels = [z0, *[z for z in zs if z0+.003 < z < z1-.003], z1]
    edge = lambda y, z: (rad(z)**2-y*y)**.5
    slab = K.loft('strip', [[(edge(-h, z)-.004, -h,
                              z)]+[(edge(y, z)+(tips if abs(y) < h-.001 and 0 < i < len(levels)-1 else .0003), y,
                              z) for y in np.linspace(-h, h, 9)]+[(edge(h, z)-.004, h,
                              z)] for i, z in enumerate(levels)], grey)
    K.cut(body, K.loft('bed', [[(edge(-h, z)-.0042, -h-.0002, z), (edge(-h, z)+.004, -h-.0002, z),
                                (edge(h, z)+.004, h+.0002, z), (edge(h, z)-.0042, h+.0002, z)] for z in (z0-.0002,
                                *levels[1:-1], z1+.0002)], black))
    K.fit_uv(slab, (-h, z0), (h, z1), axes=(1, 2))
    return [body, slab]


@K.model
def bath_gel(high=.200, r=.029):
    """Standing round bottle of bath gel, white above and red below, with a narrow beige cap."""
    white, red, cap = K.material('gel_white', (.86, .80, .78), .3), K.material('gel_red', (.62, .10, .13), .3), K.material('gel_cap', (.80, .66, .52), .45)
    b = high-.035
    body = K.revolve('gel',
                     [(0, 0), (r-.003, 0), (r, .003), (r, .03), (r, .06), (r, .09), (r, .12), (r, b-.022), (r-.004, b-.008), (.016, b), (0, b)],
                     white, 40)
    K.paint(body, red, lambda c, n: .012 < c.z < .085 or .10 < c.z < .118)
    return [body, K.revolve('gel_cap', [(0, b-.001), (.0135, b-.001), (.0135, high-.0015), (.012, high), (0, high)], cap, 32)]


@K.model
def blue_tube(high=.180, wide=.050, r=.0215):
    """Blue tube of cream standing on its round purple cap, pressed flat at the top along x, a line of white print from below to above."""
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (200, 800), (28, 40, 150))
    d, rng, y = ImageDraw.Draw(im), np.random.default_rng(3), 640
    while y > 180:
        h, w = int(rng.integers(8, 26)), int(rng.integers(30, 60))
        d.line((130, y, 130-w, y-h//3), fill=(205, 210, 235), width=6)
        d.line((130-w, y-h//3, 122, y-h), fill=(205, 210, 235), width=5)
        y -= h+int(rng.integers(6, 20))
    im.save(K.TEX/'blue_tube.png')
    blue, cap = K.material('tube_blue', rough=.35, image=K.TEX/'blue_tube.png'), K.material('tube_cap', (.36, .26, .52), .4)
    loop = lambda z, a, b: [(a*cos(t), b*sin(t), z) for t in np.linspace(0, 2*pi, 36, endpoint=False)]
    c, t = .026, np.linspace(0, 1, 8)
    body = K.loft('tube', [loop(c+(high-.012-c)*u, r-.001+(wide/2-r+.001)*u, (r-.001)*(1-u**2)+.0016*u**2) for u in t]+[loop(high, wide/2, .0016)], blue)
    K.fit_uv(body, (-wide/2, c), (wide/2, high), axes=(0, 2))
    return [body, K.revolve('tube_cap', [(0, 0), (r-.002, 0), (r, .002), (r, c-.0004), (0, c-.0004)], cap, 36)]


@K.model
def curved_shower(straight=.040, bend=62., reach=.150, face=.046):
    """Chrome hand shower of a hotel bath. The origin is the groove between the hose's cone and the handle; the cone points down (-z), 26 mm long and 22.5 to 17 mm thick.
    The handle goes up, thickens from 28 to 32 mm and bends towards +x into a round flat head whose face, with grey nozzles, looks down along the bend."""
    chrome, dark = K.material('chrome', (.80, .81, .82), .10, 1.), K.material('seal', (.05, .05, .05), .6)
    grey = K.material('spray_face', (.66, .67, .67), .45)
    cone = K.revolve('cone', [(0, -.026), (.0080, -.026), (.0085, -.0255), (.01125, -.0010), (.01125, .0012), (0, .0012)], chrome, 48)
    ring = K.revolve('seal', [(0, .0010), (.0104, .0010), (.0104, .0026), (0, .0026)], dark, 40)
    s = np.linspace(0, straight+reach, 34)
    phi = np.radians(bend)*np.clip((s-straight)/reach, 0, 1)
    step = np.diff(s)
    mid = (phi[1:]+phi[:-1])/2
    x, z = np.r_[0, np.cumsum(np.sin(mid)*step)], np.r_[0, np.cumsum(np.cos(mid)*step)]+.0024
    wide = np.interp(s, [0, .002, .05, .10, .15, .19], [.0128, .0140, .0152, .0155, .0145, .0135])        # half across the bend
    deep = np.interp(s, [0, .002, .05, .09, .15, .19], [.0128, .0140, .0156, .0156, .0110, .0085])        # half along it
    t = np.linspace(0, 2*pi, 40, endpoint=False)
    body = K.loft('handle', [[(x[i]+deep[i]*cos(a)*cos(phi[i]), wide[i]*sin(a), z[i]-deep[i]*cos(a)*sin(phi[i])) for a in t] for i in range(len(s))], chrome)
    e = np.array([sin(phi[-1]), 0, cos(phi[-1])])                    # where the handle ends it points along e; the face looks along f
    f = np.array([cos(phi[-1]), 0, -sin(phi[-1])])
    c = np.array([x[-1], 0, z[-1]])+e*(face-.010)
    disc = lambda r, h: [tuple(c+f*h+e*r*cos(a)+np.array([0, 1, 0])*r*sin(a)) for a in np.linspace(0, 2*pi, 56, endpoint=False)]
    head = K.loft('head',
                  [disc(face*.55, -.0145), disc(face*.80, -.0125), disc(face*.95, -.0070), disc(face, 0), disc(face, .0060), disc(face-.0015, .0075)],
                  chrome)
    plate = K.loft('face', [disc(face-.004, .0070), disc(face-.004, .0088), disc(face-.006, .0095)], grey)
    tips = []
    for n, r in ((6, .010), (12, .020), (18, .030), (24, .038)):
        for k in range(n):
            a = 2*pi*k/n
            q = c+e*r*cos(a)+np.array([0, 1, 0])*r*sin(a)
            tips.append(K.loft(f'tip_{n}_{k}', [[tuple(q+f*h+e*w*cos(b)+np.array([0, 1, 0])*w*sin(b)) for b in np.linspace(0,
                    2*pi, 6, endpoint=False)] for h, w in ((.0090, .0015), (.0112, .0010))], dark))
    nozzles = tips[0]
    for k in tips[1:]:
        nozzles = K.join(nozzles, k)
    return [cone, ring, body, head, plate, nozzles]


def _along_x(name, rings, mat, y, z, n=40):
    """Round body along x: (x, radius) pairs."""
    return K.loft(name, [[(x, y+r*cos(a), z+r*sin(a)) for a in np.linspace(0, 2*pi, n, endpoint=False)] for x, r in rings], mat)


# the holder of `shower_rail`: the middle of its mouth, how far its axis leans from the vertical out of the wall, its cone's two radii inside and length, its wall
MOUTH, LEAN, CONE, WALL = (-.045, .075, -.272), 38., (.0101, .0075, .042), .0029


@K.model
def shower_rail(length=.632, out=.047, at=-.318, r=.0072):
    """Chrome shower rail on a wall: x along the wall, y out of it, z = 0 the middle of its upper bracket. On its slider, below the middle, a rigid holder of clear violet plastic 2.9 mm thick:
    a cone, open to the front and below by a slot of 14.4 mm through which the hose passes but not the cone of the shower, which slides in from above and sits by its weight.
    Its back reaches 16 mm further down than its front."""
    chrome, violet = K.material('chrome', (.80, .81, .82), .10, 1.), K.material('violet_clear', (.80, .76, .90), .10, clear=.93)
    bar = K.revolve('bar', [(0, -length), (r, -length), (r, 0), (0, 0)], chrome, 32)
    parts = [K.move(bar, (0, out, 0))]
    for i, z in enumerate((0, -length)):
        b = K.revolve(f'bracket_{i}', [(0, .0003), (.0190, .0003), (.0190, .004), (.0175, .006), (.0130, .008),
                                       (.0125, out-.010), (.0135, out), (.0125, out+.008), (.008, out+.0125),
                                       (0, out+.0135)], chrome, 40)
        parts.append(K.move(b, (0, 0, z), (-90, 0, 0)))
    y = out+.006
    slider = _along_x('slider', [(-.018, .0135), (.033, .0135)], chrome, y, at)
    K.cut(slider, K.move(K.revolve('bore', [(0, -.04), (r+.0004, -.04), (r+.0004, .04), (0, .04)], chrome, 32), (0, out, at)))
    knob = _along_x('knob', [(.0332, .0131), (.0340, .0138), (.0520, .0138), (.0540, .0125)], chrome, y, at)
    parts += [slider, knob, _along_x('holder_foot', [(-.0368, .0110), (-.0355, .0125), (-.0280, .0138), (-.0182, .0138)], violet, y, at)]
    a = np.radians(LEAN)
    ax, v, w, m = np.array([0, sin(a), cos(a)]), np.array([0, cos(a), -sin(a)]), np.array([1., 0, 0]), np.array(MOUTH)       # its axis, the way its slot looks, along the wall
    place = lambda p, q, h: tuple(m+v*p+w*q+ax*h)
    r0, r1, long = CONE
    inner = lambda h: r0+(r1-r0)*(-h/long)
    slot, looks = .0072, np.radians(-6)
    low = lambda g: -long-.016*max(0., -cos(g))**.7               # the back is longer
    def ring(u):
        gap = np.arcsin(slot/inner(-long*u))
        turns = looks+np.linspace(gap, 2*pi-gap, 44)
        o = [place((inner(low(g)*u)+WALL)*cos(g), (inner(low(g)*u)+WALL)*sin(g), low(g)*u) for g in turns]
        return o+[place(inner(low(g)*u)*cos(g), inner(low(g)*u)*sin(g), low(g)*u) for g in turns[::-1]]
    holder = K.loft('holder', [ring(u) for u in np.linspace(0, 1, 9)], violet)
    b = K.bmesh.new()
    b.from_mesh(holder.data)
    if b.calc_volume(signed=True) < 0:                       # so thin and hollow a shape is taken inside out
        holder.data.flip_normals()
    b.free()
    parts.append(holder)
    return parts


def _light_marble(path, seed=5):
    """Nearly white polished stone with faint grey veins and thin joints; one image covers 1.2 x 1.2 m."""
    from PIL import Image, ImageFilter
    n, rng = 1024, np.random.default_rng(seed)
    f = np.zeros((n, n))
    for k in range(3, 9):
        m = 2**k
        g = np.asarray(Image.fromarray(rng.normal(size=(m, m)).astype(np.float32)).resize((n, n), Image.BICUBIC))
        f += g/m**.9
    f /= f.std()
    vein = np.exp(-(np.abs(f)/.09)**1.2)*(np.roll(f, 217, 0) > .2)
    im = np.array([214, 216, 210])[None, None]-26*vein[..., None]-5*np.clip(np.roll(f, 91, 1), -2, 2)[..., None]
    im[:3], im[n//2:n//2+3], im[:, :3] = 188, 188, 188
    Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(.8)).save(path)
    return path


def _blue_granite(path, seed=8):
    """Dark blue-grey stone with a net of white veins and white joints; one image covers .6 x .6 m."""
    from PIL import Image, ImageFilter
    n, rng = 1024, np.random.default_rng(seed)
    f, h = np.zeros((n, n)), np.zeros((n, n))
    for k in range(4, 9):
        m = 2**k
        f += np.asarray(Image.fromarray(rng.normal(size=(m, m)).astype(np.float32)).resize((n, n), Image.BICUBIC))/m**.55
        h += np.asarray(Image.fromarray(rng.normal(size=(m, m)).astype(np.float32)).resize((n, n), Image.BICUBIC))/m**.8
    f, h = f/f.std(), h/h.std()
    vein = np.exp(-(np.abs(f)/.05)**1.1)
    im = np.array([46, 56, 72])[None, None]+13*np.clip(h, -2, 2)[..., None]+75*vein[..., None]*np.clip(.5+h, 0, 1)[..., None]
    im[:, :6] = 170
    Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(.7)).save(path)
    return path


@K.model
def hotel_bath(right=.224, left=-1.75, deep=2.1, top=.105, floor=-2.0, band=-1.14, rim=-1.47, wide=.76):
    """The corner of a hotel bathroom round its shower. The wall with the shower rail is y = 0, the room lies at y > 0; z = 0 is the height of the rail's upper bracket.
    Pale marble tiles, below them a band of dark blue stone down to a white bath tub along the wall at +x, white moulding under a speckled ceiling with two lamps and an air vent."""
    stone = K.material('pale_marble', rough=.14, image=_light_marble(K.TEX/'light_marble.jpg'))
    blue = K.material('blue_granite', rough=.12, image=_blue_granite(K.TEX/'blue_granite.jpg'))
    white, enamel = K.material('moulding', (.88, .87, .82), .5), K.material('tub_enamel', (.93, .94, .93), .1)
    grey = K.material('ceiling_board', (.80, .80, .75), .9)
    lamp, dark = K.material('bath_lamp', (1., .97, .90), .5, emit=30.), K.material('vent_dark', (.10, .09, .08), .8)
    floor_mat = K.material('bath_floor', (.10, .10, .11), .15)
    parts = [K.box_uv(K.box('wall_rail', (left-.12, -.12, band), (right+.12, 0, top+.05), stone), 1.2),
             K.box_uv(K.box('wall_side', (right, .0002, band), (right+.12, deep, top+.05), stone), 1.2),
             K.box_uv(K.box('band_rail', (left-.12, -.12, floor), (right+.12, .006, band-.0002), blue), .6),
             K.box_uv(K.box('band_side', (right-.006, .0062, floor), (right+.12, deep, band-.0002), blue), .6),
             K.box('wall_left', (left-.12, .0064, floor), (left, deep+.12, top+.05), K.material('bath_paint', (.80, .80, .76), .8)),
             K.box('wall_door', (left+.0002, deep+.0002, floor), (right+.12, deep+.12, top+.05), K.material('bath_paint', (.80, .80, .76), .8)),
             K.box('floor', (left+.0002, .0064, floor), (right-.0062, deep-.0002, floor+.004), floor_mat)]
    lid = K.box('ceiling', (left+.0002, .0002, top), (right-.0002, deep-.0002, top+.045), grey)
    parts.append(lid)
    mould = [(0, -.082), (.010, -.082), (.014, -.066), (.030, -.056), (.044, -.034), (.060, -.022), (.062, -.0004), (0, -.0004)]
    parts.append(K.extrude('mould_rail', [(y+.0004, top+z) for y, z in mould], left+.0006, right-.0630, white, axes='yzx'))
    parts.append(K.extrude('mould_side', [(right-.0004-y, top+z) for y, z in mould], .0006, deep-.0006, white, axes='xzy'))
    for i, (x, y) in enumerate(((-.45, 1.25), (-1.2, .75))):
        parts.append(K.revolve(f'lamp_{i}', [(0, -.0060), (.070, -.0060), (.075, -.0040), (.075, -.0004), (0, -.0004)], lamp, 40))
        K.move(parts[-1], (x, y, top))
    x0, y0 = -.36, .52
    frame = K.box('vent', (x0-.15, y0-.15, top-.010), (x0+.15, y0+.15, top-.0004), white, .003, 2)
    K.cut(frame, K.box('hole', (x0-.105, y0-.105, top-.02), (x0+.105, y0+.105, top-.003), dark))
    parts += [frame, K.box('vent_back', (x0-.1045, y0-.1045, top-.0040), (x0+.1045, y0+.1045, top-.0032), dark)]
    for k in range(11):
        parts.append(K.box(f'slat_{k}', (x0-.1045, y0-.098+.0185*k, top-.0085), (x0+.1045, y0-.090+.0185*k, top-.0045), white))
    b = right-.0065
    tub = K.box('tub', (b-wide, .0066, floor+.0045), (b, 1.66, rim), enamel, .02, 3)
    loop = lambda z, d, r: [(x, y, z) for x, y in K.rounded_rect((b-wide+d, .0066+d), (b-d, 1.66-d), r, 8)]
    K.cut(tub, K.loft('bowl',
                      [loop(rim-.42, .15, .10), loop(rim-.39, .12, .12), loop(rim-.10, .085, .10), loop(rim-.01, .070, .09), loop(rim+.01, .062, .09)],
                      enamel))
    parts.append(tub)
    return parts


@K.model
def bath_fittings(outlet=(-.087, -.020), mixer=(-.060, -1.06), soaps=((.170, -.965), (.080, -.965), (-.010, -.965))):
    """What sits on the wall round the shower rail, in the rail's coordinates: the outlet of the hose above, the mixer with its lever below, three white soap bottles with black pumps in holders.
    The hose hangs from the end of the outlet's elbow at (outlet x, .050, outlet z - .028)."""
    chrome, white = K.material('chrome', (.80, .81, .82), .10, 1.), K.material('soap_white', (.88, .88, .86), .4)
    black = K.material('soap_black', (.03, .03, .03), .4)
    ox, oz = outlet
    plate = K.move(K.revolve('outlet_plate',
                             [(0, .0003), (.032, .0003), (.032, .003), (.027, .008), (.013, .012), (.012, .050), (.010, .058), (0, .060)],
                             chrome, 44), (ox, 0, oz), (-90, 0, 0))
    spout = K.move(K.revolve('outlet_elbow', [(0, -.028), (.0100, -.028), (.0110, -.026), (.0110, -.006), (0, -.004)], chrome, 32), (ox, .048, oz))
    mx, mz = mixer
    disc = K.move(K.revolve('mixer_plate',
                            [(0, .0003), (.072, .0003), (.072, .004), (.067, .010), (.036, .016), (.030, .020), (.028, .056), (.024, .064), (0, .066)],
                            chrome, 56), (mx, 0, mz), (-90, 0, 0))
    lever = K.sweep('mixer_lever', [(mx, .050, mz-.010), (mx-.004, .070, mz-.050), (mx-.008, .085, mz-.105)],
                    [(.008*cos(t), .006*sin(t)) for t in np.linspace(0, 2*pi, 20, endpoint=False)], chrome)
    parts = [plate, spout, disc, lever]
    for i, (x, z) in enumerate(soaps):
        y = .046
        parts.append(K.move(K.revolve(f'soap_{i}', [(0, 0), (.028, 0), (.030, .002), (.030, .112), (.027, .120), (.013, .127), (0, .127)], white, 40),
                            (x, y, z)))
        parts.append(K.move(K.revolve(f'pump_{i}',
                                      [(0, .1268), (.014, .1268), (.014, .142), (.0045, .143), (.0045, .160), (.009, .161), (.009, .170), (0, .171)],
                                      black, 28), (x, y, z)))
        parts.append(K.box(f'pump_spout_{i}', (x-.004, y+.004, z+.1615), (x+.004, y+.040, z+.1695), black, .001, 1))
        parts.append(K.box(f'soap_shelf_{i}', (x-.024, .0003, z+.0300), (x+.024, y-.0295, z+.0420), chrome, .001, 1))
        parts.append(K.box(f'soap_foot_{i}', (x-.020, .0003, z-.0060), (x+.020, y+.022, z-.0003), chrome, .001, 1))
    return parts
