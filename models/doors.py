"""Things with doors, and what stands around them. Everything stands on z = 0, the floor, with its front towards -y."""
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K, textures as T
from models.furniture import drawer_front, flared_knob, laminate
from models.office import _old_brick
from models.room import ceiling, lamps


def turned(name, profile, mat, at, n=64):
    """A revolved (r, depth) section with its axis along y; depth grows towards the viewer, -y."""
    return K.move(K.revolve(name, profile, mat, n), at, (90, 0, 0))



def _washer_panel(path):
    """Printed control panel, 595 x 112 mm."""
    w, h = 2048, 384
    im = Image.new('RGB', (w, h), (13, 14, 16))
    d = ImageDraw.Draw(im)
    ink, dim = (196, 200, 204), (120, 124, 130)
    d.text((90, 190), 'Aqua', fill=ink, font=ImageFont.load_default(52), anchor='lm')
    d.line([(0, h-8), (w, h-8)], fill=(110, 112, 116), width=4)
    d.rounded_rectangle([800, 235, 880, 305], 14, outline=ink, width=5)
    d.arc([822, 252, 858, 290], -50, 230, fill=ink, width=5)
    d.line([(840, 246), (840, 268)], fill=ink, width=5)
    r = np.random.default_rng(4)
    for i in range(7):
        for j in range(3):
            x, y = 960+i*82, 110+j*72
            if i in (2, 5) and j == 2:
                d.ellipse([x, y, x+34, y+34], outline=ink, width=4)
            else:
                d.rounded_rectangle([x, y, x+28, y+22], 5, fill=ink if r.random() < .6 else dim)
            d.rectangle([x, y+32, x+26+int(r.random()*30), y+40], fill=dim)
    im.save(path, quality=94)
    return path


@K.model
def water_jug(r=.112, height=.330, red=(.74, .07, .09)):
    """Clear ten-litre jug with a red cap, a red carrying handle and a red band."""
    pet, cap = K.material('jug_pet', (.80, .855, .865), .07), K.material('jug_red', red, .35)
    prof = [(0, .010), (r*.55, .008), (r*.80, 0), (r*.95, .004), (r, .018), (r, .070), (r*.965, .076), (r*.965, .084),
            (r, .090), (r, .150), (r*.965, .156), (r*.965, .164), (r, .170)]
    prof += [(r, .205), (r*.93, .232), (r*.74, .262), (r*.46, .284), (.030, .294), (.027, .300), (0, .300)]
    jug = K.revolve('jug', prof, pet, 56)
    K.paint(jug, K.material('jug_label', (.80, .13, .15), .4), lambda c, n: .092 < c.z < .149 and abs(np.arctan2(c.x, -c.y)) < 1.0)
    lid = K.revolve('jug_cap', [(0, .2985), (.0310, .2985), (.0322, .300), (.0322, height-.006), (.0300, height-.002), (.0270, height), (0, height)], cap, 40)
    K.join(jug, lid)
    loop = K.sweep('jug_handle', K.smooth([(-.030, 0, height-.010), (-.052, 0, height+.004), (-.052, 0, height+.030),
            (-.030, 0, height+.042), (.030, 0, height+.042), (.052, 0, height+.030),
                                           (.052, 0, height+.004), (.030, 0, height-.010)], 4),
                                           K.rounded_rect((-.011, -.0035), (.011, .0035), .003, 2), cap, (0, 1, 0))
    return [K.join(jug, loop)]


@K.model
def stand_fan(height=1.12, r=.255):
    """Black pedestal fan: round foot, steel tube, motor, wire guard and three blades. It blows towards -y."""
    black, tube = K.material('fan_black', (.035, .036, .04), .35), K.material('fan_tube', (.10, .10, .11), .25, .6)
    parts = [K.revolve('fan_foot', [(0, 0), (.170, 0), (.176, .004), (.172, .014), (.120, .030), (.040, .042), (.034, .080), (0, .080)], black, 64),
             K.revolve('fan_pole', [(0, .0805), (.0125, .0805), (.0125, height-.045), (0, height-.045)], tube, 24)]
    z = height
    parts.append(turned('fan_motor',
                        [(0, -.115), (.040, -.112), (.058, -.095), (.062, -.040), (.055, -.012), (.020, -.004), (.012, .004), (0, .004)],
                        black, (0, 0, z), 36))
    for k in range(3):
        a0 = 2*pi*k/3
        pts = [(.022, -.35), (.022, .35), (r*.80, .62), (r*.90, .30), (r*.88, -.12), (r*.55, -.38)]
        blade = K.extrude(f'fan_blade_{k}', [(q*cos(a0+t), q*sin(a0+t)) for q, t in pts], .022, .0255, black, .001, 1)
        parts.append(K.move(blade, (0, 0, z), (90, 0, 0)))
    parts.append(turned('fan_hub', [(0, .0050), (.026, .0050), (.026, .034), (.018, .040), (0, .041)], black, (0, 0, z), 32))
    # The guard: hoops and bent wires, one closed solid each.
    for i, (q, y) in enumerate(((r, .020), (.050, .066), (.050, -.0305), (r*.62, .0555), (r*.62, -.022))):
        hoop = [(q+.0022*cos(2*pi*j/8), y+.0022*sin(2*pi*j/8)) for j in range(8)]
        parts.append(turned(f'fan_hoop_{i}', hoop, black, (0, 0, z), 64))
    for k in range(28):
        a = 2*pi*k/28
        line = K.smooth([(.053, .066), (r*.62, .0600), (r*.93, .044), (r+.0045, .020), (r*.93, -.006), (r*.62, -.0265), (.053, -.0305)], 2)
        w = K.sweep(f'fan_wire_{k}', [(q*cos(a), -y, q*sin(a)) for q, y, *_ in line], K.circle(.0013, 5), black, (-sin(a), 0, cos(a)))
        parts.append(K.move(w, (0, 0, z)))
    return parts


@K.model
def pedal_bin(size=(.21, .27, .36), lid=(.93, .74, .05)):
    """Black kitchen bin with a yellow lid that stands open and a yellow pedal."""
    x, y, z = size
    black, yellow = K.material('bin_plastic', (.07, .075, .08), .45), K.material('bin_lid', lid, .4)
    tub = K.loft('pedal_bin', [[(a, b, h) for a, b in K.rounded_rect((-x/2+s, -y/2+s), (x/2-s, y/2-s), .03, 5)] for h, s in ((0, .018), (z, 0))], black)
    K.cut(tub, K.loft('hollow',
                      [[(a, b, h) for a, b in K.rounded_rect((-x/2+s, -y/2+s), (x/2-s, y/2-s), .027, 5)] for h, s in ((.006, .021), (z+.01, .003))],
                      black))
    top = K.extrude('bin_top', K.rounded_rect((-x/2-.006, -.022), (x/2+.006, y-.010), .035, 5), 0, .030, yellow, .010, 3)
    return [K.bevel(tub, .0015, 2), K.move(top, (0, y/2+.0105, z+.028), (82, 0, 0)),
            K.box('pedal', (-.030, -y/2-.028, .012), (.030, -y/2+.012, .024), yellow, .004, 2)]


@K.model
def decking(length=1.7, width=.36, bend=.16, boards=5):
    """Low step of long wooden boards that run in a gentle curve along y."""
    wood = K.material('decking', rough=.55, image=T.wood(K.TEX/'wood.jpg'))
    parts, w, n = [], width/boards, 14
    for k in range(boards):
        a, b = k*w+.003, (k+1)*w-.003
        s = [i/n for i in range(n+1)]
        line = [(a+bend*t*t, length*t) for t in s]+[(b+bend*t*t, length*t) for t in s[::-1]]
        parts.append(K.box_uv(K.extrude(f'deck_{k}', line[::-1], .012, .034, wood, .003, 2), .7))
    for i, t in enumerate((.12, .5, .88)):
        x = bend*t*t
        parts.append(K.box(f'deck_rail_{i}', (x+.01, length*t-.02, 0), (x+width-.01, length*t+.02, .0118), wood, .001, 1))
    return parts


@K.model
def potted_plant(r=.040, height=.085, leaves=34, spread=.075, pot=(.88, .89, .88)):
    """Small fern-like plant in a white pot."""
    white, soil = K.material('pot_white', pot, .3), K.material('soil', (.13, .09, .06), .95)
    green = [K.material(f'leaf_{i}', c, .55) for i, c in enumerate(((.30, .47, .16), (.45, .60, .24), (.22, .38, .13)))]
    parts = [K.revolve('pot', [(0, 0), (r*.72, 0), (r*.76, .003), (r, height-.012), (r*1.04, height-.010), (r*1.04, height),
                               (r*.95, height), (r*.90, height-.014), (0, height-.014)], white, 40),
             K.revolve('soil', [(0, height-.0138), (r*.88, height-.0138), (r*.85, height-.009), (0, height-.006)], soil, 24)]
    g = np.random.default_rng(6)
    for k in range(leaves):
        a, up, out = 2.4*k+g.random()*.4, .35+.65*g.random(), spread*(.55+.6*g.random())
        l = [(.004+out*t*(1-.15*t), height-.008+up*spread*1.35*(1.55*t-.75*t*t)) for t in (0, .3, .55, .8, 1.)]
        w = (.0011, .0016, .0085, .0095, .0012)
        s = [[(p*cos(a)-sin(a)*u*v, p*sin(a)+cos(a)*u*v, z+q*.0008) for u, q in ((-1, 0), (0, 1), (1, 0), (0, -1))] for (p, z), v in zip(l, w)]
        parts.append(K.loft(f'frond_{k}', s, green[k % 3]))
    return parts


def _epoxy(path, tone):
    """Poured floor, slightly cloudy."""
    n = 1024
    f = T._noise(n, n, (6, 6), 6)
    return T._save(path, np.asarray(tone)*(.90+.20*f)[..., None])


@K.model
def loft(x0=-2.6, x1=2.6, y0=-2.6, y1=1.2, h=3.0, floor='epoxy', back='white', left='windows', right='white', lamp=1.):
    """A room of the converted factory hall: poured or boarded floor, white or brick walls, black steel windows, a folded steel ceiling. Floor at z = 0."""
    ground = dict(epoxy=lambda: K.material('epoxy', rough=.16, image=_epoxy(K.TEX/'epoxy.jpg', (.34, .44, .45))),
                  grey=lambda: K.material('epoxy_grey', rough=.22, image=_epoxy(K.TEX/'epoxy_grey.jpg', (.56, .58, .57))),
                  white=lambda: K.material('white_tiles', rough=.10, image=_epoxy(K.TEX/'white_floor.jpg', (.80, .815, .80))),
                  marble=lambda: K.material('marble', rough=.12, image=T.marble(K.TEX/'marble.jpg')),
                  planks=lambda: K.material('planks', rough=.45, image=T.planks(K.TEX/'planks.jpg')))[floor]()
    paint, black = K.material('loft_paint', (.86, .88, .875), .85), K.material('loft_window', (.055, .065, .07), .35)
    glass = K.material('loft_pane', (.80, .86, .86), .7, emit=.9)
    parts = [K.box_uv(K.box('floor', (x0-.2, y0-.2, -.1), (x1+.2, y1+.2, 0), ground), 1.5), K.box('wall_front', (x0, y0-.2, 0), (x1, y0, h), paint)]
    for name, kind, a, b, turn in (('back', back, x0, x1, None), ('left', left, y0, y1, -1), ('right', right, y0, y1, 1)):
        put = (lambda u, v: (u, y1+v)) if turn is None else (lambda u, v, t=turn: ((x1 if t > 0 else x0)+t*v, u))

        def slab(part, u0, u1, v0, v1, z0, z1, mat, r=0.):
            p, q = put(u0, v0), put(u1, v1)
            return K.box(part, (min(p[0], q[0]), min(p[1], q[1]), z0), (max(p[0], q[0]), max(p[1], q[1]), z1), mat, r, 2)
        wall = slab(f'wall_{name}', a, b, 0, .2, 0, h, paint)
        if kind == 'brick':
            wall.data.materials[0] = K.material('old_brick', rough=.5, image=_old_brick(K.TEX/'old_brick.jpg'))
            K.box_uv(wall, 1.04)
        parts.append(wall)
        if kind == 'windows':                            # tall black frames with frosted, daylit panes
            n = max(1, int((b-a)/1.55))
            for k in range(n):
                c = a+(b-a)*(k+.5)/n
                top, tag = h-.25, f'{name}_{k}'
                parts.append(slab(f'pane_{tag}', c-.67, c+.67, -.016, -.0005, .05, top-.01, glass))
                for i, u in enumerate((-.655, 0, .655)):
                    parts.append(slab(f'post_{tag}_{i}', c+u-.025, c+u+.025, -.050, -.0165, .04, top, black, .003))
                for i, z in enumerate((.065, 1.38, top-.025)):
                    for j, u in enumerate((-.6295, .0255)):
                        parts.append(slab(f'rail_{tag}_{i}{j}', c+u, c+u+.604, -.046, -.0165, z-.025, z+.025, black, .003))
    parts.append(ceiling(x0, x1, y0, y1, h))
    return parts+lamps([(x0+(x1-x0)*u, y0+(y1-y0)*v) for u, v in ((.22, .30), (.52, .30), (.80, .30), (.35, .72), (.68, .72))], h)


def _dimples(path):
    """Bright steel pressed into rows of square pyramids."""
    n = 512
    y, x = (np.mgrid[0:n, 0:n]+.5)/n*4
    a, b = x % 1-.5, y % 1-.5
    side = np.where(np.abs(a) > np.abs(b), np.where(a > 0, .70, .40), np.where(b > 0, .85, .52))
    return T._save(path, side[..., None]*np.array([.80, .84, .84]))


@K.model
def toaster_oven(gap=.0285):
    """Cream table oven, 387 x 285 x 280 mm. The origin is on the table under the middle of the door's face, which lies flush in the front.
    The glass door turns down about an axis 55 mm above the table. Its handle is a flat strap, 9 mm thick and `gap` high, bent back into the door at both ends."""
    cream, grey = K.material('oven_cream', (.90, .895, .85), .32), K.material('oven_ink', (.22, .23, .23), .5)
    liner, wire = K.material('oven_liner', (.25, .27, .27), .30, .7), K.material('oven_wire', (.66, .68, .68), .22, .9)
    L, R, D, B, TOP = -.172, .215, .280, .015, .300
    body = K.extrude('oven_body', K.rounded_rect((L, B), (R, TOP), .020, 6), 0, D, cream, .006, 3, 'xzy')
    K.cut(body, K.box('rebate', (-.1515, -.05, .0465), (.1515, .0140, .2790), cream))
    K.cut(body, K.box('cavity', (-.137, 0, .058), (.137, .245, .262), liner, .006, 2))
    parts = [body]
    back = K.box('dimples', (-.075, .2435, .105), (.110, .2455, .235),
                 K.material('oven_dimples', rough=.25, metal=.6, image=_dimples(K.TEX/'dimples.png')), .0004, 1)
    parts.append(K.box_uv(back, .092))
    for i, z in enumerate((.112, .178)):                 # wire shelves on ledges
        rods = [((-.1362, y), (.1362, y)) for y in (.022, .232)]+[((x, .0235), (x, .2305)) for x in np.linspace(-.118, .118, 13)]
        for j, ((xa, ya), (xb, yb)) in enumerate(rods):
            rod = K.sweep(f'shelf_{i}_{j}', [(xa, ya, z), (xb, yb, z)], K.circle(.0021 if j < 2 else .0013, 8), wire, (0, 0, 1))
            parts.append(rod)
        for s in (-1, 1):
            parts.append(K.box(f'ledge_{i}{s}', (s*.134-.0032, .015, z-.0050), (s*.134+.0032, .24, z-.0024), liner))
    for i, (y, z) in enumerate(((.075, .078), (.185, .078), (.075, .247), (.185, .247))):
        parts.append(K.move(K.revolve(f'heater_{i}', [(0, -.1368), (.0040, -.1368), (.0040, .1368), (0, .1368)],
                                      K.material('oven_heater', (.42, .40, .38), .5), 16), (0, y, z), (0, 90, 0)))
    # Controls in a column on the right.
    knob = [(0, -.002), (.0195, -.002), (.0205, .001), (.0205, .003), (.0185, .006), (.0175, .019), (.0160, .0205), (0, .0205)]
    scale = K.material('oven_scale', rough=.35, image=_oven_scale(K.TEX/'oven_scale.png'))
    for i, z in enumerate((.234, .165, .097)):
        k = K.revolve(f'oven_knob_{i}', knob, cream, 48)
        K.join(k, K.box('grip', (-.0040, -.0165, .012), (.0040, .0165, .0270), cream, .0018, 3))
        parts.append(K.move(K.move(k, rot=(0, 0, (20, -35, 0)[i])), (.183, -.0008, z), (90, 0, 0)))
        parts.append(K.fit_uv(K.box(f'oven_scale_{i}', (.183-.0300, -.0004, z-.0300), (.183+.0300, .002, z+.0300), scale),
                              (.183-.0300, z-.0300), (.183+.0300, z+.0300), (0, 2)))
    parts.append(turned('oven_light', [(0, -.002), (.0055, -.002), (.0055, .0015), (.0040, .0030), (0, .0035)],
                        K.material('oven_red', (.62, .08, .07), .15), (.183, 0, .046), 24))
    for i, (x, y) in enumerate(((L+.035, .035), (R-.035, .035), (L+.035, D-.035), (R-.035, D-.035))):
        parts.append(K.move(K.revolve(f'oven_foot_{i}', [(0, 0), (.011, 0), (.0125, .002), (.0130, .0148), (0, .0148)],
                                      K.material('rubber', (.07, .07, .075), .8), 24), (x, y, 0)))
    # Door in its own frame, around the hinge at y = 10 mm, z = 55 mm. It opens towards -y by turning about +x.
    hy, hz = .010, .055
    y0, z0, z1 = -hy, .0485-hz, .2770-hz
    clear, pale = K.material('oven_glass', (.085, .10, .105), .04), K.material('oven_glass_inside', (.50, .57, .56), .06)
    door = K.box('door', (-.150, y0+.0015, z0), (.150, y0+.0075, z1-.004), clear)
    K.paint(door, pale, lambda c, n: n.y > .9)
    K.join(door, K.box('rail', (-.150, y0, z1-.030), (.150, y0+.0125, z1), cream, .003, 3))
    K.join(door, K.box('sill', (-.150, y0+.0004, z0), (.150, y0+.0125, z0+.010), cream, .002, 2))
    for s in (-1, 1):                                    # corner pieces inside, that hold the glass
        K.join(door, K.box('corner', (s*.137-.013, y0+.004, z1-.050), (s*.137+.013, y0+.0125, z1-.020), cream, .003, 2))
    x, out, zc = .1135, -.0320, .2655-hz
    bend = [(-x, y0+.004), (-x, y0-.008), (-x+.003, y0+out*.55), (-x+.012, y0+out*.85), (-x+.027, y0+out),
            (0, y0+out-.0005), (x-.027, y0+out), (x-.012, y0+out*.85), (x-.003, y0+out*.55), (x, y0-.008), (x, y0+.004)]
    strap = K.sweep('strap', [(p.x, p.y, zc) for p in K.smooth([(a, b, 0) for a, b in bend], 5)],
                    K.rounded_rect((-gap/2, -.0045), (gap/2, .0045), .0022, 3), cream, (0, 0, 1))
    K.paint(strap, K.material('oven_chrome', (.80, .81, .82), .16, 1.), lambda c, n: abs(c.x) < x-.004 and n.y < -.35 and abs(n.z) < .3)
    K.join(door, strap)
    return parts+[door], {'door': K.hinged(door, (0, hy, hz), (0., 1.63), 0., (1., 0., 0.))}


def _oven_scale(path):
    """Ring of marks that grow thicker around a knob."""
    im = Image.new('RGB', (1024, 1024), (229, 228, 217))
    d = ImageDraw.Draw(im)
    for k in range(17):
        a, w = np.radians(-215+k*15.5), 2.0+k*.30
        d.arc([62, 62, 962, 962], np.degrees(a)-w, np.degrees(a)+w, fill=(58, 60, 60), width=52 if k > 7 else 34)
    im.resize((512, 512), Image.LANCZOS).save(path)
    return path


def _hammered(path):
    """Dark sheet with a fine orange-peel grain."""
    f = T._noise(1024, 1024, (90, 90), 4)
    return T._save(path, np.array([.060, .066, .068])*(.7+.6*f)[..., None])


@K.model
def larder_fridge(width=.535, depth=.345, height=1.24, lip=.0058):
    """Slim black refrigerator. The origin is on the floor under the middle of the door's face. The door is hinged on the right; its frame holds a
    mirror-like pane, and its left edge has a grip slot behind a lip `lip` thick, 0.94 to 1.10 m above the floor."""
    W, x0, x1 = width/2, -width/2, width/2
    skin = K.material('fridge_skin', rough=.38, image=_hammered(K.TEX/'hammered.png'))
    gloss, inner = K.material('fridge_gloss', (.016, .020, .022), .07), K.material('fridge_inner', (.060, .066, .070), .32)
    seal = K.material('fridge_seal', (.09, .095, .10), .65)
    y0 = .050                                            # front of the cabinet; the door fills 0 to 44 mm, its seal the rest
    body = K.box('fridge_body', (x0, y0, .030), (x1, depth, height), skin, .004, 2)
    K.cut(body, K.box('cavity', (x0+.055, 0, .10), (x1-.055, depth-.040, height-.026), inner, .012, 3))
    K.paint(body, inner, lambda c, n: n.y < -.9 and x0+.012 < c.x < x1-.012)
    K.box_uv(body, .22)
    parts = [body, K.box('fridge_plinth', (x0+.02, y0+.02, 0), (x1-.02, depth-.02, .0298), seal, .002, 1)]
    for i, z in enumerate((.36, .62, .86, 1.065)):       # glass shelves with a bright front strip, on pegs
        parts.append(K.box(f'fridge_shelf_{i}', (x0+.0555, y0+.030, z-.005), (x1-.0555, depth-.0405, z),
                           K.material('shelf_glass', (.20, .24, .24), .06), .001, 1))
        parts.append(K.box(f'shelf_strip_{i}', (x0+.0555, y0+.022, z-.009), (x1-.0555, y0+.0298, z+.003),
                           K.material('shelf_strip', (.62, .60, .48), .3), .001, 1))
    parts.append(K.box('fridge_drawer', (x0+.058, y0+.030, .102), (x1-.058, depth-.045, .29), inner, .008, 2))
    parts.append(K.box('yellow_tub', (x0+.075, y0+.055, 1.0652), (x0+.215, y0+.175, 1.128), K.material('yellow_tub', (.80, .76, .42), .45), .006, 3))
    hx, hy = x1-.029, .0561
    parts.append(K.box('hinge_plate', (hx-.030, .012, height+.0085), (x1-.004, y0+.070, height+.0125), gloss, .001, 1))
    parts.append(K.box('hinge_block', (hx-.024, y0+.014, height-.001), (x1-.008, y0+.066, height+.0083), gloss, .001, 1))
    # The door around its hinge.
    a, b = x0+.006-hx, x1-hx
    z0, z1 = .036, height+.004
    outline = [(a, -hy+.0035), (a+.0015, -hy+.0012), (a+.006, -hy), (b-.004, -hy), (b, -hy+.004), (b, .022-hy),
               (b-.016, .044-hy), (a+.003, .044-hy), (a, .041-hy)]
    door = K.extrude('door', outline, z0, z1, gloss, .0025, 2)
    pane = K.material('fridge_pane', (.040, .052, .054), .015)
    K.cut(door, K.box('window', (a+.066, -hy+.006, z0+.075), (b-.050, .06, z1-.060), gloss, .004, 2))
    K.paint(door, pane, lambda c, n: n.y < -.99)
    K.paint(door, K.material('fridge_pane_inside', (.42, .46, .45), .03), lambda c, n: n.y > .9 and c.y < -hy+.010)
    K.cut(door, K.box('slot', (a-.02, -hy+lip, .938), (a+.052, -hy+.038, 1.100), gloss, .006, 3))
    rim = K.box('gasket', (a+.010, .0435-hy, z0+.012), (b-.020, .0490-hy, z1-.018), seal, .001, 1)
    K.cut(rim, K.box('open', (a+.026, -.1, z0+.028), (b-.036, .1, z1-.034), seal))
    K.join(door, rim)
    return parts+[door], {'door': K.hinged(door, (hx, hy, 0), (0., 1.9), 0.)}


def _zigzag(path, light=(.80, .81, .80), dark=(.16, .18, .18), n=8):
    """Woven stripes with stepped edges."""
    y, x = (np.mgrid[0:1024, 0:1024]+.5)/1024
    s = (x*n+.16*np.abs((np.floor(y*64)/64*16) % 1-.5)) % 1
    return T._save(path, np.where((s < .42)[..., None], dark, light)*(.92+.1*T._noise(1024, 1024, (60, 60), 3))[..., None])


def _cushion(name, size, mat, at, rot, n=16):
    """Stuffed square cushion: thin at the seam, thick in the middle."""
    w, h, t = size
    s = []
    for v in np.linspace(-1, 1, 11):
        k = (1-abs(v)**2.2)**.5 if abs(v) < 1 else 0.
        r = .72+.28*k**.8
        s.append([(x*r, y*r, v*t/2) for x, y in K.rounded_rect((-w/2, -h/2), (w/2, h/2), min(w, h)*.12, 6)])
    return K.move(K.loft(name, s, mat), at, rot)


@K.model
def striped_sofa(width=2.0, depth=.90):
    """Orange three-seater with a striped throw on the seat, a dark one over the back and three cushions. The origin is on the floor under the middle of its front."""
    cloth, dark = K.material('sofa_cloth', (.83, .50, .17), .8), K.material('sofa_leg', (.05, .05, .055), .4)
    w = width/2
    parts = [K.box('sofa_base', (-w, .02, .13), (w, depth, .30), cloth, .02, 3),
             K.box('sofa_seat', (-w+.125, 0, .302), (w-.125, depth-.20, .42), cloth, .035, 4),
             K.move(K.box('sofa_back', (-w+.125, -.09, -.13), (w-.125, .09, .33), cloth, .06, 5), (0, depth-.10, .435), (-6, 0, 0))]
    for i, s in enumerate((-1, 1)):
        parts.append(K.box(f'sofa_arm_{i}', (min(s*(w-.123), s*w), .0, .302), (max(s*(w-.123), s*w), depth, .60), cloth, .045, 5))
    for i, (x, y) in enumerate(((-w+.1, .09), (w-.1, .09), (-w+.1, depth-.09), (w-.1, depth-.09))):
        parts.append(K.move(K.revolve(f'sofa_leg_{i}', [(0, 0), (.010, 0), (.014, .1295), (0, .1295)], dark, 16), (x, y, 0)))
    throw = K.box('throw', (-w+.13, -.012, .4205), (w-.13, depth-.205, .432), K.material('throw', rough=.95, image=_zigzag(K.TEX/'throw.png')), .004, 2)
    parts += [K.box_uv(throw, .62), K.box('throw_hem', (-w+.13, -.013, .335), (w-.13, -.0005, .4200), K.material('throw_hem', (.62, .63, .63), .95), .004, 2)]
    drape = K.move(K.box('drape', (-w+.16, -.006, -.12), (w-.16, .004, .345),
                         K.material('drape', rough=.95, image=_zigzag(K.TEX/'drape.png', (.16, .18, .18), (.19, .21, .21), 5)),
                         .003, 2), (0, depth-.200, .440), (-6, 0, 0))
    parts.append(K.box_uv(drape, .8))
    for i, (x, size, turn, lean) in enumerate(((-.62, (.40, .24, .10), 0, 60), (-.08, (.60, .42, .15), -6, 62), (.52, (.52, .42, .15), 5, 66))):
        parts.append(_cushion(f'cushion_{i}', size, cloth, (x, depth-.36+.02*i, .432+size[1]*.47), (lean, 0, turn)))
    return parts


@K.model
def white_unit(size=(.95, .45, .82), doors=3):
    """Low white cupboard on short legs, doors towards -y."""
    w, d, h = size
    white, dark = K.material('unit_white', (.86, .87, .87), .4), K.material('unit_steel', (.5, .52, .53), .3, .8)
    parts = [K.box('unit_body', (-w/2, .018, .10), (w/2, d, h), white, .002, 1),
             K.box('unit_top', (-w/2-.01, -.004, h+.0002), (w/2+.01, d+.004, h+.026), white, .003, 2)]
    for i in range(doors):
        a = -w/2+w*i/doors
        parts += [K.box(f'unit_door_{i}', (a+.002, 0, .104), (a+w/doors-.002, .0178, h-.003), white, .002, 1),
                  K.box(f'unit_pull_{i}', (a+w/doors-.035, -.020, h-.22), (a+w/doors-.025, -.0002, h-.10), dark, .002, 1)]
    for i, (x, y) in enumerate(((-w/2+.05, .06), (w/2-.05, .06), (-w/2+.05, d-.05), (w/2-.05, d-.05))):
        parts.append(K.box(f'unit_leg_{i}', (x-.018, y-.018, 0), (x+.018, y+.018, .0998), white, .002, 1))
    return parts


@K.model
def partition(length=2.6, height=2.9, t=.07):
    """Free-standing pale green wall along y, from y = 0 towards -y, with a dark end strip."""
    return [K.box('partition', (0, -length, 0), (t, -.0125, height), K.material('partition', (.70, .755, .715), .6)),
            K.box('partition_end', (-.004, -.0122, 0), (t+.004, 0, height), K.material('loft_window', (.055, .065, .07), .35), .002, 1)]


def _locker_door(name, w, h, pull, key=True, solid=False):
    """Folded steel door: x from 0 to w, z from -h to 0, its face at y = 0, free edge on the left. The chrome pull, `pull` = (distance from the free edge,
    width, height), is a pocket with an overhanging left flange. Below it is the lock, at the bottom are ten slots."""
    grey, dark = K.material('locker_grey', (.47, .52, .495), .42), K.material('locker_dark', (.05, .055, .055), .6)
    chrome, black = K.material('locker_chrome', (.83, .84, .84), .20, 1.), K.material('key_black', (.03, .03, .032), .4)
    door = K.box(name, (0, 0, -h), (w, .017, 0), grey, .0015, 2)
    a, b, top, bot = pull[0], pull[0]+pull[1], -.141, -.141-pull[2]
    if not solid:                                        # hollow behind, apart from the box of the pull
        back = K.box('tray', (.020, .0035, -h+.020), (w-.020, .03, -.020), grey, .002, 2)
        K.cut(back, K.box('pull_box', (0, 0, bot-.006), (b+.006, .0162, top+.006), grey, .002, 2))
        K.cut(door, back)
        K.join(door, K.box('pull_back', (a-.0015, .0100, bot+.002), (b+.004, .0245, top-.002), grey, .002, 2))
    for i in range(5):                                   # louvre slots
        for j in range(2):
            x, z = w-.098+j*.036, -h+.040+i*.0105
            K.cut(door, K.box('slot', (x, -.01, z), (x+.028, .0025, z+.0030), dark))
    K.join(door, K.box('plate', (a, -.0012, bot), (b, .004, top), chrome, .0010, 2))
    lo, hi = bot+.009, top-.009
    pocket = K.box('pocket', (a+.0025, .0030, lo), (b-.003, .0145 if solid else .0215, hi), chrome, .002, 2)
    m, b = a+pull[1]*.28, b-.003                         # the mouth widens towards the front, so a finger finds its way in
    K.join(pocket, K.loft('mouth', [[(x, y, z) for x, z in K.rounded_rect((m-e, lo-e), (b, hi+e), .004, 4)[::-1]] for y, e in ((-.01, .0030),
            (-.0012, .0030), (.0016, 0), (.006, 0))], chrome))
    K.cut(door, pocket)
    x, z = a+pull[1]*.5, bot-.030
    lock = turned('lock', [(0, -.004), (.0095, -.004), (.0095, .0020), (.0080, .0032), (0, .0032)], chrome, (x, 0, z), 28)
    K.join(door, lock)
    parts = [door]
    if key:
        parts.append(K.box(name+'_key', (x-.0012, -.0140, z-.0040), (x+.0012, -.0034, z+.0040), chrome, .0004, 1))
        parts.append(K.move(K.extrude(name+'_key_head', K.rounded_rect((-.0105, -.0245), (.0105, .0045), .008, 5), -.0035, .0035, black, .0015, 2),
                            (x, -.0181, z), (90, 0, 0)))
    return parts


@K.model
def locker_bank(door=(.258, .403), pitch=(.293, .447), pull=(.014, .038, .106), moving=(2, 3), q0=0., ajar=None, depth=.42, label=True, also=None):
    """Grey steel lockers, three columns by four rows, 0.90 x 1.80 m. The origin is on the floor under the middle of the front. `moving` (column, row from
    the top left, counted from 1) has a hinged door; `ajar` is {(column, row): degrees} of others that stand open. All doors are hinged on their right.
    also: another (column, row) with a door that moves (joint `other`)."""
    ajar = {tuple(int(v) for v in k.split()): a for k, a in (ajar or {}).items()}
    grey, inside = K.material('locker_grey', (.47, .52, .495), .42), K.material('locker_inside', (.38, .42, .395), .5)
    W, H, (dw, dh), (px, pz) = .45, 1.80, door, pitch
    body = K.box('lockers', (-W, 0, 0), (W, depth, H), grey, .002, 2)
    parts, moved, joints = [body], [], {}
    swings = {tuple(moving): 'door', **({tuple(also): 'other'} if also else {})}
    for c in range(1, 4):
        for r in range(1, 5):
            x, z, gap = (c-2)*px-dw/2, 1.772-pz*(r-1), .0012
            empty = (c, r) in swings or (c, r) in ajar
            K.cut(body, K.box('pocket', (x-gap, -.01, z-dh-gap), (x+dw+gap, .0182, z+gap), grey))
            tag = f'door_{c}{r}'
            leaf = _locker_door(swings.get((c, r), tag), dw, dh, pull, key=not empty and (c+r) % 5 != 0, solid=not empty)
            if empty:                                    # what one sees behind an open door: a sheet steel box with one shelf
                K.cut(body, K.box('inside', (x+.010, 0, z-dh+.010), (x+dw-.010, depth-.004, z-.010), inside, .002, 1))
                parts.append(K.box('locker_shelf_'+tag, (x+.0104, .030, z-dh*.52-.018), (x+dw-.0104, depth-.0045, z-dh*.52), grey, .002, 2))
            hinge = (x+dw+.003, .002, z)
            if (c, r) in swings:
                moved.append(K.move(leaf[0], (-dw-.003, -.002, 0)))
                joints[swings[c, r]] = K.hinged(moved[-1], hinge, (0., 2.0), q0)
            elif empty:
                parts += [K.move(K.move(o, (-dw-.003, -.002, 0)), hinge, (0, 0, ajar[c, r])) for o in leaf]
            else:
                parts += [K.move(o, (x, .0005, z)) for o in leaf]
    if label:                                            # a notice taped over the middle column
        parts.append(K.box('notice', (-.095, -.0016, 1.690), (.075, .0002, 1.765), K.material('notice', (.90, .90, .92), .7, image=None), .0002, 1))
    return parts+moved, joints


@K.model
def clothes_rail(width=1.1, height=1.55):
    """Black tube rail with a few garments: each one a thick folded cloth on a hanger."""
    black = K.material('rail', (.05, .05, .055), .35)
    parts = [K.sweep('rail', [tuple(p) for p in K.smooth([(-width/2, 0, .02), (-width/2, 0, height-.08),
            (-width/2+.06, 0, height), (width/2-.06, 0, height), (width/2, 0, height-.08),
            (width/2, 0, .02)], 5)], K.circle(.011, 12), black, (0, 1, 0))]
    for i, s in enumerate((-1, 1)):
        parts.append(K.box(f'rail_foot_{i}', (s*width/2-.014, -.24, 0), (s*width/2+.014, .24, .019), black, .003, 2))
    wear = (((.80, .68, .68), .82, .115), ((.33, .35, .38), .74, .10), ((.42, .44, .47), .70, .09),
            ((.03, .30, .17), .78, .10), ((.12, .12, .14), .66, .09), ((.72, .60, .42), .30, .06))
    g = np.random.default_rng(3)
    for i, (rgb, long, thick) in enumerate(wear):
        cx, loops = -width/2+.13+.155*i, []
        for k, v in enumerate(np.linspace(0, 1, 9)):
            half, t = .055+.185*min(1, 4*v)**.7+.03*v, thick*(.12+.88*min(1, 2*v))
            loops.append([(cx+t/2*sin(a)*(1+.28*v*sin(9*a+i)), half*cos(a)*(1+.05*v*sin(7*a)),
                           height-.075-long*v-.01*sin(5*a)*v) for a in np.linspace(0, 2*pi, 56, endpoint=False)])
        parts.append(K.loft(f'garment_{i}', loops, K.material(f'garment_{i}', rgb, .95)))
        parts.append(K.sweep(f'hanger_{i}', [tuple(p) for p in K.smooth([(cx, 0, height-.074), (cx, 0, height-.035),
                (cx, .016, height-.022), (cx, .020, height+.003), (cx, 0, height+.0145),
                (cx, -.016, height+.006)], 4)], K.circle(.0018, 6), black, (1, 0, 0)))
    return parts


@K.model
def water_dispenser(q0=0., bottle=True):
    """White upright water dispenser, 310 x 345 x 830 mm, with a jug upside down on top. The origin is on the floor under the middle of its front.
    The lower door is 27 mm thick, lies on the cabinet's front, which is 27 mm behind y = 0, and is hinged on the left inside its thickness."""
    white, shade = K.material('dispenser', (.86, .885, .885), .22), K.material('dispenser_shade', (.74, .77, .775), .3)
    dark = K.material('dispenser_dark', (.10, .11, .11), .5)
    steel, red = K.material('dispenser_tap', (.72, .75, .75), .25, .5), K.material('dispenser_red', (.78, .08, .07), .35)
    blue = K.material('dispenser_blue', (.20, .48, .70), .35)
    W, D, H, y0 = .155, .345, .820, .0275
    body = K.loft('dispenser', [[(x, y, z) for x, y in K.rounded_rect((-W+e, y0+f), (W-e, D), .016, 6)] for z, e, f in ((.022, 0, 0), (.372, 0, 0))], white)
    head = K.loft('head', [[(x, y, z) for x, y in K.rounded_rect((-W+e, f), (W-e, D-e), .040-e*.3, 8)] for z, e, f in ((.3715, .004, .006),
            (.380, 0, 0), (.770, 0, 0), (.796, .004, .010), (.812, .014, .026), (.820, .030, .048))], white)
    K.join(body, head)
    niche = K.loft('niche', [[(-w, y, z0), (w, y, z0), (w, y, z1),
                              (-w, y, z1)] for y, w, z0, z1 in ((-.02, .110, .424, .722), (.02, .106, .424, .716),
                              (.125, .088, .424, .690))], shade)
    K.cut(body, K.bevel(niche, .010, 3))
    K.cut(body, K.box('cupboard', (-.128, 0, .058), (.128, D-.03, .350), shade, .006, 2))
    K.cut(body, K.move(K.revolve('socket', [(0, 0), (.036, 0), (.046, .040), (.046, .2), (0, .2)], shade, 40), (0, .180, .740)))
    parts = [body]
    # The grille of the drip tray, a half round that reaches out of the niche.
    rim = [(.100*cos(a), .080-.080*sin(a)*1.02) for a in np.linspace(pi, 0, 33)]
    tray = K.extrude('drip_tray', [(x, y) for x, y in rim][::-1], .4245, .4325, white, .002, 2)
    for i in range(6):
        y = .012+.0115*i
        w = .100*max(.05, 1-((.080-y)/.0816)**2)**.5-.010
        K.cut(tray, K.box('slot', (-w, y, .4275), (w, y+.0055, .44), dark))
    parts.append(tray)
    for i, (x, col) in enumerate(((-.040, red), (.040, blue))):
        tap = K.revolve(f'tap_{i}', [(0, .588), (.0085, .588), (.0100, .592), (.0100, .640), (.0125, .642), (.0125, .660), (0, .662)], steel, 24)
        K.move(tap, (x, .062, 0))
        K.join(tap, K.move(K.revolve('arm', [(0, 0), (.0095, 0), (.0095, .066), (0, .066)], steel, 20), (x, .062, .628), (-90, 0, 0)))
        parts.append(tap)
        parts.append(K.box(f'tap_lever_{i}', (x-.0095, .028, .6625), (x+.0095, .078, .6705), col, .003, 2))
    parts.append(K.box('tap_plate', (-.066, .1130, .585), (.066, .1185, .600), shade, .001, 1))
    sticker = K.material('dispenser_sticker', rough=.45, image=_no_children(K.TEX/'dispenser_sticker.png'))
    parts.append(K.fit_uv(K.box('sticker', (-.046, .1105, .470), (-.018, .1125, .528), sticker, .0002, 1), (-.046, .470), (-.018, .528), (0, 2)))
    for x in (-W+.05, W-.05):
        for y in (.09, D-.05):
            parts.append(K.move(K.revolve(f'dispenser_foot_{x:.1f}{y:.1f}', [(0, 0), (.016, 0), (.018, .003), (.018, .0218), (0, .0218)], dark, 20),
                                (x, y, 0)))
    if bottle:
        jug = water_jug(r=.120, height=.350, red=(.70, .10, .16))[0]
        parts.append(K.move(jug, (0, .180, .752+.350+.044), (180, 0, 0)))
    hx, hy, w = -.1470, .0147, .3045                    # hinge line, then the door's free edge
    outline = [(-.0085, -hy+.010), (-.0055, -hy+.0030),
               (.0015, -hy)]+[(w-.012+.012*sin(a), -hy+.012-.012*cos(a)) for a in np.linspace(0, pi/2, 8)]+[(w, .0268-hy-.002),
               (w-.002, .0268-hy), (-.0065, .0268-hy), (-.0085, .0248-hy)]
    door = K.extrude('door', outline, .046, .366, white, .003, 3)
    K.cut(door, K.box('back', (.016, .0060-hy, .064), (w-.022, .04, .348), shade, .003, 2))
    return parts+[door], {'door': K.hinged(door, (hx, hy, 0), (0., 1.9), q0, (0., 0., -1.))}


def _no_children(path):
    """Red warning label: a bar on top, a crossed-out ring, two lines of small print."""
    im = Image.new('RGB', (280, 580), (226, 233, 232))
    d = ImageDraw.Draw(im)
    red = (205, 40, 32)
    d.rectangle([0, 0, 280, 170], fill=red)
    d.rectangle([60, 70, 220, 100], fill=(240, 235, 230))
    d.ellipse([55, 215, 225, 385], outline=(120, 90, 88), width=20)
    d.line([85, 245, 195, 355], fill=(120, 90, 88), width=18)
    for y in (440, 510):
        d.rectangle([20, y, 260, y+36], fill=red)
    im.save(path)
    return path


@K.model
def glazed_hutch(q0=0., clutter=True):
    """White desk with a hutch, 1.00 x 1.85 m. The origin is on the floor under the hinge line of the glazed door on the left of the hutch. The door is
    18.5 mm thick, reaches 286 mm from the hinge line, 10 mm behind it, and has a brass ball knob 264 mm from it, 1.548 m above the floor."""
    white, black, brass = laminate(), K.material('slide_black', (.05, .05, .055), .4, .5), K.material('brass', (.83, .65, .33), .24, 1.)
    steel, reed = K.material('cup_hinge', (.62, .63, .64), .28, .9), K.material('reeded_glass', (.60, .63, .63), .12)
    f, L, R, TOP, H, mid, half = .010, -.006, .994, .745, 1.850, 1.216, 1.530      # f: the door's face behind the hinge line
    front, deep, t = f+.0190, .215, .016
    # Desk: top, a pedestal with three drawers, a side, a wide drawer over the knee space.
    e = front-.360
    back = front+deep
    parts = [K.box('desk_top', (L-.002, e, TOP-.025), (R+.002, back, TOP), white, .0016, 3),
             K.box('pedestal', (L+.005, e+.022, .045), (.350, back-.02, TOP-.0252), white, .001, 2),
             K.box('plinth', (L+.013, e+.050, 0), (.342, back-.03, .0448), white, .002, 2),
             K.box('side', (R-.024, e+.020, 0), (R-.006, back-.02, TOP-.0252), white, .001, 2),
             K.box('back', (.3505, back-.080, .32), (R-.0245, back-.064, TOP-.0252), white, .001, 2),
             K.box('drawer_box', (.372, e+.030, .612), (R-.046, back-.12, .700), white, .001, 2)]
    for i in range(3):
        z0, z1 = .0480+.2230*i, .2690+.2230*i
        d = K.move(drawer_front(f'small_front_{i}', L+.010, .346, z0, z1, white, .045, .040, .012), (0, e+.0215, 0))
        parts.append(K.join(d, flared_knob('small_knob', (.170, e+.0067, (z0+z1)/2))))
    d = K.move(drawer_front('wide_front', .354, R-.010, .600, .7165, white, .048, .024, .010), (0, e+.0215, 0))
    parts.append(K.join(d, flared_knob('wide_knob', (.669, e+.0067, .658))))
    # Hutch: one carcass with bays cut into it. Under the cupboards on the left it is open to the wall.
    x1, x2, x3, x4, x5, x6 = L+t, .284-.008, .284+.008, .714-.017, .714+.017, R-t
    hut = K.box('hutch', (L, front, TOP+.0003), (R, back, H), white)
    for a, b, c, d in ((x1, x4, TOP+.022, mid-t/2), (x5, x6, TOP+.022, .985), (x5, x6, 1.001, mid-t/2)):
        K.cut(hut, K.box('bay', (a, front-.1, c), (b, back+.1, d), white))
    for a, b in ((x1, x2), (x3, x4), (x5, x6)):
        for c, d in ((mid+t/2, half-t/2), (half+t/2, H-t)):
            K.cut(hut, K.box('bay', (a, front-.1, c), (b, back-.010, d), white))
    K.cut(hut, K.box('seam', (.7132, front-.1, TOP+.02), (.7148, front+.012, H+.1), black))
    for a, b in ((x4, -1), (x6, -1), (x3, 1), (x5, 1)):  # drilled holes for shelf pegs
        for z in (1.36, 1.43, 1.66, 1.73):
            K.cut(hut, K.move(K.revolve('peg_hole', [(0, -.004), (.0026, -.004), (.0026, .02), (0, .02)], black, 10), (a, front+.060, z), (0, 90*b, 0)))
    parts.append(K.bevel(hut, .001, 2))
    zs = 1.33, 1.76
    for i, z in enumerate(zs):                           # cup hinges on the cabinet's side
        parts.append(K.join(K.box(f'hinge_plate_{i}', (x1+.0002, front+.024, z-.022), (x1+.0035, front+.046, z+.022), steel, .001, 2),
                            K.box('hinge_arm', (x1+.0030, front+.006, z-.0065), (x1+.0120, front+.062, z+.0065), steel, .002, 2)))
    if clutter:                                          # a wooden tray with compartments, a clip lamp, a dark case
        wood = K.material('tray_wood', (.30, .13, .07), .4)
        tray = K.box('wood_tray', (x1+.020, front+.030, mid+t/2+.0002), (x2-.020, back-.030, mid+t/2+.075), wood, .002, 2)
        for a, b in ((0, .30), (.36, .62), (.68, .96)):
            w = x2-x1-.040
            K.cut(tray, K.box('hole', (x1+.028+w*a*.98, front+.038, mid+t/2+.008), (x1+.020+w*b*.98, back-.038, 2), wood))
        parts += [tray, K.move(K.revolve('ring_lamp', [(.021, -.004), (.030, -.004), (.030, .004), (.021, .004)],
                K.material('lamp_white', (.88, .89, .88), .3), 40), (.52, back-.040, mid+t/2+.0302), (90, 0, 0)),
                  K.box('dark_case', (.80, front+.020, mid+t/2+.0002), (.93, front+.075, mid+t/2+.022),
                        K.material('case_dark', (.06, .06, .065), .45), .004, 3)]
    # The door around the hinge line.
    a, b, y0, y1, z0, z1 = -.004, .286, f, f+.0185, mid-.007, H-.001
    door = K.box('door', (a, y0, z0), (b, y1, z1), white)
    u, v, n, m = a+.046, b-.046, 28, 1.560
    wave = [(v+(u-v)*k/n, m+.012*cos(2*pi*3*k/n)) for k in range(n+1)]
    r = (v-u)/2
    arch = [((u+v)/2+r*cos(pi*k/n), z1-.045-r+r*sin(pi*k/n)) for k in range(n+1)]
    for o in ([(u, z0+.055), (v, z0+.055), *[(x, z-.017) for x, z in wave]], [*[(x, z+.017) for x, z in wave[::-1]], *arch]):
        K.cut(door, K.extrude('pane', o, y0-.05, y1+.05, white, axes='xzy'))
    K.cut(door, K.box('rebate', (u-.008, y0+.0100, z0+.047), (v+.008, y1+.01, z1-.036), white))
    K.bevel(door, .0016, 2)
    n, ribs = 30, []
    for k in range(n):
        ribs += [(u-.0075+(v-u+.015)*(k+s)/n, y0+.0125-.0018*sin(pi*s)) for s in (0, .25, .5, .75)]
    K.join(door, K.extrude('reeded_glass', ribs+[(v+.0075, y0+.0125), (v+.0085, y0+.0160), (u-.0085, y0+.0160)], z0+.0465, z1-.0355, reed))
    knob = [(0, -.003), (.0045, -.003), (.0042, .0050), (.0050, .0068), (.0071, .0092), (.0080, .0125), (.0079, .0150),
            (.0066, .0182), (.0042, .0200), (0, .0206)]
    K.join(door, turned('knob', knob, brass, (.264, y0, 1.548), 40))
    for z in zs:
        K.join(door, turned('hinge_cup', [(0, -.0030), (.0165, -.0030), (.0165, .0030), (0, .0030)], steel, (.028, y1, z), 28))
    return parts+[door], {'door': K.hinged(door, (0, 0, 0), (0., 1.9), q0, (0., 0., -1.))}


@K.model
def flip_bin(size=(.20, .28, .30), rgb=(.86, .86, .83)):
    """Open rectangular bin with a dark bag folded over its inside; also a pail for kitchen waste."""
    x, y, z = size
    white, bag = K.material('flip_bin_%02x%02x%02x' % tuple(int(c*255) for c in rgb), rgb, .4), K.material('bin_bag', (.045, .05, .045), .35)
    tub = K.loft('flip_bin', [[(a, b, h) for a, b in K.rounded_rect((-x/2+s, -y/2+s), (x/2-s, y/2-s), .035, 6)] for h, s in ((0, .020),
            (.004, .017), (z-.012, .002), (z-.011, -.002), (z, -.002))], white)
    K.cut(tub, K.loft('hollow',
                      [[(a, b, h) for a, b in K.rounded_rect((-x/2+s, -y/2+s), (x/2-s, y/2-s), .032, 6)] for h, s in ((z*.35, .016), (z+.01, .003))],
                      bag))
    return [tub]


@K.model
def rocker_switch(q0=.218, on_edge=False):
    """Switch in a lamp's cord, 60 x 23 x 14 mm: the housing is fixed, the rocker turns by 12.5 degrees either way and stays where friction holds it.
    Origin on the table under its middle, long side along x. The rocker's end at -x stands 5 mm out while the angle is positive. on_edge: it stands on
    its long side and the rocker faces -y."""
    black, grey = K.material('switch_black', (.045, .047, .052), .38), K.material('switch_rocker', (.075, .080, .092), .30)
    a, d, half, pz = .218, .0042, .0115, .0100
    body = K.loft('switch', [[(x, y, z) for x, y in K.rounded_rect((-.030+e, -.0115+e), (.030-e, .0115-e), .005, 6)] for z, e in ((0, .0012),
            (.0012, 0), (.0128, 0), (.0136, .0004), (.0140, .0012))], black)
    K.cut(body, K.box('well', (-.0128, -.0062, .0020), (.0128, .0062, .02), black))
    K.cut(body, K.box('joint', (-.04, -.02, .00685), (.04, -.01125, .00715), black))
    K.cut(body, K.box('joint', (-.04, .01125, .00685), (.04, .02, .00715), black))
    parts = [body]
    for s in (-1, 1):                                    # strain reliefs
        parts.append(K.move(K.revolve(f'relief_{s}', [(0, 0), (.0040, 0), (.0040, .004), (.0030, .012), (0, .012)], black, 16),
                            (s*.0296, 0, .0070), (0, s*90, 0)))
    top = lambda x: (d+abs(x)*sin(a))/cos(a)
    rocker = K.extrude('rocker',
                       [(-half, -.0010), (0, -.0062), (half, -.0010), (half, top(half)), (0, top(0)), (-half, top(half))],
                       -.0056, .0056, grey, .0006, 2, 'xzy')
    axis, at = (0., 1., 0.), (0, 0, pz)
    if on_edge:
        parts = [K.move(o, (0, .0070, .0115), (90, 0, 0)) for o in parts]
        rocker = K.move(rocker, rot=(90, 0, 0))
        axis, at = (0., 0., 1.), (0, .0070-pz, .0115)
    return parts+[rocker], {'rocker': K.hinged(rocker, at, (-a, a), q0, axis)}


@K.model
def cord(points=((0, 0, 0), (.1, 0, 0)), r=.0026, rgb=(.05, .045, .04)):
    """A cable that lies along smoothed points."""
    return [K.sweep('cord', [tuple(p) for p in K.smooth(points, 6)], K.circle(r, 10), K.material('cord_%d' % (sum(rgb)*1000), rgb, .5))]


@K.model
def drum_lamp():
    """Table lamp: a black trumpet-shaped foot, a steel neck and a white fabric drum shade; 0.40 m high."""
    black, steel = K.material('lamp_black', (.030, .031, .034), .28), K.material('lamp_steel', (.68, .69, .70), .25, 1.)
    cloth = K.material('lamp_shade', (.90, .89, .86), .9)
    foot = K.revolve('lamp_foot', [(0, 0), (.049, 0), (.050, .003), (.044, .010), (.033, .024), (.0245, .045),
                                   (.0195, .075), (.0170, .110), (.0165, .1400), (.0150, .1425), (0, .1425)], black, 64)
    neck = K.revolve('lamp_neck', [(0, .142), (.0060, .142), (.0060, .215), (.0170, .215), (.0170, .262), (0, .262)], steel, 28)
    shade = K.revolve('shade', [(.0880, .205), (.0895, .205), (.0635, .395), (.0620, .395)], cloth, 72)
    rings = [K.revolve('shade_ring', [(r-.0016, z), (r+.0009, z), (r+.0009, z+.003), (r-.0016, z+.003)], cloth,
                       72) for r, z in ((.0888, .2035), (.0628, .3935))]
    for g in rings:
        K.join(shade, g)
    arms = [K.box(f'spoke_{i}', (-.0865, -.0011, .2130), (.0865, .0011, .2150), steel) for i in range(2)]
    K.move(arms[1], rot=(0, 0, 90))
    return [foot, K.join(K.join(neck, arms[0]), arms[1]), shade]


@K.model
def globe_lamp():
    """Brass table lamp: a round foot, a swan neck and a white glass globe that hangs from it."""
    brass, glass = K.material('lamp_brass', (.86, .70, .42), .16, 1.), K.material('lamp_globe', (.90, .91, .91), .25)
    foot = K.revolve('lamp_foot', [(0, 0), (.054, 0), (.0555, .002), (.0555, .012), (.053, .0155), (.020, .0180), (0, .0185)], brass, 72)
    neck = K.sweep('lamp_neck', [tuple(p) for p in K.smooth([(.012, 0, .016), (.022, 0, .060), (.010, 0, .110),
            (-.040, 0, .175), (-.072, 0, .245), (-.070, 0, .320), (-.036, 0, .372), (0, 0, .385), (.022, 0, .378),
            (.028, 0, .362)], 6)], K.circle(.0042, 14), brass, (0, 1, 0))
    c, r = (.028, 0, .285), .060
    ball = K.revolve('globe', [(0, r*.92)]+[(r*sin(b), r*cos(b)) for b in np.linspace(.40, pi-.55, 28)]+[(0, -r*cos(.55))], glass, 64)
    for k in range(5):                                   # raised swirls in the glass
        n = np.array([cos(k*1.26), sin(k*1.26), .25*(-1)**k])
        n /= np.linalg.norm(n)
        u = np.cross(n, (0, 0, 1))
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        q = [n*cos(b)+(u*cos(s)+v*sin(s))*sin(b) for s in np.linspace(0, 2*pi*.8, 22) for b in (.30+.16*s/6,)]
        K.join(ball, K.sweep('swirl', [tuple(p*(r-.0004)) for p in q], K.circle(.0014, 8), glass, tuple(n)))
    cap = K.revolve('globe_cap', [(0, .335), (.024, .335), (.026, .340), (.018, .352), (.008, .366), (0, .368)], brass, 40)
    return [foot, neck, K.move(ball, c), K.move(cap, (c[0], 0, 0))]


@K.model
def sunflower_pot():
    """Cream pot with sunflowers."""
    cream, leaf = K.material('pot_cream', (.86, .84, .74), .35), K.material('flower_leaf', (.24, .40, .10), .7)
    pot = K.loft('flower_pot', [[(x, y, z) for x, y in K.rounded_rect((-w, -w*.8), (w, w*.8), w*.45, 6)] for z, w in ((0, .036),
            (.004, .040), (.040, .047), (.078, .050), (.084, .049))], cream)
    K.cut(pot, K.loft('soil',
                      [[(x, y, z) for x, y in K.rounded_rect((-w, -w*.8), (w, w*.8), w*.45, 6)] for z, w in ((.066, .044), (.1, .046))],
                      K.material('soil', (.12, .10, .05), .9)))
    r, parts = np.random.default_rng(9), [pot]
    for k in range(17):
        a, b = 2*pi*k*.382, .25+1.05*(k/16)**.8
        top = np.array([.088*sin(b)*cos(a), .080*sin(b)*sin(a), .078+.100*cos(b)+.012*r.random()])
        n = np.array([sin(b)*cos(a), sin(b)*sin(a), cos(b)+.25])
        n /= np.linalg.norm(n)
        turn = (0, np.degrees(np.arccos(n[2])), 0), (0, 0, np.degrees(np.arctan2(n[1], n[0])))
        stem = K.sweep(f'stem_{k}',
                       [tuple(p) for p in K.smooth([(.012*cos(a), .012*sin(a), .0665), (top*.55+np.array([0, 0, .05])), top-n*.002], 3)],
                       K.circle(.0013, 6), leaf, (0, 1, 0))
        parts.append(stem)
        if k % 3 == 2:                                   # a bunch of leaves
            o = [(.024*cos(s)*(.45+.55*abs(cos(1.5*s))), .024*sin(s)*(.45+.55*abs(cos(1.5*s)))) for s in np.linspace(0, 2*pi, 30, endpoint=False)]
            f = K.extrude(f'leaves_{k}', o, 0, .0016, leaf)
        else:
            R = .0165+.004*r.random()
            o = [(R*(.80+.20*cos(12*s))*cos(s), R*(.80+.20*cos(12*s))*sin(s)) for s in np.linspace(0, 2*pi, 72, endpoint=False)]
            f = K.extrude(f'petals_{k}', o, 0, .0018, K.material('petal', (.90, .60, .04), .6))
            K.join(f, K.revolve('eye', [(0, .001), (.0070, .001), (.0065, .0040), (.004, .0052), (0, .0055)],
                                K.material('flower_eye', (.20, .10, .04), .8), 18))
        parts.append(K.move(K.move(f, rot=turn[0]), tuple(top), turn[1]))
    return parts


def _maple(path, base, streak):
    """Pale laminate with long, faint grain along x."""
    r = np.random.default_rng(11)
    h, w = 1024, 2048
    g = np.zeros((h, w))
    for n, k in ((9, .5), (40, .3), (160, .2)):
        rows = np.interp(np.linspace(0, n, h), np.arange(n+1), r.normal(size=n+1))
        wave = np.interp(np.linspace(0, 6, w), np.arange(7), r.normal(size=7))*h/n*.25
        for x in range(0, w, 8):
            g[:, x:x+8] += k*np.roll(rows, int(wave[x]))[:, None]
    im = np.clip(np.array(base)+g[..., None]*np.array(streak), 0, 255)
    Image.fromarray(im.astype(np.uint8)).save(path, quality=92)
    return path


@K.model
def maple_table(size=(1.22, .84), height=.74, warm=False):
    """Office table with a pale maple (or warm, orange) top and white steel legs. The origin is on its top at the front left corner."""
    w, d = size
    wood = K.material('maple_warm', rough=.38,
                      image=_maple(K.TEX/'maple_warm.jpg', (206, 158, 96), (12, 13, 13))) if warm else K.material('maple',
                      rough=.38, image=_maple(K.TEX/'maple.jpg', (222, 200, 158), (7, 8, 10)))
    top = K.box('maple_top', (0, 0, -.025), (w, d, 0), wood, .0015, 2)
    white, parts = K.material('table_legs', (.88, .89, .89), .4), [K.box_uv(top, 1.3)]
    for i, (x, y) in enumerate(((.03, .03), (w-.03, .03), (.03, d-.03), (w-.03, d-.03))):
        parts.append(K.box(f'table_leg_{i}', (x-.024, y-.024, -height), (x+.024, y+.024, -.0252), white, .003, 2))
    return parts+[K.box('table_rail_0', (.0545, .015, -.075), (w-.0545, .045, -.0252), white, .002, 1),
                  K.box('table_rail_1', (.0545, d-.045, -.075), (w-.0545, d-.015, -.0252), white, .002, 1)]


@K.model
def pale_round_table(r=.55, height=.74):
    """Round table with a pale wooden top on a central column. The origin is in the middle of its top."""
    top = K.revolve('round_top', [(0, -.025), (r-.002, -.025), (r, -.023), (r, -.002), (r-.002, 0), (0, 0)],
                    K.material('pale_maple', rough=.33, image=_maple(K.TEX/'pale_maple.jpg', (232, 220, 194), (4, 5, 6))),
                    128)
    white = K.material('table_legs', (.88, .89, .89), .4)
    foot = K.revolve('round_foot', [(0, -height), (.24, -height), (.245, -height+.004), (.24, -height+.012),
                                    (.05, -height+.030), (.035, -height+.050), (.035, -.040), (.10, -.0252),
                                    (0, -.0252)], white, 64)
    return [K.box_uv(top, 1.3), foot]


@K.model
def folding_lamp(pivot=.227, elbow=(.105, .131), bulge=.014, skew=2., knob=.0058, q0=0.):
    """Brushed steel desk lamp: round foot, tapered post, and an arm of two bent rods that turns about a pin on top of the post and carries a bullet shade.
    The arm leans to +x; `elbow` is the far end of its rods seen from the pin, x and up. It folds down with a growing angle."""
    steel, white, black = K.material('lamp_steel', (.80, .81, .82), .22, .85), K.material('lamp_bulb', (.95, .95, .92), .4), K.material('lamp_knob', (.05, .05, .055), .4)
    foot = K.revolve('lamp_foot', [(0, 0), (.068, 0), (.071, .002), (.071, .017), (.068, .021), (0, .023)], steel, 72)
    K.join(foot, K.revolve('lamp_post', [(0, .015), (.020, .015), (.018, .040), (.0125, .110), (.0080, pivot-.022), (.0070, pivot-.0068), (0, pivot-.0068)], steel, 40))
    ex, ez = elbow
    nx, nz = -ez/np.hypot(ex, ez), ex/np.hypot(ex, ez)
    peak = (1/(1+skew))*(skew/(1+skew))**skew            # more skew bends the rods closer to the pin
    arch = [(ex*t+nx*bulge/peak*t*(1-t)**skew, ez*t+nz*bulge/peak*t*(1-t)**skew) for t in np.linspace(0, 1, 17)]
    along = lambda name, x, z, y0, y1, r, mat: K.move(K.revolve(name, [(0, y0), (r-.0006, y0), (r, y0+.0006), (r, y1-.0006), (r-.0006, y1), (0, y1)], mat, 24), (x, 0, z), (-90, 0, 0))
    arm = along('arm', 0, 0, -.024, .024, .0052, steel)
    for s in (-1, 1):
        K.join(arm, K.sweep('lamp_rod', [(x, s*.0125, z) for x, z in arch], K.circle(.0038, 14), steel, (0, 1, 0)))
    K.join(arm, along('lamp_bar', ex, ez, -.0175, .0175, .0046, steel))
    K.join(arm, along('lamp_knob', ex, ez, .0015, .0110, knob, black))
    d = np.array([.646, -.763])                          # the way the bulb points; the shade hangs beside the end of the arm
    c = np.array(elbow)+.048*np.array([.763, .646])
    a = 180-np.degrees(np.arcsin(d[0]))
    K.join(arm, K.sweep('lamp_stub', [(ex, .006, ez), (c[0]-.012*.763, .006, c[1]-.012*.646)], K.circle(.0042, 14), steel, (0, 1, 0)))
    tip = c-.030*d
    shade = [(0, 0), (.010, .0008), (.019, .006), (.026, .016), (.0305, .030), (.0335, .046), (.0345, .060), (.0345, .063), (.0325, .0635), (.0325, .067), (.0310, .0675), (.0310, .071), (.0235, .0715), (0, .0715)]
    bulb = [(0, .068), (.0230, .068), (.0235, .076), (.0262, .085), (.0288, .096), (.0290, .103), (.0275, .112), (.0225, .121), (.0140, .127), (.0060, .1294), (0, .1297)]
    for part in (K.revolve('lamp_shade', shade, steel, 56), K.revolve('lamp_bulb', bulb, white, 48)):
        K.join(arm, K.move(part, (tip[0], .006, tip[1]), (0, a, 0)))
    return [foot, arm], {'arm': K.hinged(arm, (0, 0, pivot), (-.3, 1.75), q0, (0., 1., 0.))}


@K.model
def reading_lamp():
    """Black lamp on a flat ring with a thin stalk that leans to +x and a cone shade."""
    black = K.material('lamp_black', (.035, .035, .04), .4)
    ring = K.revolve('ring_foot', [(.052, 0), (.070, 0), (.072, .003), (.070, .012), (.052, .012), (.050, .003)], black, 64)
    K.join(ring, K.sweep('stalk', K.smooth([(.060, 0, .006), (.085, .004, .05), (.10, .010, .20), (.13, .015, .34), (.20, .02, .43)], 6), K.circle(.0065, 14), black, (0, 1, 0)))
    cone = K.revolve('cone', [(0, 0), (.020, 0), (.024, .030), (.070, .190), (.068, .190), (.021, .034), (0, .030)], black, 48)
    return [ring, K.move(cone, (.19, .02, .445), (0, 118, 0))]


def _wipes_top(path):
    """Print on the lid of the wet wipes, 94 x 62 mm: a wordmark, a green strip and a red shield."""
    im = Image.new('RGB', (940, 620), (238, 243, 241))
    d, f = ImageDraw.Draw(im), ImageFont.load_default
    d.text((250, 170), 'Pure&Soft', fill=(104, 132, 128), font=f(92), anchor='lm')
    d.arc([240, 150, 560, 260], 20, 160, fill=(104, 132, 128), width=7)
    d.text((250, 275), 'gentle care for every day', fill=(150, 168, 164), font=f(30), anchor='lm')
    d.polygon([(770, 110), (850, 135), (842, 215), (770, 270), (698, 215), (690, 135)], outline=(206, 60, 50), width=12)
    d.rectangle([760, 150, 780, 215], fill=(206, 60, 50))
    d.rectangle([738, 172, 802, 192], fill=(206, 60, 50))
    d.rectangle([80, 360, 870, 455], fill=(46, 170, 132))
    d.text((110, 408), '75%   ALCOHOL WIPES', fill=(238, 246, 243), font=f(66), anchor='lm')
    im.save(path)
    return path


def _wipes_film(path):
    """Print on the soft pack, seen from above, 176 x 135 mm."""
    im = Image.new('RGB', (1760, 1350), (232, 238, 237))
    d, f = ImageDraw.Draw(im), ImageFont.load_default
    green = (46, 170, 132)
    for i, x in enumerate((1040, 1190, 1340)):
        d.ellipse([x-38, 1130, x+38, 1206], outline=green, width=10, fill=green if i else None)
    d.rounded_rectangle([330, 1190, 520, 1260], 30, fill=green)
    d.text((425, 1225), '50 pcs', fill=(236, 245, 242), font=f(44), anchor='mm')
    for x, y in ((1130, 40), (160, 640), (1620, 560)):
        d.rectangle([x-70, y-5, x+70, y+75], fill=green)
        d.rectangle([x-70, y+75, x+70, y+90], fill=(222, 214, 96))
    d.polygon([(700, 30), (760, 45), (755, 90), (700, 120), (645, 90), (640, 45)], outline=(196, 60, 52), width=8)
    im.save(path)
    return path


@K.model
def wet_wipes(q0=0., high=.0275, tilt=6., wide=.094, long=.060, edge=.0026):
    """Soft pack of wet wipes, 176 x 135 mm, with a flip lid of thin plastic. The origin is on the table under the middle of the lid's hinge, which runs along x at
    height `high`; the lid reaches `long` to the front (-y) and leans down by `tilt` degrees when shut. Its joint counts the opening angle from level."""
    film = K.material('wipes_film_75', rough=.28, image=_wipes_film(K.TEX/'wipes_75.png'))
    white, dark = K.material('wipes_flip', (.90, .93, .92), .3), K.material('wipes_ink', (.25, .30, .30), .5)
    lean = np.tan(np.radians(tilt))
    y0, y1, a, loops = -.105, .030, .088, []
    for k in range(25):
        u = -1+2*k/24
        t = max(1-abs(u)**6, 0)
        h = .0030+(high-.0100-.0030)*t**.6
        w = (.94+.06*t)
        ring = K.rounded_rect((y0, 0), (y1, h), h*.46, 7)
        loops.append([(a*u, (y0+y1)/2+(y-(y0+y1)/2)*w, z*(1+(lean*min(y, 0)/(high-.0100)))) for y, z in ring])
    pack = K.fit_uv(K.loft('pack', loops, film), (-a, y0), (a, y1))
    # The frame the lid shuts on, with a label over the opening, and two hinge lugs.
    frame = K.extrude('frame', K.rounded_rect((-wide/2+.002, -long+.004), (wide/2-.002, .0045), .008, 6), -.0120, -.0030, white, .0008, 2)
    label = K.extrude('label', K.rounded_rect((-.022, -.040), (.014, -.014), .004, 5), -.0029, -.0024, white, .0002, 1)
    K.join(label, K.extrude('thumb', K.rounded_rect((.0145, -.036), (.024, -.018), .004, 5), -.0029, -.0022, white, .0002, 1))
    K.join(frame, K.move(K.revolve('lug', [(0, -.030), (.0016, -.030), (.0016, .030), (0, .030)], white, 16), (0, .0040, -.0022), (0, 90, 0)))
    ink = [K.extrude(f'ink_{i}', K.rounded_rect((x-.0014, -.029), (x+.0014, -.025), .0006, 2), -.00235, -.0021,
                     dark) for i, x in enumerate((-.011, -.007, -.003, .001))]
    for part in (frame, label, *ink):
        K.move(part, (0, 0, high), (tilt, 0, 0))
    lid = K.extrude('lid', K.rounded_rect((-wide/2, -long), (wide/2, -.0008), .011, 8), -edge/2, edge/2, white, .0007, 2)
    top = K.extrude('lid_print', K.rounded_rect((-wide/2+.0025, -long+.0025), (wide/2-.0025, -.0033), .009, 8),
                    edge/2-.0002, edge/2+.0002,
                    K.material('wipes_top_75', rough=.3, image=_wipes_top(K.TEX/'wipes_top_75.png')))
    K.join(lid, K.fit_uv(top, (-wide/2, -long), (wide/2, 0)))
    K.join(lid, K.extrude('tab', K.rounded_rect((-.0075, -long-.0070), (.0075, -long+.004), .002, 4), -edge/2+.0002, edge/2-.0002, white, .0005, 1))
    s = np.radians(tilt)
    return [pack, frame, label, *ink, lid], {'lid': K.hinged(lid, (0, 0, high), (-s, 3.4), q0, (-1., 0., 0.))}


@K.model
def lilac_vase():
    """Pale lilac glass vase, a faceted cup on a stem, 190 mm."""
    glass = K.material('lilac', (.76, .74, .86), .12)
    return [K.revolve('vase', [(0, 0), (.038, 0), (.040, .002), (.036, .008), (.012, .018), (.007, .040), (.007, .090), (.016, .108), (.040, .128), (.046, .150), (.044, .178), (.050, .190),
                               (.047, .190), (.041, .178), (.043, .150), (.037, .131), (0, .116)], glass, 8)]


@K.model
def cube_fridge(width=.34, height=.355, depth=.262, shelf=.182, gap=.012, open_=105.):
    """Black table refrigerator with a white liner, its door swung wide open on the right. The origin is on its foot, below the middle of the liner's front edge;
    the back is towards +y. The tray slides on ledges whose upper face is `shelf` above the liner's floor, under ribs `gap` higher."""
    black, white = K.material('fridge_black', (.022, .023, .026), .16), K.material('fridge_liner', (.90, .915, .91), .35)
    seal = K.material('fridge_seal', (.05, .05, .055), .6)
    w, z0 = width/2, .045
    shell = K.extrude('shell', K.rounded_rect((-w-.045, 0), (w+.045, z0+height+.045), .018, 6), .004, depth+.09, black, .006, 3, 'xzy')
    K.cut(shell, K.box('hole', (-w-.0041, -.05, z0-.0041), (w+.0041, depth+.0041, z0+height+.0041), black))
    liner = K.box('liner', (-w-.004, 0, z0-.004), (w+.004, depth+.004, z0+height+.004), white, .002, 2)
    K.cut(liner, K.box('cave', (-w, -.05, z0), (w, depth, z0+height), white, .006, 3))
    parts = [shell, liner]
    for i, z in enumerate((z0+shelf-.078, z0+shelf-.014, z0+shelf+gap+.0075, z0+shelf+.092)):
        for s in (-1, 1):
            parts.append(K.box(f'ledge_{i}_{s}', (min(s*w, s*(w-.022))+(.0002 if s < 0 else 0), .010, z),
                               (max(s*w, s*(w-.022))-(.0002 if s > 0 else 0), depth-.012, z+(.014 if i == 1 else .0075)),
                               white, .002, 2))
    ink, y, zc = K.material('fridge_ink', (.10, .11, .11), .5), depth-.0002, z0+height*.36
    for s in (-1, 1):
        for k in range(9):
            parts.append(K.box(f'slot_{s}_{k}', (s*.052-.022, y-.0008, zc-.016+k*.004), (s*.052+.022, y, zc-.0144+k*.004), ink))
    for i, r in enumerate((.005, .011, .017, .023)):
        parts.append(turned(f'grille_{i}', [(r-.0014, 0), (r, 0), (r, .0008), (r-.0014, .0008)], ink, (0, y, zc), 40))
    a = np.radians(open_)
    hinge = (w+.045, -.002)
    door = K.extrude('fridge_door', K.rounded_rect((-width-.09, 0), (-.002, z0+height+.045), .018, 6), -.048, -.004, black, .006, 3, 'xzy')
    K.join(door, K.extrude('door_seal', K.rounded_rect((-width-.070, .025), (-.022, z0+height+.022), .012, 5), -.0042, .003, seal, .002, 2, 'xzy'))
    K.join(door, K.extrude('door_panel', K.rounded_rect((-width-.055, .042), (-.037, z0+height+.005), .012, 5), .0028, .022, white, .006, 3, 'xzy'))
    return parts+[K.move(door, (*hinge, 0), (0, 0, open_))]


@K.model
def grid_tray(size=(.316, .240), thick=.0048, lip=.010, pitch=.0165):
    """White plastic refrigerator tray: a grid in a frame, with a higher front edge. The origin is in the middle of its front edge, on its underside; it reaches back to +y."""
    white, (w, d) = K.material('tray_white', (.90, .92, .92), .35), size
    tray = K.extrude('tray', K.rounded_rect((-w/2, 0), (w/2, d), .006, 5), 0, thick, white, .0008, 2)
    nx, ny = int((w-.030)/pitch), int((d-.034)/(2*pitch))
    x0, y0 = -nx*pitch/2, .020
    for i in range(nx):
        for j in range(ny):
            dy = (d-.032)/ny
            K.cut(tray, K.box('hole', (x0+i*pitch+.0017, y0+j*dy+.0017, -.01), (x0+(i+1)*pitch-.0017, y0+(j+1)*dy-.0017, .02), white))
    return [K.join(tray, K.box('lip', (-w/2+.004, .0002, .001), (w/2-.004, .0042, lip), white, .001, 2))]


def _phone_plate(path):
    """Print of the telephone's key plate, 84 x 190 mm: keys with digits, a wordmark and small round keys. The top of the picture is the back."""
    im = Image.new('RGB', (840, 1900), (238, 238, 234))
    d, f = ImageDraw.Draw(im), ImageFont.load_default
    d.rounded_rectangle([8, 8, 832, 1892], 40, outline=(196, 196, 190), width=6)
    d.text((120, 470), 'HOTEL TELEPHONE', fill=(120, 124, 128), font=f(38), anchor='lm')
    d.line([(560, 460), (760, 460)], fill=(150, 152, 156), width=5)
    for i, s in enumerate('123456789*0#'):
        x, y = 215+(i % 3)*235, 800+(i//3)*200
        d.text((x, y), s, fill=(30, 32, 36), font=f(105), anchor='mm')
    im.save(path)
    return path


PITCH = .00635                                           # half the distance between two flat blades, as in electric.py


@K.model
def white_round_table(r=.27, height=.72):
    """Small round table, white, on a column. The origin is in the middle of its top."""
    white, leg = K.material('round_white', (.91, .92, .92), .3), K.material('table_legs', (.88, .89, .89), .4)
    top = K.revolve('white_top', [(0, -.022), (r-.004, -.022), (r, -.018), (r, -.003), (r-.003, 0), (0, 0)], white, 96)
    return [top, K.revolve('white_column', [(0, -height), (r*.62, -height), (r*.63, -height+.004), (r*.61, -height+.012),
            (.05, -height+.028), (.026, -height+.045), (.026, -.040), (.08, -.0222), (0, -.0222)], leg, 64)]


@K.model
def outlet_strip(outlets=(-1, 0, 1, 2), rows=(0,), step=.043, x=(-.024, .019), y=(-.050, .135), height=.028, lamp=True):
    """White power strip with five-hole outlets, on z = 0, its long side along y. The origin is below the middle of the pair of slots of outlet 0 in row 0;
    a second row lies at the given x with its slanted slots on the other side. The lamp is at the near end (-y)."""
    white, slot = K.material('strip_white', (.93, .93, .91), .32), K.material('slot', (.06, .06, .065), .6)
    body = K.extrude('strip', K.rounded_rect((x[0], y[0]), (x[1], y[1]), .010, 6), 0, height, white, .003, 3)
    K.cut(body, K.box('seam', (x[0]-.01, y[0]-.01, .0118), (x[0]+.0009, y[1]+.01, .0126), K.material('strip_seam', (.66, .69, .71), .5)))
    for n, x0 in enumerate(rows):
        side = 1 if n else -1
        for i in outlets:
            for s in (-1, 1):
                K.cut(body, K.box('slot', (x0-.0036, i*step+s*PITCH-.0012, .008), (x0+.0036, i*step+s*PITCH+.0012, height+.01), slot))
                K.cut(body, K.move(K.box('slant', (-.0035, -.0009, 0), (.0035, .0009, .02), slot),
                                   (x0+side*.0145, i*step+s*.0068, height-.010), (0, 0, side*s*28)))
            K.cut(body, K.box('earth', (x0-.0036, i*step-.0010, height-.010), (x0+.0036, i*step+.0010, height+.01), slot))
    if lamp:
        return [body, K.box('lamp', (-.0030, -.0350, height+.0001), (.0030, -.0326, height+.0010),
                            K.material('lamp', (.85, .05, .04), .3, emit=1.5), .0003, 2)]
    return [body]


def _blades():
    metal = K.material('blade', (.80, .72, .50), .25, .9)
    return [K.box(f'blade_{s}', (-.0032, s*PITCH-.00075, -.016), (.0032, s*PITCH+.00075, .0005), metal, .0004, 2) for s in (-1, 1)]


@K.model
def round_plug(neck=.0146, flange=.029, ring=.041):
    """Black plug with a round foot, a slim round neck and a collar where the cord leaves at the top. The origin is the middle of its lower face, blades down."""
    black, r = K.material('plug_black', (.05, .05, .055), .45), neck/2
    body = K.revolve('plug', [(0, 0), (flange/2-.001, 0), (flange/2, .001), (flange/2, .0065), (flange/2-.002, .0085),
                              (r+.0016, .0105), (r, .014), (r, ring-.003), (r+.0016, ring-.001), (r+.0016, ring+.003),
                              (r, ring+.0045), (.0044, ring+.006), (.0036, ring+.012), (0, ring+.012)], black, 40)
    return [body]+_blades()


@K.model
def shoulder_plug(wide=.0296, thick=.0185, ear=.028, tall=.068):
    """Black plug: a block with sloping shoulders and a ribbed neck, the cord leaves at the top. The origin is the middle of its lower face, blades down, along y."""
    black = K.material('plug_black', (.05, .05, .055), .45)
    a, b, loops = wide/2, thick/2, []
    ribs = [(tall-.022+.0055*i+d, r) for i in range(4) for d, r in ((0, .0076), (.0030, .0076), (.0034, .0066), (.0051, .0066))]
    for z, y, x, r in [(0, a-.0008, b-.0008, .004), (.0008, a, b, .005), (ear-.001, a, b, .005),
                       (ear, a-.0008, b-.0006, .005),
                       (tall-.024, .0080, .0076, .0068)]+[(z, r, r, r-.0004) for z, r in ribs]+[(tall, .0050, .0050, .0046)]:
        loops.append([(p, q, z) for p, q in K.rounded_rect((-x, -y), (x, y), r, 6)])
    return [K.loft('plug', loops, black)]+_blades()


@K.model
def hair_dryer():
    """Black hair dryer with a copper ring at its back, lying on its side: the barrel along +x from the nozzle at the origin, the handle to -y."""
    black, copper = K.material('dryer_black', (.03, .03, .033), .18), K.material('dryer_copper', (.80, .36, .14), .25, .8)
    barrel = K.revolve('barrel', [(0, 0), (.022, 0), (.024, .004), (.026, .060), (.034, .110), (.038, .150), (.036, .178), (0, .178)], black, 48)
    ring = K.revolve('ring', [(0, .1782), (.0355, .1782), (.0340, .188), (.029, .193), (0, .193)], copper, 48)
    for ob in (barrel, ring):
        K.move(ob, (0, 0, .038), (0, 90, 0))
    handle = K.sweep('handle', K.smooth([(.125, -.030, .036), (.120, -.080, .032), (.108, -.140, .028)], 6),
                     K.rounded_rect((-.019, -.014), (.019, .014), .012, 6), black, up=(0, 0, 1))
    return [barrel, ring, handle]


@K.model
def white_tub(length=1.55, width=.76, height=.58, hole=.0285):
    """Freestanding white oval tub, long side along y, with a round drain hole in the middle of its flat bottom, which is 100 mm above the floor."""
    white = K.material('tub_gloss', (.93, .945, .945), .10)
    prof = [(0, 0), (.345, 0), (.352, .010), (.372, .040), (.415, .20), (.455, .42), (.492, .550), (.500, .572),
            (.496, .580), (.484, .580), (.476, .574), (.440, .42), (.400, .22), (.350, .130), (.29, .104), (.24, .100),
            (0, .100)]
    tub = K.revolve('tub', prof, white, 96)
    tub.data.transform(K.Matrix.Diagonal((width, length, height/.58, 1)))
    K.cut(tub, K.revolve('hole', [(0, .016), (hole, .016), (hole, .2), (0, .2)], white, 48))
    return [tub]


@K.model
def pop_drain(top=.0045, spring=120.):
    """Drain with a cap that springs up when it is pressed and let go. z = 0 is the bottom of the tub, the flange lies on it. The cap slides on its axis (0 = shut, 11 mm up = open); a spring
    pushes it up, and the collar on its stem is held down by `drain_catch`."""
    steel, dark = K.material('drain_chrome', (.80, .81, .82), .08, 1.), K.material('drain_dark', (.18, .22, .21), .3, .6)
    cup = K.revolve('cup', [(0, -.078), (.0280, -.078), (.0280, -.0005), (.0320, 0), (.0318, .0012), (.0290, .0022),
                            (.0262, .0010), (.0255, -.004), (.0255, -.074), (0, -.074)], steel, 64)
    K.paint(cup, dark, lambda c, n: c.z < -.004 and (c.x**2+c.y**2)**.5 < .0262)
    dome = [(.0200*np.cos(t), top-.0055+.0055*np.sin(t)) for t in np.linspace(0, pi/2, 9)[:-1]]
    cap = K.revolve('cap', [(0, -.0330), (.0040, -.0330), (.0040, -.0300), (.0075, -.0300), (.0075, -.0270),
                            (.0040, -.0270), (.0040, -.0075), (.0190, -.0070), (.0200, -.0060)]+dome+[(0, top)], steel, 48)
    return [cup, cap], {'cap': dict(joint='slide', axis=[0, 0, 1], limits=[-.008, .011], q0=0., stiffness=spring, rest=.020)}


@K.model
def drain_catch():
    """The catch inside `pop_drain`: a lever on a pin, whose nose lies on the stem's collar. The collar's push holds it by friction; without that push its spring swings it aside."""
    steel = K.material('catch_steel', (.55, .56, .57), .3, 1.)
    lever = K.extrude('lever',
                      [(-.0015, -.0030), (.0045, -.0030), (.0045, .0340), (-.0050, .0340), (-.0050, .0300), (-.0015, .0300)],
                      -.0030, .0030, steel, axes='xzy')
    return [lever], {'lever': dict(joint='hinge', axis=[0, 1, 0], limits=[0, .40], q0=0.)}


@K.model
def wide_oven(half=.1655, low=.885, ledges=(.0803, .1431), broad=.009):
    """`toaster_oven` with a wider (2 x half) and lower cavity, without its shelves: only the ledges for a tray and a rack, whose upper faces are at the given heights, `broad` wide."""
    parts, joints = toaster_oven()
    parts = [p for p in parts if not p.name.startswith(('shelf_', 'ledge_'))]
    k, add = half/.137, half-.137
    for p in parts:
        fixed, (ox, _, oz) = p.name.startswith(('oven_knob', 'oven_scale', 'oven_light')), p.location
        middle = {'0': .234, '1': .165, '2': .097}.get(p.name[-1], .046) if fixed else 0.
        M = p.matrix_basis.copy()
        for v in p.data.vertices:
            c = M @ v.co if not oz else v.co             # the door keeps its own origin on the hinge
            c = c.copy()
            x = abs(c.x)                                 # the door ends 5 mm beside the cavity
            c.x = (x*k if x < .137 else half+(x-.137)*.36 if x < .1525 else x+add)*(1 if c.x > 0 else -1)
            c.z = c.z-middle*(1-low) if fixed else c.z*low
            v.co = c
        if oz:
            p.location.z = oz*low
        else:
            p.matrix_basis = K.Matrix.Identity(4)
    liner = K.material('oven_liner', (.25, .27, .27), .30, .7)
    return parts[:-1]+[K.box(f'rail_{i}{s}', (min(s*half, s*(half-broad)), .012, z-.0024),
                             (max(s*half, s*(half-broad)), .238, z), liner) for i, z in enumerate(ledges) for s in (-1,
                             1)]+parts[-1:], joints


@K.model
def baking_tray(size=(.312, .190), rim=.0094, wide=.019, deep=.007):
    """Enamelled baking tray: a broad flat rim, `rim` thick at its rolled edge, around a shallow basin. The origin is in the middle of its front edge, on the rim's underside; it reaches back to +y."""
    enamel, (w, d) = K.material('tray_enamel', (.42, .49, .50), .22, .4), size
    ring = lambda a, r: K.rounded_rect((-w/2+a, a), (w/2-a, d-a), r, 8)
    lay = lambda *rows: [[(x, y, z) for x, y in ring(a, r)] for a, r, z in rows]
    tray = K.extrude('tray', ring(0, .022), 0, rim, enamel, .0012, 2)
    tray = K.join(tray, K.loft('basin', lay((wide+.004, .018, -deep), (wide, .020, -deep+.004), (wide-.001, .020, .001)), enamel)) or tray
    K.cut(tray, K.loft('in', lay((wide+.0055, .017, -deep+.0014), (wide+.0016, .019, -deep+.0052),
                                 (wide+.0006, .019, rim-.0020), (wide-.0030, .021, rim+.0006),
                                 (wide-.0030, .021, rim+.01)), enamel))
    return [tray]


@K.model
def oven_rack(size=(.324, .210), rod=.0044, wire=.0026, wires=9):
    """Chromed wire rack: a frame of rod and thinner wires from front to back, whose tops are level with the frame. The origin is below the middle of the front rod's axis."""
    chrome, (w, d), r = K.material('rack_chrome', (.78, .79, .79), .15, 1.), size, rod/2
    corner = [(-w/2+r, 0), (-w/2+r, d-rod), (w/2-r, d-rod), (w/2-r, 0)]
    rack = K.sweep('rack', [(-w/2+r, 0, r), (w/2-r, 0, r)], K.circle(r, 12), chrome, (0, 0, 1))
    for i, (a, b) in enumerate(((0, 1), (1, 2), (2, 3))):
        K.join(rack, K.sweep(f'side_{i}', [(*corner[a], r), (*corner[b], r)], K.circle(r, 12), chrome, (0, 0, 1)))
    for (x, y) in corner:
        K.join(rack, K.move(K.revolve('knee', [(0, -r)]+[(r*np.cos(t), r*np.sin(t)) for t in np.linspace(-pi/2, pi/2, 9)[1:-1]]+[(0, r)], chrome, 12),
                            (x, y, r)))
    for i, x in enumerate(np.linspace(-w/2, w/2, wires+2)[1:-1]):
        K.join(rack, K.sweep(f'wire_{i}', [(x, 0, rod-wire/2), (x, d-rod, rod-wire/2)], K.circle(wire/2, 8), chrome, (0, 0, 1)))
    return [rack]
