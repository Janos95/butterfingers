"""Things and rooms of DROID's TRI recordings 52ca9b6a in small old houses, December 2023 and January 2024.

Everything was clicked in both room cameras, whose rays pass each other within 0.4 to 5 mm. The rooms stand in the arm's frame: x forward from its foot, y to its left, z = 0 where it is bolted on."""
from math import cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw

from models import kit as K, textures as T



def strap(name, path, wide, thick, mat, n=16):
    """Handle strap in the xz plane: at every point of the path an oval, `wide` along y and `thick` across. wide and thick: one number or one per point of the path."""
    P = np.array([(p[0], p[1]) for p in K.smooth([(x, z, 0) for x, z in path], 5)])
    at = np.linspace(0, 1, len(path))
    q = np.linspace(0, 1, len(P))
    w, t = (np.interp(q, at, np.broadcast_to(v, len(path)))/2 for v in (wide, thick))
    loops = []
    for i, p in enumerate(P):
        d = P[min(i+1, len(P)-1)]-P[max(i-1, 0)]
        d /= np.linalg.norm(d)
        m = np.array([-d[1], d[0]])
        ring = []
        for k in range(n):
            c, s = cos(2*pi*k/n), sin(2*pi*k/n)
            a, b = w[i]*np.sign(c)*abs(c)**.6, t[i]*np.sign(s)*abs(s)**.8
            ring.append((p[0]+m[0]*b, a, p[1]+m[1]*b))
        loops.append(ring)
    return K.loft(name, loops, mat)


# ---- the corner with the microwave

@K.model
def barrel_mug(height=.112, wide=(.0092, .0092, .0096, .0112, .0128, .0130, .0125, .0120), broad=1.):
    """Big barrel-shaped mug, 104 mm across (times `broad`), dull black outside, green inside. The handle is at +x."""
    black, green = K.material('mug_black', (.022, .022, .024), .32), K.material('mug_green', (.20, .30, .035), .25)
    out = [(.0305, .0010), (.0360, .0062), (.0410, .0130), (.0452, .0200), (.0482, .0280), (.0506, .0400), (.0518, .0520),
           (.0520, .0640), (.0514, .0760), (.0498, .0880), (.0474, .0990), (.0448, .1085)]
    s = height/.112
    out = [(r*broad, z*s) for r, z in out]
    b = broad
    t = .0044
    inside = [(r-t, max(z, .0078)) for r, z in out[::-1] if z > .012]+[(.030*b, .0066), (.015, .0060), (0, .0060)]
    line = [(0, .0016), (.0240*b, .0016), (.0256*b, 0), (.0290*b, 0)]+out+[(.0448*b-.0008, height-.0009),
            (.0448*b-.0023, height), (.0448*b-.0040, height-.0010)]+inside
    mug = K.revolve('mug', line, black, 96)
    K.paint(mug, green, lambda c, n: (c.x*n.x+c.y*n.y < -.02 or n.z > .7) and .005 < c.z < height-.0012)
    path = [(.0472, .0850), (.0560, .0868), (.0660, .0848), (.0752, .0755), (.0796, .0600), (.0775, .0440), (.0660, .0280), (.0430, .0170)]
    path = [(x-.05*(1-b), z) for x, z in path]
    ear = strap('ear', path, wide, .0085, black)
    K.join(mug, ear)
    mug.name = 'mug'
    return [mug]


def _mw_sheet(path):
    """Print on the control panel: a dark display and rows of small grey keys. No brand."""
    w, h = 300, 900
    im = Image.new('RGB', (w, h), (236, 236, 232))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((26, 60, 274, 190), 8, fill=(26, 28, 28))
    d.rounded_rectangle((60, 88, 240, 164), 6, fill=(12, 16, 15))
    for k, x in enumerate((112, 136, 172, 196)):
        d.rectangle((x, 112, x+10, 142), fill=(60, 190, 130))
    r = np.random.default_rng(4)
    for i in range(4):
        for j in range(3):
            x, y = 52+72*j, 230+38*i
            d.rounded_rectangle((x, y, x+54, y+24), 5, fill=(214, 216, 214), outline=(150, 154, 154))
            d.line((x+12, y+12, x+42, y+12), fill=(90, 95, 95), width=4)
    for i in range(6):
        for j in range(3):
            x, y = 56+70*j, 420+48*i
            d.rounded_rectangle((x, y, x+48, y+32), 6, fill=(220, 224, 222), outline=(110, 130, 125))
            d.line((x+16, y+16, x+32, y+16), fill=(50, 70, 65), width=6)
    d.ellipse((70, 770, 230, 840), fill=(226, 226, 222), outline=(120, 122, 120), width=5)
    im.save(path)
    return path


@K.model
def microwave_mugs(width=.514, depth=.368, height=.305, door=.424, open=65., proud=.035):
    """White microwave that stands open. x right along its front, y into it, z up from the table, origin at the lower front corner on the hinge's side (left). The panel on the right stands `proud` of the body as the
    shut door does. The door is a joint; `open` in degrees."""
    white, inside = K.material('thmw_white', (.86, .865, .85), .28), K.material('thmw_inside', (.62, .64, .62), .35)
    dark = K.material('thmw_seal', (.05, .055, .055), .5)
    grey, rubber = K.material('thmw_roller', (.60, .62, .60), .4), K.material('thmw_foot', (.06, .06, .065), .8)
    slot = K.material('thmw_slot', (.12, .12, .12), .6)
    z0, x1 = .010, door+.004
    plan = [(0, 0), (x1, 0), (x1, -proud), (width, -proud), (width, depth), (0, depth)]
    body = K.extrude('body', plan, z0, height, white, .006, 4)
    K.cut(body, K.box('hollow', (.030, -.02, .046), (.365, .330, height-.036), inside, .012, 4))
    parts = [body, K.box('note', (.045, -.0006, height-.030), (.350, .0004, height-.012), K.material('thmw_note', (.60, .60, .58), .6))]
    for i, z in enumerate((.085, height-.085)):
        parts.append(K.box(f'latch_{i}', (.392, -.0006, z-.012), (.400, .002, z+.012), slot))
    sheet = K.box('panel', (x1+.005, -proud-.0005, .018), (width-.005, -proud+.002, height-.008),
                  K.material('thmw_panel', rough=.3, image=_mw_sheet(K.TEX/'thmw_panel.png')))
    parts.append(K.fit_uv(sheet, (x1+.005, .018), (width-.005, height-.008), (0, 2)))
    for i, (x, y) in enumerate(((.05, .05), (width-.05, .05), (.05, depth-.05), (width-.05, depth-.05))):
        parts.append(K.move(K.revolve(f'foot_{i}', [(0, 0), (.011, 0), (.013, .002), (.013, .0098), (0, .0098)], rubber, 20), (x, y, 0)))
    mid = (.197, .175)
    parts += [K.move(K.revolve('hub', [(0, 0), (.014, 0), (.014, .008), (.009, .011), (0, .011)], grey, 24), (*mid, .0461)),
              K.move(K.revolve('hoop', [(.100, .0002), (.106, .0002), (.106, .0060), (.100, .0060)], grey, 64), (*mid, .0461))]
    w, zl, zh = door, .012, height-.001
    edge = [(w-.010, zl), (w-.002, zl+.05), (w+.0015, (zl+zh)/2), (w-.002, zh-.05), (w-.010, zh)]
    leaf = K.extrude('door', [(.001, zl)]+edge+[(.001, zh)], -proud, -.0015, white, .0060, 4, axes='xzy')
    pane, black = K.material('thmw_pane', (.60, .61, .62), .18), dark
    K.cut(leaf, K.loft('front', [[(x, y, z) for x, z in K.rounded_rect((.055+m, .062+m), (w-.075-m, zh-.052-m), .010, 5)] for m, y in ((-.004, -proud-.004),
            (-.004, -proud+.0002), (.002, -proud+.0060))], pane))
    K.cut(leaf, K.loft('back',
                       [[(x, y, z) for x, z in K.rounded_rect((.050+m, .056+m), (w-.070-m, zh-.046-m), .010, 5)] for m, y in ((-.002, .004), (.002, -.0080))],
                       K.material('thmw_pane_in', (.66, .68, .67), .25)))
    K.paint(leaf, black, lambda c, n: n.y > .9 and c.y > -.003 and (c.x < .040 or c.x > w-.060 or c.z < .046 or c.z > zh-.036))
    for i, z in enumerate((.085, height-.085)):
        K.join(leaf, K.box(f'hook_{i}', (w-.034, -.004, z-.006), (w-.024, .014, z+.006), black, .002, 2))
    hinge = dict(joint='hinge', origin=[-.0005, -.0005, 0.], axis=[0., 0., 1.], limits=[-1.95, 0.], q0=radians(-open))
    leaf.location = hinge['origin']
    return parts+[leaf], {'door': hinge}


@K.model
def microwave_table(front=.440, back=1.225, left=.660, right=-.480, ground=-.734, corner=.13, rgb=(.80, .80, .79)):
    """White folding table with round corners; z = 0 is its top. Placed in the arm's frame."""
    top, leg = K.material('thtable_top', rgb, .38), K.material('thtable_leg', (.055, .042, .034), .5)
    parts = [K.extrude('top', K.rounded_rect((front, right), (back, left), corner, 14), -.026, 0, top, .006, 3)]
    m = (front+back)/2
    for i, y in enumerate((left-.13, right+.13)):
        parts += [K.box(f'post_{i}', (m-.03, y-.025, ground+.035), (m+.03, y+.025, -.0262), leg, .003, 1),
                  K.box(f'foot_{i}', (front+.09, y-.030, ground+.0002), (back-.09, y+.030, ground+.0348), leg, .012, 3)]
    return parts


def _tiles(path):
    """Beige stone floor tiles in running bond."""
    n = 1024
    y, x = np.mgrid[0:n, 0:n]
    row = y*3//n
    u = (x/n*2+.5*(row % 2)) % 2
    r = np.random.default_rng(8)
    tone = r.uniform(.88, 1.06, (3, 2))[row, u.astype(int)]
    spots = .5*T._noise(n, n, (6, 6), 71)+.5*T._noise(n, n, (60, 60), 72)
    rgb = T._mix([.50, .41, .31], [.67, .57, .45], np.clip((spots-.25)*1.7, 0, 1))*tone[..., None]
    f, v = u % 1, (y/n*3) % 1
    joint = np.minimum(np.minimum(f, 1-f)*.5, np.minimum(v, 1-v)/3)
    return T._save(path, T._mix([.40, .32, .23], rgb, np.clip(joint*160-.3, 0, 1)))


def _church(path):
    """Framed print: a stone tower against a blue sky above a line of writing."""
    w, h = 360, 480
    im = Image.new('RGB', (w, h), (150, 178, 205))
    d = ImageDraw.Draw(im)
    r = np.random.default_rng(5)
    d.rectangle((0, 380, w, 420), fill=(98, 96, 84))
    d.polygon([(20, 390), (20, 250), (110, 200), (150, 240), (150, 390)], fill=(122, 98, 78))
    d.polygon([(210, 390), (210, 260), (270, 215), (340, 262), (340, 390)], fill=(128, 104, 82))
    d.rectangle((135, 150, 225, 390), fill=(146, 116, 90))
    d.polygon([(130, 150), (180, 40), (230, 150)], fill=(92, 78, 70))
    for x in (150, 185):
        d.rectangle((x, 175, x+22, 225), fill=(60, 52, 50))
    for _ in range(260):
        x, y = r.integers(20, 340), r.integers(230, 388)
        d.rectangle((x, y, x+9, y+4), fill=tuple(int(c) for c in r.integers(80, 150)*np.array([1., .8, .62])))
    d.rectangle((0, 420, w, h), fill=(228, 224, 214))
    d.text((70, 432), 'E S G L E S I A   1 9 2 4', fill=(50, 50, 55))
    im.save(path)
    return path


GROUND = -.76


def shell(prefix, x0, x1, y0, y1, h, ground, wall, floor, scale, ceiling, holes=()):
    """Floor, ceiling and the four walls of a room; holes: walls left out ('x1', 'y1', ...)."""
    parts = [K.slab(f'{prefix}floor', (x0-.1, y0-.1, ground-.05), (x1+.1, y1+.1, ground), floor, scale, 0),
             K.box(f'{prefix}ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.05), ceiling)]
    for k, lo, hi in (('x0', (x0-.1, y0, ground), (x0, y1, h)), ('x1', (x1, y0, ground), (x1+.1, y1, h)),
                      ('y0', (x0, y0-.1, ground), (x1, y0, h)), ('y1', (x0, y1, ground), (x1, y1+.1, h))):
        if k not in holes:
            parts.append(K.box(f'{prefix}wall_{k}', lo, hi, wall))
    return parts


@K.model
def house_room(light=7., day=3.):
    """Corner of a small old kitchen: a beige wall with a framed picture behind the table, a white fridge to the right, to the left a white kitchen counter under a bright window."""
    g, h = GROUND, 1.75
    beige, white = K.material('microwave_wall', (.62, .58, .47), .85), K.material('microwave_white', (.80, .79, .74), .45)
    cream, tile = K.material('microwave_cream', (.82, .79, .69), .6), K.material('microwave_tile', (.86, .83, .75), .3)
    floor = K.material('microwave_floor', rough=.45, image=_tiles(K.TEX/'microwave_floor.jpg'))
    dark, steel = K.material('microwave_dark', (.10, .06, .035), .5), K.material('microwave_steel', (.55, .55, .55), .3, .8)
    black = K.material('microwave_black', (.03, .03, .034), .5)
    lamp, sky = K.material('microwave_lamp', (1., .95, .86), .5, emit=light), K.material('microwave_day', (.90, .95, 1.), .3, emit=day)
    x0, x1, y0, y1 = -2.6, 1.27, -2.30, 1.66
    parts = shell('', x0, x1, y0, y1, h, g, beige, floor, .86, cream)
    # The picture on the wall behind the table.
    a, b, c, d = -.506, .0075, .465, 1.150
    parts += [K.box('picture_frame', (x1-.022, a, c), (x1-.0002, b, d), K.material('microwave_frame', (.30, .20, .12), .5), .004, 2),
              K.box('picture_mat', (x1-.0232, a+.045, c+.045), (x1-.0222, b-.045, d-.045), K.material('microwave_mat', (.42, .32, .22), .8))]
    pic = K.box('picture_print', (x1-.0244, a+.125, c+.125), (x1-.0234, b-.125, d-.125),
                K.material('microwave_print', rough=.4, image=_church(K.TEX/'microwave_church.png')))
    parts.append(K.fit_uv(pic, (a+.125, c+.125), (b-.125, d-.125), (1, 2), flip=True))
    # Fridge to the right, something black and tall between it and the wall.
    ice = K.material('microwave_fridge', (.76, .77, .80), .3)
    parts += [K.box('fridge', (.07, -1.86, g+.02), (.80, -1.185, .755), ice, .01, 2),
              K.box('fridge_door', (.072, -1.180, .295), (.798, -1.130, .750), ice, .012, 3),
              K.box('fridge_door_low', (.072, -1.180, g+.05), (.798, -1.130, .285), ice, .012, 3),
              K.box('fridge_grip', (.105, -1.1298, .34), (.130, -1.095, .60), ice, .006, 2),
              K.box('fridge_grip_low', (.105, -1.1298, -.16), (.130, -1.095, .24), ice, .006, 2),
              K.box('black_case', (.98, -1.95, g+.0002), (1.22, -1.62, .30), black, .03, 3),
              K.box('pantry', (-.72, -1.95, g+.0002), (.03, -1.40, .62), white, .004, 1)]
    # Kitchen counter along the wall on the left, a window over it.
    f, z = 1.03, .135
    parts += [K.box('cupboard', (x0+.0002, f+.022, g+.0002), (x1-.0002, y1-.0002, z-.030), white),
              K.box('counter', (x0+.0002, f-.004, z-.0298), (x1-.0002, y1-.0002, z), tile, .005, 2),
              K.box('splash', (.42, y1-.012, z+.0002), (x1-.0002, y1-.0002, z+.40), tile),
              K.box('splash_side', (x1-.012, f+.004, z+.0002), (x1-.0002, y1-.0124, z+.39), tile),
              K.box('window', (-1.40, y1-.010, z+.09), (.385, y1-.0002, 1.12), sky),
              K.box('window_post', (-.53, y1-.030, z+.09), (-.47, y1-.0104, 1.12), white),
              K.box('window_sill', (-1.46, y1-.050, z+.05), (.415, y1-.0002, z+.0898), white, .004, 2),
              K.box('window_side', (.3852, y1-.030, z+.09), (.418, y1-.0002, 1.16), white),
              K.box('hanging', (.56, y1-.32, .66), (x1-.0002, y1-.0126, 1.5), white, .004, 1)]
    for i, (p, q) in enumerate(((.06, -.10), (-.115, -.27), (-.285, -.47), (-.485, -.68))):
        parts += [K.box(f'drawer_{i}', (.43, f, q), (.865, f+.0218, p), white, .005,
                        2), K.move(K.revolve(f'knob_{i}', [(0, 0), (.006, 0), (.006, .012), (.013, .018), (.011, .026), (0, .028)], steel, 16),
                        (.648, f-.0002, (p+q)/2), (90, 0, 0))]
    for i, (p, q) in enumerate(((-.45, .405), (-1.33, -.47), (.89, 1.24))):
        parts += [K.box(f'cupboard_door_{i}', (p, f, -.68), (q, f+.0218, -.105), white, .005, 2),
                  K.box(f'cupboard_top_{i}', (p, f+.006, -.095), (q, f+.0218, .095), white, .004, 2)]
    red, blue = K.material('microwave_red', (.70, .06, .06), .35), K.material('microwave_blue', (.30, .60, .78), .3)
    parts += [K.move(K.revolve('drink', [(0, 0), (.030, 0), (.033, .008), (.033, .112), (.027, .122), (0, .122)], red, 28), (.72, 1.36, z+.0002)),
              K.move(K.revolve('soap', [(0, 0), (.032, 0), (.034, .01), (.034, .13), (.012, .16), (.012, .20), (0, .20)], blue, 28), (.42, 1.30, z+.0002)),
              K.move(K.revolve('soap_2', [(0, 0), (.032, 0), (.034, .01), (.034, .15), (.012, .18), (.012, .21), (0, .21)], blue, 28), (.40, 1.47, z+.0002)),
              K.box('dish_rack', (.50, 1.40, z+.0002), (.80, 1.60, z+.09), dark, .006, 2)]
    parts += [K.box(f'lamp_{i}', (x-.2, y-.2, h-.03), (x+.2, y+.2, h-.0004), lamp, .01, 2) for i, (x, y) in enumerate(((-.3, -.5), (-1.6, .4)))]
    return K.cut_up(parts)


def _energy_can(path):
    """Silver drink can with a black and brown sketch of an animal; no writing that can be read."""
    w, h = 512, 420
    im = Image.new('RGB', (w, h), (186, 188, 190))
    d = ImageDraw.Draw(im)
    r = np.random.default_rng(12)
    for s in (0, 256):
        for _ in range(26):
            x, y = s+128+r.normal(0, 40), 170+r.normal(0, 45)
            d.line([(x, y), (x+r.normal(0, 26), y+r.normal(0, 30)), (x+r.normal(0, 38), y+r.normal(0, 40))], fill=(30, 30, 32), width=int(r.integers(3, 9)))
        for _ in range(9):
            x, y = s+128+r.normal(0, 34), 270+r.normal(0, 34)
            d.ellipse((x-16, y-11, x+16, y+11), fill=(176, 140, 84))
        d.rectangle((s+90, 350, s+166, 364), fill=(40, 40, 42))
    im.save(path)
    return path


@K.model
def tall_can(r=.0325, height=.158):
    """Tall slim silver drink can with a sketch on it."""
    alu = K.material('tallcan_alu', (.70, .71, .72), .3, .7)
    line = [(0, .004), (.020, .004), (.0235, 0), (.026, 0), (r-.001, .010), (r, .014), (r, height-.018),
            (r-.0065, height-.003), (r-.0065, height), (r-.008, height), (r-.009, height-.004), (0, height-.004)]
    ob = K.revolve('can', line, alu, 56)
    label = K.material('tallcan_label', rough=.32, image=_energy_can(K.TEX/'microwave_can.png'))
    K.paint(ob, label, lambda c, n: .013 < c.z < height-.017 and np.hypot(c.x, c.y) > r-.002)
    uv, me = ob.data.uv_layers['UVMap'].data, ob.data
    for p in me.polygons:
        if p.material_index == len(me.materials)-1:
            for i in p.loop_indices:
                uv[i].uv = uv[i].uv[0], (me.vertices[me.loops[i].vertex_index].co.z-.014)/(height-.032)
    return [ob]


def _check_cloth(path):
    n = 1024
    y, x = np.mgrid[0:n, 0:n]
    f = T._noise(n, n, (200, 200), 81)
    rgb = T._mix([.74, .75, .73], [.86, .86, .84], f)
    a, b = np.minimum(x % 170, 170-x % 170) < 5, np.minimum(y % 170, 170-y % 170) < 5
    rgb[a | b] = rgb[a | b]*np.array([.36, .42, .40])
    return T._save(path, rgb)


@K.model
def check_towel(outline, mid, h=.055, seed=4, folds=6, flap=None, edge=.4365):
    """White tea towel with thin dark green checks, thrown on the table, as one stiff lump. flap: what hangs over the table's front edge at x = edge: y from, y to, its lowest z."""
    from models.lab_tableware import Heap
    cloth = K.material('microwave_check', rough=.95, image=_check_cloth(K.TEX/'microwave_check.jpg'))
    ob = Heap(outline, mid, h, seed, folds).mesh('towel', cloth)
    parts = [K.box_uv(ob, .26)]
    if flap:
        a, b, low = flap
        side = [(edge, a, 0), (edge, b, 0)]
        n = 26
        front = [(edge-.016-.007*sin(9*pi*i/n)-.004*sin(23*pi*i/n), b+(a-b)*i/n, 0) for i in range(n+1)]
        ring = lambda z, s: [(edge-(edge-x)*s, y, z) for x, y, _ in side+front]
        parts.append(K.box_uv(K.loft('flap', [ring(low, .8), ring(low+.01, 1.), ring(-.03, 1.15), ring(.004, 1.05), ring(.016, .5)], cloth), .26))
    return parts


# ---- the pine chest with the spice rack

def _herbs(path, dark=False):
    """What shows through a spice jar: dried herbs (or ground pepper), and on one side a paper label with a leaf."""
    w, h = 768, 384
    n = .55*T._noise(h, w, (90, 180), 91+dark)+.45*T._noise(h, w, (24, 48), 93+dark)
    rgb = T._mix([.13, .13, .10], [.30, .30, .25], np.clip((n-.3)*2.4, 0, 1)) if dark else T._mix([.26, .27, .13], [.60, .58, .38], np.clip((n-.3)*2.4, 0, 1))
    rgb[:int(.10*h)] = [.58, .61, .58]
    im = Image.fromarray((np.clip(rgb, 0, 1)*255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rectangle((60, 70, 330, 340), fill=(196, 198, 194))
    leaf = (24, 25, 26)
    for x, y, a, b in ((150, 150, 34, 46), (235, 150, 34, 46), (192, 210, 30, 52), (130, 215, 22, 34), (255, 215, 22, 34)):
        d.ellipse((x-a, y-b, x+a, y+b), fill=leaf)
    d.line((192, 110, 192, 300), fill=leaf, width=7)
    d.rectangle((110, 292, 275, 312), fill=(70, 72, 72))
    im.save(path)
    return path


@K.model
def spice_jar(r=.0225, height=.088, dark=False, body=.0208):
    """Straight glass spice jar, 42 mm wide, with a black screw cap of 45 mm; its content shows. Our pictures know no glass: it is drawn as a solid, shiny one."""
    cap, glass = K.material('spice_cap', (.025, .025, .027), .4), K.material('spice_glass', (.50, .53, .51), .10)
    z = height-.0165
    b = body
    line = [(0, .0012), (b-.006, .0012), (b-.0045, 0), (b-.0022, 0), (b-.0004, .0018), (b, .0045), (b, z-.0070),
            (b-.0012, z-.0030), (b-.0024, z-.0006), (b-.0024, z)]
    top = [(r-.0006, z), (r-.0001, z+.0008), (r-.0001, height-.0016), (r-.0014, height), (0, height)]
    jar = K.revolve('jar', line+top, glass, 64)
    K.paint(jar, cap, lambda c, n: c.z > z-.0002)
    side = K.material('spice_dark' if dark else 'spice_herbs', rough=.12, image=_herbs(K.TEX/f'spice_{"dark" if dark else "herbs"}.png', dark))
    K.paint(jar, side, lambda c, n: .0046 < c.z < z-.0072)
    uv, me = jar.data.uv_layers['UVMap'].data, jar.data
    for p in me.polygons:
        if p.material_index == len(me.materials)-1:
            for i in p.loop_indices:
                uv[i].uv = uv[i].uv[0], (me.vertices[me.loops[i].vertex_index].co.z-.0045)/(z-.0115)
    return [jar]


def _pine(path):
    """Orange-brown lacquered pine; the grain runs along u, with a few knots."""
    n = 1536
    warp = T._noise(n, n, (5, 2), 4)
    v = np.linspace(0, 1, n, endpoint=False)[:, None]+.05*warp
    ring = .5+.5*np.sin(2*pi*17*v+5*T._noise(n, n, (4, 1), 3))
    t = .5*ring+.3*T._noise(n, n, (80, 3), 4)+.2*T._noise(n, n, (300, 6), 2)
    rgb = T._mix([.72, .47, .19], [.56, .34, .12], np.clip(t, 0, 1))*(.93+.12*T._noise(n, n, (3, 3), 3))[..., None]
    y, x = np.mgrid[0:n, 0:n]
    r = np.random.default_rng(31)
    for _ in range(9):
        a, b, s = r.uniform(0, n, 2).tolist()+[r.uniform(7, 13)]
        d = np.exp(-(((x-a)/(1.7*s))**2+((y-b)/s)**2))[..., None]
        rgb = rgb*(1-.72*d)+np.array([.20, .09, .035])*.72*d
    return T._save(path, rgb)


@K.model
def pine_chest(width=1.30, depth=.497, ground=-.85, ajar=(.020, .010, .045)):
    """Lacquered pine chest: on the right three drawers with round knobs, each a little open (ajar, from the top down), on the left a door. z = 0 is its top, the origin the front right corner of the top; x points to the right along the front
    (so all of it lies at x < 0), y to the wall. At the back of the top a framed brown board stands upright."""
    pine, side, dark = (K.material(f'pine_{k}', c, .32,
                                   image=_pine(K.TEX/'microwave_pine.jpg')) for k, c in (('top', (1, 1, 1)),
                                   ('side', (1, 1, 1)), ('front', (1, 1, 1))))
    black, knobs = K.material('pine_gap', (.035, .018, .008), .8), K.material('pine_knob', (.70, .44, .19), .3)
    t, o = .034, .030                                    # thickness of the top, how far it stands out
    parts = [K.slab('top', (-width, 0, -t), (-.072, depth, 0), pine, .8, .007),
             K.slab('top_end', (-.0715, 0, -t), (0, depth, 0), side, .8, .007, 1),
             K.slab('lip', (-width+.012, .012, -t-.014), (-.012, depth, -t-.0002), pine, .8, .004)]
    f, g = o, ground
    parts += [K.box('inside', (-width+.03, f+.022, g+.09), (-o, depth-.002, -t-.0142), black),
              K.slab('stile_right', (-.122, f, g+.0002), (-o, f+.0218, -t-.0142), side, .8, .002, 1),
              K.slab('stile_mid', (-.755, f, g+.0002), (-.672, f+.0218, -t-.0142), side, .8, .002, 1),
              K.slab('stile_left', (-width+o, f, g+.0002), (-width+.10, f+.0218, -t-.0142), side, .8, .002, 1),
              K.slab('plinth', (-width+.004, f-.022, g), (-.006, depth-.002, g+.09), pine, .8, .006),
              K.slab('end_right', (-o+.0002, f, g+.0902), (-o+.018, depth-.004, -t-.0142), side, .8, .002, 1),
              K.slab('strip', (-width+.02, f-.010, -.262), (-o+.022, f-.0002, -.248), pine, .8, .003)]
    parts.pop()                                          # the strip runs only over the right stile
    parts.append(K.slab('strip', (-.1205, f-.012, -.274), (-o+.022, f-.0002, -.262), pine, .8, .003))
    x0, x1 = -.664, -.127
    for i, (a, b) in enumerate(((-.106, -.276), (-.296, -.478), (-.500, -.690))):
        y = f-ajar[i]
        parts.append(K.slab(f'drawer_{i}', (x0, y, b), (x1, y+.0205, a), dark, .8, .004))
        parts.append(K.slab(f'panel_{i}', (x0+.026, y-.006, b+.026), (x1-.026, y-.0002, a-.026), dark, .8, .004))
        parts.append(K.box(f'drawer_box_{i}', (x0+.012, y+.0207, b+.012), (x1-.012, y+.0205+max(ajar[i], .001), a-.020), black))
        knob = [(0, 0), (.0085, 0), (.0080, .0090), (.0115, .0140), (.0185, .0190), (.0205, .0245), (.0185, .0300), (.0110, .0335), (0, .0345)]
        parts.append(K.move(K.revolve(f'knob_{i}', knob, knobs, 32), (-.394, y-.0062, (-.203, -.411, -.615)[i]), (90, 0, 0)))
    parts += [K.slab('door', (-width+.105, f+.002, g+.10), (-.760, f+.0216, -.106), dark, .8, .004, 1),
              K.slab('door_panel', (-width+.16, f-.004, g+.16), (-.815, f+.0018, -.16), dark, .8, .005, 1),
              K.move(K.revolve('door_knob', [(0, 0), (.0085, 0), (.0080, .0090), (.0185, .0190), (.0205, .0245), (.0185, .0300), (0, .0345)], knobs, 32),
                     (-.792, f+.0018, -.33), (90, 0, 0))]
    # The framed board at the back.
    q, wood = .418, K.material('pine_frame', (.66, .47, .24), .5)
    parts += [K.slab('board', (-width+.02, q+.012, .046), (-.432, q+.024, 1.0), K.material('board_brown', (.40, .345, .26), .75), .8, 0),
              K.box('board_rail', (-width+.02, q, .0002), (-.4322, q+.030, .0458), wood, .004, 2),
              K.box('board_post', (-.432, q, .0002), (-.384, q+.030, 1.0), wood, .004, 2)]
    return K.cut_up(parts)


@K.model
def chest_room(ground=-.85, light=14., day=5.):
    """The corner in which the pine chest stands, in the chest's own frame: a grey wall behind it, a curtain and a wall with white trim at its right end, beige floor tiles, a dark mat; a bright window far to the left."""
    g, h = ground, 1.6
    grey, white = K.material('thc_wall', (.60, .60, .575), .85), K.material('thc_white', (.80, .80, .77), .45)
    floor = K.material('microwave_floor', rough=.45, image=_tiles(K.TEX/'microwave_floor.jpg'))
    mat, cloth = K.material('thc_mat', (.13, .12, .115), .95), K.material('thc_curtain', (.63, .59, .49), .9)
    lamp, sky = K.material('thc_lamp', (1., .94, .84), .5, emit=light), K.material('thc_day', (.90, .95, 1.), .3, emit=day)
    tile = K.material('thc_tile', (.76, .76, .73), .3)
    x0, x1, y0, y1 = -3.2, .56, -2.6, .507
    parts = shell('', x0, x1, y0, y1, h, g, grey, floor, .86, white)
    parts += [K.box('skirting', (.02, y1-.014, g+.0002), (x1-.0002, y1-.0002, g+.10), white, .003, 1),
              K.box('skirting_right', (x1-.014, -.60, g+.0002), (x1-.0002, y1-.0144, g+.10), white, .003, 1),
              K.box('mat', (.03, -.42, g+.0002), (x1-.03, .43, g+.010), mat, .004, 1),
              K.box('tiles', (x1-.018, -.10, g+.101), (x1-.0002, .02, h-.0002), tile),
              K.box('trim', (x1-.022, -.70, g+.0002), (x1-.0002, -.602, h-.0002), white, .004, 1),
              K.box('door', (x1-.016, -1.5, g+.0002), (x1-.0002, -.702, 1.25), white, .003, 1)]
    n, line = 60, []
    for i in range(n+1):
        y = .02+(.44)*i/n
        line.append((x1-.045-.018*sin(2*pi*i/8.5), y))
    parts.append(K.extrude('curtain', line+[(x+.010, y) for x, y in line[::-1]], g+.03, h-.001, cloth))
    parts += [K.box('window', (x0+.0002, -2.0, .10), (x0+.012, -.6, 1.2), sky),
              K.box('cupboards', (x0+.0002, -.5, g+.0002), (x0+.6, y1-.0002, .05), white, .004, 1)]
    parts += [K.box(f'lamp_{i}', (x-.2, y-.2, h-.03), (x+.2, y+.2, h-.0004), lamp, .01, 2) for i, (x, y) in enumerate(((-.2, -1.6), (-2.2, -1.2)))]
    return K.cut_up(parts)


def _ring(name, r, z, wire, mat, n=72, m=10):
    return K.revolve(name, [(r+wire*cos(2*pi*k/m), z+wire*sin(2*pi*k/m)) for k in range(m)], mat, n)


@K.model
def spice_rack(jars=(), low=tuple(range(8)), first=-20., bag=None, upper=.1445, at=.074, hoop=(0, 0, -109)):
    """Round two-storey rack of chromed wire for spice jars, with two hoops as a handle. Origin on the table under its middle. A storey is an open grid of rings and spokes with a guard ring round it.
    jars: angles (degrees) of jars that stand in the upper storey for good; low: which of the eight places below are taken; bag: angle of a flat green tea bag that lies on the upper storey and leans on its guard ring; hoop: middle and direction of the two hoops."""
    steel = K.material('rack_chrome', (.72, .73, .74), .16, .95)
    w = .0013
    parts = []
    for s, z, rim, guard, up in (('low', .0062, .0815, .0895, .045), ('up', upper-w, .0910, .1010, upper+.0240)):
        parts += [_ring(f'{s}_rim', rim, z, w, steel), _ring(f'{s}_mid', .0605, z, w, steel),
                  _ring(f'{s}_in', .0330, z, w, steel, 48), _ring(f'{s}_guard', guard, up, w, steel)]
        for i in range(8):
            a = radians(first+22.5+45*i)
            c, d = cos(a), sin(a)
            parts.append(K.sweep(f'{s}_spoke_{i}', K.smooth([(.030*c, .030*d, z-2*w), (rim*c, rim*d, z-2*w),
                    ((guard+.0006)*c, (guard+.0006)*d, z+.012),
                    ((guard+.0022)*c, (guard+.0022)*d, up+.002)], 4), K.circle(w, 8), steel, (-d, c, 0)))
    parts += [_ring('foot', .066, .0016, .0016, steel)]
    for i in range(3):
        a = radians(first+22.5+120*i)
        parts.append(K.sweep(f'leg_{i}', [(.066*cos(a), .066*sin(a), .0016), (.066*cos(a), .066*sin(a), .0050)], K.circle(.0014, 8), steel))
    q = radians(hoop[2])
    e, f = np.array([cos(q), sin(q)]), np.array([-sin(q), cos(q)])
    for i, s in enumerate((1, -1)):
        o = .013*s*f
        path = [(-.0283, .004), (-.0283, .241), (-.0255, .2495), (-.0155, .2555), (0, .2578), (.0155, .2555), (.0255, .2495), (.0283, .241), (.0283, .004)]
        path = [path[0]]+[tuple(p) for p in K.smooth(path[1:-1], 5)]+[path[-1]]
        parts.append(K.sweep(f'hoop_{i}', [(*(p[0]*e+o+hoop[:2]), p[1]) for p in path], K.circle(.0016, 10), steel, (*f, 0)))
    ob = parts[0]
    ob = K.gather('rack', parts)
    out = [ob]

    def jar(name, a, z, dark):
        j = spice_jar(dark=dark)[0]
        j.name = name
        return K.move(j, (at*cos(radians(a)), at*sin(radians(a)), z), (0, 0, 40*a % 360))
    out += [jar(f'jar_low_{i}', first+45*i, .0077, i % 3 == 1) for i in low]
    out += [jar(f'jar_up_{i}', a, upper+.0002, i % 2 == 0) for i, a in enumerate(jars)]
    if bag is not None:
        green, black = K.material('teabag_green', (.42, .60, .10), .5), K.material('teabag_black', (.03, .06, .045), .5)
        c, d = cos(radians(bag)), sin(radians(bag))
        b = K.box('tea_bag', (-.034, -.021, 0), (.034, .021, .004), green, .0012, 2)
        K.paint(b, black, lambda c, n: c.y > .002)
        K.move(b, (0, 0, .0004), (0, -24, 0))
        lift = -min(v.co.z for v in b.data.vertices)
        out.append(K.move(b, (.074*c, .074*d, upper+.0008+lift), (0, 0, bag)))
    return out


def _tea(path):
    im = Image.new('RGB', (560, 360), (150, 190, 36))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 560, 170), fill=(18, 40, 30))
    d.rectangle((40, 60, 220, 330), fill=(196, 202, 190))
    for i in range(9):
        d.rectangle((56, 80+24*i, 200-(i*37) % 60, 88+24*i), fill=(70, 80, 66))
    d.rectangle((330, 40, 540, 80), fill=(196, 202, 190))
    im.save(path)
    return path


@K.model
def tea_box(size=(.076, .137, .086), flap=.055, narrow=0):
    """Open carton of tea bags: green below, black above, its white-lined lid standing up at the +y end's long side. Origin under its middle, the short side along x. narrow: how much shorter the lid's free edge is."""
    a, b, h = size[0]/2, size[1]/2, size[2]
    green, dark = K.material('tea_green', (.55, .70, .11), .5), K.material('tea_dark', (.045, .11, .075), .5)
    paper = K.material('tea_paper', (.66, .68, .64), .8)
    box = K.box('box', (-a, -b, 0), (a, b, h), green, .0012, 1)
    K.cut(box, K.box('hollow', (-a+.002, -b+.002, .012), (a-.002, b-.002, h+.02), paper))
    K.paint(box, dark, lambda c, n: c.z > h-.001 and False)
    label = K.box('label', (-a-.0006, -b+.002, .002), (-a+.0004, b-.002, h-.002), K.material('tea_label', rough=.5, image=_tea(K.TEX/'microwave_tea.png')))
    K.fit_uv(label, (-b, 0), (b, h), (1, 2), flip=True)
    lid = K.box('lid', (0, -b+.002, 0), (.0016, b-.002, flap), paper, .0004, 1)
    if narrow:
        for v in lid.data.vertices:
            v.co.y *= 1-narrow*v.co.z/flap/(2*b)
        K.paint(lid, dark, lambda c, n: n.x > .5)
    K.move(lid, (a-.004, 0, h-.012), (0, 12, 0))
    bags = [K.box(f'bag_{i}', (-a+.006, -b+.008+.0125*i, .0122), (a-.006, -b+.016+.0125*i, h-.012-.004*(i % 3)), green, .001, 1) for i in range(9)]
    return [box, label, lid]+bags


@K.model
def paper_bag(size=(.087, .072, .345), lean=2., side=-.036):
    """Brown paper carrier bag that stands crooked: its top is side metres further along x; a red print on it."""
    a, b, h = size[0]/2, size[1]/2, size[2]
    brown, red = K.material('bag_brown', (.44, .335, .235), .9), K.material('bag_red', (.72, .20, .11), .8)
    loops = [[(x*k+dx+side*(z/h)**1.3, y*m, z) for x, y in K.rounded_rect((-a, -b), (a, b), .006, 3)] for z, k, m, dx in ((0, .97, .98, 0),
            (.004, 1, 1, 0), (.10, 1.0, .96, .001), (.20, .90, .84, -.001), (.29, .74, .66, .001), (h, .63, .50, 0))]
    ob = K.loft('bag', loops, brown)
    K.move(ob, (0, 0, .0), (-lean, 0, 0))
    lift = -min(v.co.z for v in ob.data.vertices)
    K.move(ob, (0, 0, lift))
    return [ob, K.move(K.box('print', (-.034, -b-.0012, .012), (a-.004, -b+.004, .019), red, .001, 1), (0, 0, lift))]


@K.model
def waste_bucket(r=(.095, .124), height=.215):
    """Pale plastic bucket with a pink band under its rim and a white bin liner that stands out of it."""
    pale, pink = K.material('bucket_pale', (.72, .73, .75), .35), K.material('bucket_pink', (.90, .55, .47), .4)
    foil = K.material('bucket_liner', (.80, .81, .82), .45)
    a, b = r
    q = lambda z: a+(b-a)*z/height
    ob = K.revolve('bucket', [(0, .004), (a-.012, .004), (a-.006, 0), (a-.001, .001), (a, .005), (q(.170), .170),
                              (q(.171)+.0035, .172), (q(.200)+.0035, .200), (q(height)+.002, height),
                              (q(height)-.004, height), (a-.004, .009), (0, .009)], pale, 64)
    K.paint(ob, pink, lambda c, n: .1705 < c.z < .2005 and np.hypot(c.x, c.y) > q(c.z)+.001)
    n, loops = 72, []
    for z, k, amp in ((.02, .80, .000), (.10, .90, .001), (.2145, .955, .002), (.232, 1.05, .004), (.275, 1.10, .008),
                      (.325, 1.05, .010), (.360, .98, .013), (.372, .80, .016), (.300, .50, .010), (.260, .10, 0)):
        loops.append([((q(min(z, height))*k+amp*(sin(7*t)+.6*sin(13*t+1)+.5*sin(23*t)))*cos(t),
                       (q(min(z, height))*k+amp*(sin(7*t)+.6*sin(13*t+1)+.5*sin(23*t)))*sin(t),
                       z) for t in (2*pi*i/n for i in range(n))])
    return [ob, K.loft('liner', loops[:], foil)]


@K.model
def measuring_scoop(r=.036, height=.036, handle=.095, fill=None):
    """Round steel measuring cup with a flat strap handle along -x. fill: colour of what lies in it."""
    steel = K.material('scoop_steel', (.50, .49, .47), .3, .85)
    t = .0012
    ob = K.revolve('cup', [(0, 0), (r-.005, 0), (r-.001, .003), (r, .008), (r, height-.001), (r+.0008, height),
                           (r-t, height), (r-t, .008), (r-.005, .0035), (0, .0030)], steel, 56)
    K.join(ob, K.box('handle', (-r-handle, -.006, height-.0036), (-r+.0009, .006, height-.0014), steel, .0008, 1))
    out = [ob]
    if fill:
        rng = np.random.default_rng(9)
        out.append(K.revolve('content',
                             [(0, .0032), (r-.008, .0032), (r-.0035, .0090), (r-.0035, .0140), (r*.5, .0180), (0, .0160)],
                             K.material(f'scoop_{fill[0]:.2f}', fill, .6), 24))
    return out


def _pepper(path):
    """What shows on a clear plastic spice bottle: red labels, a bar code, a black field, brown grains between them. Over the angle (u) and from the shoulder down (v)."""
    w, h = 1024, 384
    n = .6*T._noise(h, w, (110, 220), 131)+.4*T._noise(h, w, (30, 60), 133)
    rgb = T._mix([.24, .20, .15], [.55, .50, .42], np.clip((n-.3)*2.4, 0, 1))
    rgb[:int(.42*h)] = T._mix([.55, .54, .51], [.68, .67, .64], np.clip((n[:int(.42*h)]-.3)*2.4, 0, 1))
    im = Image.fromarray((np.clip(rgb, 0, 1)*255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    red = (214, 38, 16)
    d.rectangle((40, 30, 410, 320), fill=red)
    d.rectangle((40, 90, 120, 270), fill=(24, 22, 24))
    for i in range(9):
        d.line((56, 104+18*i, 108, 104+18*i), fill=(200, 200, 196), width=4)
    d.rectangle((150, 80, 330, 275), fill=(236, 236, 232))
    for i in range(22):
        d.rectangle((170, 98+7*i, 310, 100+7*i+(i*5) % 4), fill=(36, 36, 38))
    d.rectangle((520, 30, 960, 320), fill=red)
    d.rectangle((590, 70, 890, 150), fill=(240, 236, 226))
    d.rectangle((610, 180, 870, 290), fill=(36, 30, 30))
    im.save(path)
    return path


@K.model
def pepper_bottle(r=.0265, height=.127):
    """Clear plastic bottle of ground spice with red labels: a body of 53 mm, a neck of 43 mm to hold it by, a red cap of 49 mm. Stands on its foot; drawn solid."""
    k = height/.127
    clear, cap, red = K.material('pepper_clear', (.60, .58, .54), .14), K.material('pepper_cap', (.66, .025, .012), .35), K.material('pepper_red', (.68, .035, .012), .35)
    line = [(0, .0020), (r-.009, .0020), (r-.0065, 0), (r-.0035, 0), (r-.0008, .0024), *[(r, .0060+(.0660*k-.0060)*i/10) for i in range(11)], (r-.0016, .0700*k), (.0222, .0738*k),
            *[(.0215, h*k) for h in (.0756, .0771, .0811, .0851, .0891, .0931, .0974, .0990)], (.0221, .1008*k), (.0240, .1034*k), (.0244, .1045*k), (.0244, .1068*k),
            *[(.0246, .1072*k+(height-.0030-.1072*k)*i/4) for i in range(5)], (.0236, height-.0008), (.0215, height), (0, height)]
    ob = K.revolve('bottle', line, clear, 64)
    K.paint(ob, cap, lambda c, n: c.z > .1070*k)
    K.paint(ob, red, lambda c, n: .0770*k < c.z < .0975*k and np.hypot(c.x, c.y) > .0210 and (np.degrees(np.arctan2(c.y, c.x))+360) % 360 % 180 < 118)
    side = K.material('pepper_label', rough=.22, image=_pepper(K.TEX/'microwave_pepper.png'))
    K.paint(ob, side, lambda c, n: .0065 < c.z < .0665*k and np.hypot(c.x, c.y) > r-.001)
    uv, me = ob.data.uv_layers['UVMap'].data, ob.data
    for p in me.polygons:
        if p.material_index == len(me.materials)-1:
            for i in p.loop_indices:
                uv[i].uv = uv[i].uv[0], (me.vertices[me.loops[i].vertex_index].co.z-.0060)/(.0610*k)
    return [ob]


@K.model
def measuring_jug(r=(.0455, .0635), height=.117):
    """Measuring jug of milky clear plastic with a spout at -y and a strap handle at +y, red marks on its side. Our pictures know no clear things: it is drawn milky."""
    milk, mark = K.material('jug_milk', (.70, .71, .70), .3), K.material('jug_marks', (.62, .10, .07), .5)
    a, b = r
    t = .0018
    n = 72

    def ring(q, z, lip=0):
        out = []
        for i in range(n):
            g = 2*pi*i/n
            s = max(0, 1-abs((g-1.5*pi)/.32))**1.5*lip
            out.append(((q+s)*cos(g), (q+s)*sin(g), z))
        return out
    q = lambda z: a+(b-a)*z/height
    loops = [ring(a-.004, 0), ring(a-.0008, .0012),
             ring(q(.005), .005)]+[ring(q(z), z, .014*max(0, (z/height-.72)/.28)) for z in np.linspace(.01, height-.003, 9)]
    loops += [ring(b+.0022, height-.0022, .014), ring(b+.0022, height, .014),
              ring(b-t, height, .014)]+[ring(q(z)-t, z, .014*max(0, (z/height-.72)/.28)) for z in np.linspace(height-.003, .01, 9)]+[ring(a-.004, .0025)]
    ob = K.loft('jug', loops, milk)
    path = [(0, b-.0010, height-.0090), (0, b+.012, height-.0060), (0, b+.026, height-.0070), (0, b+.031, height-.016),
            (0, b+.030, height-.045), (0, b+.024, height-.078)]
    handle = K.sweep('handle', K.smooth(path, 6), [(x, y) for x, y in K.rounded_rect((-.0085, -.0018), (.0085, .0018), .0012, 3)], milk, (1, 0, 0))
    marks = []
    for i in range(9):
        z = .022+.0095*i
        marks.append(K.move(K.box(f'mark_{i}', (q(z)-.0012, -.006-.004*(i % 2), z), (q(z)+.0006, .006, z+.0012), mark, .0002, 1), (0, 0, 0), (0, 0, 200)))
    return [ob, handle]+marks


@K.model
def black_remote(size=(.048, .175, .021)):
    """Black remote control that lies on the table, its keys upward, long along y."""
    a, b, h = size[0]/2, size[1]/2, size[2]
    ob = K.box('remote', (-a, -b, 0), (a, b, h), K.material('blackremote', (.035, .036, .04), .45), .005, 4)
    key = K.material('blackremote_key', (.16, .165, .17), .5)
    return [ob]+[K.box(f'key_{i}_{j}', (-.015+.013*i-.004, -b+.020+.017*j, h-.001),
                       (-.015+.013*i+.006, -b+.029+.017*j, h+.0014), key, .0008, 2) for i in range(3) for j in range(8)]


# ---- the kitchen with the dish rack: its models live in a frame turned 4.7 degrees to the arm's, u across the counter toward the wall, v along it toward the far end of the sink

@K.model
def pink_plate(r=.0925, height=.023):
    """Small deep plate of see-through pink plastic, drawn solid: 185 mm across, a flat well with rings, a wall that flares by 27 degrees. Stands on its foot."""
    pink = K.material('pink_plate', (.80, .085, .23), .22)
    out = [(0, .0012), (.020, .0012), (.040, .0012), (.060, .0012), (.0630, 0), (.0680, 0), (.0730, .0012), (.0785, .0034), (.0822, .0058), (.0846, .0085), (.0872, .0137), (.0898, .0188), (.0921, .0233), (.0917, .0240)]
    back = [(.0898, .0239), (.0873, .0200), (.0847, .0150), (.0821, .0098), (.0800, .0076), (.0765, .0055), (.0715, .0041), (.0660, .0038), (.0560, .0038), (.0552, .0043), (.0540, .0038), (.0440, .0038), (.0432, .0043), (.0420, .0038), (.0320, .0038), (.0312, .0043), (.0300, .0038),
            (.0200, .0038), (.0192, .0043), (.0180, .0038), (0, .0038)]
    k, q = r/.0925, height/.023
    return [K.revolve('plate', [(a*k, b*q) for a, b in out+back], pink, 96)]


def _wire(name, path, r, mat, up=(0, 0, 1), step=.012, turn=5):
    """A bent round wire with a ring of points every `step`."""
    P = [np.array(p, float) for p in (K.smooth(path, turn) if turn else path)]
    out = [P[0]]
    for a, b in zip(P, P[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b-a)/step)))
        out += [a+(b-a)*i/n for i in range(1, n+1)]
    return K.sweep(name, [tuple(p) for p in out], K.circle(r, 10), mat, up)


@K.model
def dish_rack():
    """Dish rack of chromed wire on a grey tray: along the side to the sink a rail and five grey oval paddles behind it, a steel panel along its short side, a grey wall at its far end. In the room's frame, z over the counter."""
    wire, grey = K.material('dr_wire', (.70, .70, .69), .22, .85), K.material('dr_grey', (.17, .18, .175), .6)
    steel, tray = K.material('dr_steel', (.40, .39, .37), .33, .8), K.material('dr_tray', (.24, .265, .26), .55)
    z0, parts = .064, []
    U = [.5115, .5745, .6340, .6939, .7560]
    # Tray: a flat pan with a lip that sticks out over the sink in the middle.
    lip = [(.470, -.500), (.800, -.500), (.800, -.176), (.785, -.164), (.735, -.160), (.715, -.135), (.700, -.122),
           (.590, -.122), (.572, -.135), (.552, -.160), (.500, -.176), (.470, -.196)]
    pan = K.extrude('tray', lip, .080, .092, tray, .003, 2)
    K.cut(pan, K.extrude('inside', [(.478, -.492), (.792, -.492), (.792, -.196), (.478, -.196)], .084, .12, tray))
    parts.append(pan)
    parts += [K.box(f'tray_foot_{i}', (u-.012, v-.012, z0+.0002), (u+.012, v+.012, .0798), grey, .002,
                    1) for i, (u, v) in enumerate(((.51, -.47), (.76, -.47), (.52, -.22), (.76, -.22)))]
    # Rail round the corner to the sink, and a second one 2 cm lower and further in.
    parts.append(_wire('rail', [(.4665, -.490, .1925), (.4665, -.300, .1925), (.4665, -.246, .1925), (.4760, -.217, .1925),
                                (.5030, -.2035, .1925), (.5300, -.2024, .1925), (.6500, -.2024, .1925),
                                (.7950, -.2024, .1925)], .0021, wire, turn=4, step=.008))
    parts.append(_wire('rail_low', [(.4860, -.2310, .1700), (.6500, -.2310, .1700), (.7950, -.2310, .1700)], .0018, wire, turn=0, step=.008))
    parts += [_wire('post_a', [(.4665, -.252, .1902), (.4665, -.252, .0845)], .0021, wire, (1, 0, 0), turn=0),
              _wire('post_b', [(.7950, -.2050, .1960), (.7950, -.2050, .0845)], .0021, wire, (1, 0, 0), turn=0)]
    # Wires of the floor: low, then a step up to the low rail.
    for i in range(10):
        u = .4963+.0305*i+.008
        parts.append(_wire(f'floor_{i}',
                           [(u, -.488, .1480), (u, -.325, .1480), (u, -.300, .1530), (u, -.275, .1660), (u, -.250, .1700), (u, -.2330, .1700)],
                           .0017, wire, turn=4))
    parts += [_wire(f'cross_{i}', [(.474, v, .1444), (.795, v, .1444)], .0018, wire, turn=0) for i, v in enumerate((-.470, -.410, -.350))]
    # Paddles on loops of wire that come up behind the rail.
    a = radians(15.3)
    for i, u in enumerate(U):
        for s in (-1, 1):
            parts.append(_wire(f'loop_{i}{"ab"[s > 0]}', [(u+.0135*s, -.330, .1405), (u+.0135*s, -.225, .1330),
                    (u+.0135*s, -.196, .1345), (u+.0135*s, -.1875, .1450), (u+.0135*s, -.1825, .1630),
                    (u+.0135*s, -.1777, .1800)], .0017, wire, turn=4))
        o = K.extrude(f'paddle_{i}', K.oval(0, 0, .0152, .0290, .0290, 2.35, 40), -.0032, .0032, grey, .0018, 2)
        K.move(o, rot=(90, 0, 0))
        K.move(o, rot=(-np.degrees(a), 0, 0))
        parts.append(K.move(o, (u, -.1750, .1880)))
    # Steel panel along the short side, grey wall at the far end.
    parts += [K.box('panel', (.4620, -.498, .100), (.4642, -.262, .1915), steel, .0006, 1),
              K.box('end', (.4650, -.506, .100), (.7980, -.500, .208), grey, .002, 2)]
    return parts


def _granite(path):
    n = 1024
    a, b, c = T._noise(n, n, (7, 11), 5), T._noise(n, n, (60, 60), 6), T._noise(n, n, (3, 16), 9)
    rgb = T._mix([.040, .050, .038], [.150, .170, .125], np.clip(a*1.5-.25, 0, 1))
    rgb = T._mix(rgb, [.235, .235, .185], np.clip((c-.55)*2.6, 0, 1)*.6)
    rgb = T._mix(rgb, [.02, .025, .02], np.clip((b-.52)*4, 0, 1)*.6)
    T._save(path, rgb)
    return path


def _slates(path):
    """Rough slate tiles 98 by 49 mm in running bond: olive, rust, blue-grey, nearly black. One picture is 8 by 8 of them."""
    w, h, r = 1024, 512, np.random.default_rng(8)
    im = Image.new('RGB', (w, h), (30, 27, 23))
    d = ImageDraw.Draw(im)
    tone = [(92, 84, 60), (74, 72, 58), (104, 80, 52), (52, 54, 52), (118, 102, 76), (40, 40, 40), (84, 66, 48)]
    for j in range(8):
        for i in range(-1, 9):
            x = i*128+(64 if j % 2 else 0)
            c = np.array(tone[int(r.integers(len(tone)))] if 0 <= i < 7+(j % 2 == 0) else tone[j % len(tone)])
            d.rectangle((x+3, j*64+3, x+124, j*64+60), fill=tuple(int(q) for q in c))
    a = np.asarray(im, float)/255*(.72+.56*T._noise(h, w, (18, 36), 31))[..., None]
    T._save(path, np.clip(a, 0, 1))
    return path


@K.model
def basin_unit(ground=-.85, floor=-.1612, tilt=(0, .07)):
    """Counter of green stone with a white sink let into it, wooden cupboards below, tap and soap pump. floor and tilt: height of the sink's floor under the plate and how it falls to the drain."""
    stone, white = K.material('bu_stone', rough=.18, image=_granite(K.TEX/'microwave_granite.jpg')), K.material('bu_white', (.84, .81, .72), .16)
    wood, black, steel = K.material('bu_wood', rough=.4, image=T.wood(K.TEX/'microwave_cupboard.jpg')), K.material('bu_black', (.025, .023, .022), .28), K.material('bu_steel', (.50, .49, .46), .25, .85)
    top, a, b, c, d = .064, .337, .700, -.140, .586
    slab_ = K.box('counter', (.242, -1.30, top-.040), (.8498, 1.70, top), stone, .006, 2)
    K.cut(slab_, K.extrude('hole', K.rounded_rect((a, c), (b, d), .050, 8), 0, .1, stone))
    K.box_uv(slab_, .55)
    # The sink: a tub whose floor falls a little to the drain.
    f = np.radians(4.7)
    pu, pv = .4945*cos(f)+.1167*sin(f), -.4945*sin(f)+.1167*cos(f)
    fall = lambda u, v: floor+.0002-(-tilt[0]*(u-pu)*-1+tilt[1]*(v-pv))
    def ring(g, z, r=.05):
        return [(p[0], p[1], fall(*p[:2])+z if z < .02 else z-.2) for p in K.rounded_rect((a+g, c+g), (b-g, d-g), r, 8)]
    lo = -.2
    tub = K.loft('sink', [ring(-.018, -.022, .06), ring(-.018, .2+.0236, .06), ring(.0006, .2+.0236), ring(.0012, .2-.02), ring(.0045, .2-.10, .055), ring(.0085, .0190, .055), ring(.0120, .0085, .052), ring(.0200, .0015, .048), ring(.0300, 0, .040)], white)
    parts = [slab_, tub]
    q = (.522*cos(f)+.261*sin(f), -.522*sin(f)+.261*cos(f))
    n = (float(np.degrees(-tilt[1])), float(np.degrees(tilt[0])), 0)
    parts += [K.move(K.revolve('drain', [(0, .0002), (.056, .0002), (.057, .0012), (.042, .0016), (0, .0016)], steel, 40), (*q, fall(*q)+.0004), n), K.move(K.revolve('drain_hole', [(0, .0021), (.038, .0021), (.038, .0026), (0, .0026)], black, 32), (*q, fall(*q)+.0004), n)]
    # Cupboards under the counter.
    parts.append(K.box('cupboards', (.272, -1.30, ground+.0002), (.292, 1.70, .0238), wood))
    for i in range(6):
        y = -1.28+.49*i
        parts += [K.box(f'door_{i}', (.254, y+.004, ground+.10), (.2718, y+.482, -.150), wood, .004, 1), K.box(f'drawer_{i}', (.254, y+.004, -.142), (.2718, y+.482, .010), wood, .004, 1),
                  K.move(K.revolve(f'knob_{i}', [(0, 0), (.007, 0), (.007, .010), (.014, .018), (.010, .024), (0, .026)], black, 14), (.2538, y+.24, -.066), (0, -90, 0))]
    # Tap, soap pump.
    parts += [K.move(K.revolve('tap', [(0, 0), (.030, 0), (.030, .010), (.023, .022), (.020, .060), (.020, .120), (.024, .125), (.024, .150), (.018, .165), (.017, .200), (0, .200)], black, 28), (.800, .222, top+.0002)),
              _wire('spout', [(.800, .222, top+.196), (.800, .222, top+.225), (.785, .224, top+.250), (.750, .230, top+.258), (.700, .240, top+.262), (.655, .250, top+.255), (.640, .252, top+.235)], .0105, black, (0, 1, 0), turn=5),
              _wire('tap_lever', [(.803, .216, top+.258), (.812, .180, top+.272), (.822, .150, top+.276)], .0050, black, turn=4),
              K.move(K.revolve('pump', [(0, 0), (.020, 0), (.020, .008), (.011, .014), (.010, .060), (.013, .064), (.013, .085), (0, .085)], black, 20), (.7895, .1207, top+.0002)), _wire('pump_nose', [(.7895, .1207, top+.086), (.7895, .1207, top+.098), (.770, .122, top+.104), (.742, .124, top+.094)], .0048, black, (0, 1, 0), turn=4)]
    return parts


@K.model
def basin_room(ground=-.85, light=9.):
    """The kitchen around it at night: slate tiles behind the counter, a white window sill with a plant, soap and a cup, a black window, dark curtains, wooden cupboards; bowls, soap and a cloth on the counter."""
    g, h, top = ground, 1.75, .064
    paint, white, slate = K.material('br_wall', (.30, .27, .19), .85), K.material('br_white', (.74, .71, .62), .45), K.material('br_slate', rough=.55, image=_slates(K.TEX/'microwave_slates.jpg'))
    planks = K.material('br_floor', rough=.35, image=T.planks(K.TEX/'microwave_planks.jpg'))
    lamp, night, cloth = K.material('br_lamp', (1., .84, .62), .5, emit=light), K.material('br_night', (.012, .013, .014), .06), K.material('br_curtain', (.040, .030, .036), .95)
    wood, black = K.material('bu_wood', rough=.4, image=T.wood(K.TEX/'microwave_cupboard.jpg')), K.material('br_black', (.025, .025, .027), .35)
    orange, green, red = K.material('br_orange', (.88, .17, .025), .35), K.material('br_leaf', (.25, .33, .22), .7), K.material('br_cup', (.85, .11, .02), .4)
    x0, x1, y0, y1 = -2.6, .975, -2.4, 2.4
    parts = shell('', x0, x1, y0, y1, h, g, paint, planks, .9, white)
    tiles = K.box('slates', (.8502, y0+.0002, .0), (x1-.0002, y1-.0002, .3298), slate)
    parts += [K.box_uv(tiles, .784), K.box('sill', (.832, -.30, .3300), (x1-.0002, .640, .3470), white, .004, 2), K.box('pane', (x1-.006, -.2998, .3472), (x1-.0002, .600, 1.35), night), K.box('mullion', (x1-.030, .235, .3472), (x1-.0064, .275, 1.35), white, .003, 1),
              K.box('side_wall_a', (.8502, y0+.0002, .3300), (x1-.0002, -.3004, h-.0002), paint), K.box('side_wall_b', (.8502, .6402, .3300), (x1-.0002, y1-.0002, h-.0002), paint), K.box('over', (.8502, -.3002, 1.3502), (x1-.0002, .6400, h-.0002), paint)]
    def curtain(name, y, wide, z, folds, x=.8300):
        n = 48
        line = [(x+.010*sin(2*pi*folds*i/n), y+wide*i/n) for i in range(n+1)]
        return K.extrude(name, line+[(p+.007, q) for p, q in line[::-1]], z, h-.002, cloth)
    parts += [curtain('curtain_right', -.300, .235, .3480, 4), curtain('curtain_low', -.330, .20, .2300, 3, .8080), curtain('curtain_left', .660, .55, .100, 7)]
    # On the sill.
    pot = K.revolve('flower_pot', [(0, 0), (.036, 0), (.046, .082), (.042, .082), (.036, .070), (0, .070)], white, 28)
    parts.append(K.move(pot, (.905, .465, .3472)))
    r = np.random.default_rng(4)
    for i in range(46):
        t, s = r.uniform(0, 2*pi), r.uniform(.1, 1.)
        p, z = (.028*s*cos(t), .062*s*sin(t)), .085+.11*r.uniform(.2, 1)*(1.15-.5*s)
        leaf = K.revolve(f'leaf_{i}', [(0, -.010), (.0085, -.003), (.0075, .004), (0, .010)], green, 7)
        parts.append(K.move(leaf, (.905+p[0], .465+p[1], .3472+z), (float(r.uniform(-60, 60)), float(r.uniform(-60, 60)), 0)))
    bottle = K.material('br_bottle', (.50, .56, .22), .3)
    parts += [K.move(K.revolve('sill_soap', [(0, 0), (.026, 0), (.028, .004), (.028, .110), (.012, .135), (.012, .150), (.006, .152), (.006, .178), (0, .178)], bottle, 24), (.905, .275, .3472)), K.move(K.revolve('sill_cup', [(0, 0), (.027, 0), (.034, .098), (0, .098)], red, 28), (.895, .036, .3472))]
    # On the counter.
    for i, z in enumerate((0, .024)):
        parts.append(K.move(K.revolve(f'orange_bowl_{i}', [(0, .001), (.032, .001), (.034, 0), (.052, .024), (.060, .050), (.0585, .050), (.0502, .026), (.033, .0040), (0, .0040)], orange, 40), (.782, -.004, top+.0004+z)))
    body, label = K.material('br_soap', (.78, .74, .60), .35), K.material('br_label', (.78, .30, .10), .5)
    soap = K.revolve('hand_soap', [(0, 0), (.036, 0), (.039, .005), (.039, .030), (.039, .100), (.037, .118), (.018, .138), (.018, .152), (.010, .154), (.010, .172), (0, .172)], body, 32)
    K.paint(soap, label, lambda c, n: .02 < c.z < .088 and np.hypot(c.x, c.y) > .038 and c.x < .015)
    parts += [K.move(soap, (.769, .571, top+.0004)), K.box('soap_nose', (.722, .565, top+.166), (.775, .577, top+.174), black, .002, 1)]
    parts.append(K.extrude('blue_cloth', [(.655, .645), (.845, .660), (.835, .800), (.640, .790)], top+.0004, top+.0060, K.material('br_cloth', (.16, .33, .62), .9), .002, 2))
    rub = K.material('br_rubber', (.050, .052, .054), .6)
    parts.append(K.move(K.revolve('stopper', [(0, 0), (.036, 0), (.037, .003), (.034, .008), (.022, .012), (.0165, .015), (.0165, .036), (0, .036)], rub, 36), (.430, -.200, top+.0004)))
    parts += [K.box('machine', (.60, -1.18, top+.0004), (.82, -.90, .34), black, .012, 2), K.box('white_board', (.560, -.622, top+.0004), (.700, -.606, .345), white, .002, 1)]
    # Hanging cupboard to the right, a table far behind.
    parts += [K.box('cupboard', (.545, -1.60, .490), (.8498, -.335, 1.25), wood, .003, 1), K.box('cupboard_door', (.527, -.935, .500), (.5448, -.345, 1.24), wood, .005, 1), K.box('cupboard_door_b', (.527, -1.595, .500), (.5448, -.945, 1.24), wood, .005, 1)]
    parts += [K.box('far_table', (-1.6, 1.7, g+.45), (-.7, 2.2, g+.48), black, .003, 1)]+[K.box(f'far_leg_{i}', (x, y, g+.0002), (x+.04, y+.04, g+.4498), black) for i, (x, y) in enumerate(((-1.58, 1.72), (-.76, 1.72), (-1.58, 2.14), (-.76, 2.14)))]
    parts += [K.box(f'lamp_{i}', (x-.12, y-.12, h-.03), (x+.12, y+.12, h-.0004), lamp, .01, 2) for i, (x, y) in enumerate(((.42, .22), (-.9, .9)))]
    return K.cut_up(parts)


@K.model
def pot_lid(r=.066):
    """Glass lid with a steel edge and a knob, drawn solid."""
    glass, steel = K.material('lid_glass', (.62, .63, .58), .08), K.material('lid_steel', (.60, .58, .54), .2, .85)
    ob = K.revolve('lid', [(0, .010), (.030, .009), (r-.006, .0015), (r-.002, 0), (r, .001), (r, .004), (r-.003, .006),
                           (.050, .0115), (.030, .0150), (.011, .0170), (.007, .019), (.007, .026), (.016, .032),
                           (.018, .040), (.012, .046), (0, .047)], glass, 48)
    K.paint(ob, steel, lambda c, n: np.hypot(c.x, c.y) > r-.0045 or c.z > .018)
    return [ob]


@K.model
def sponge_basket(size=(.075, .125, .050)):
    """Small wire basket that hangs on the wall of the sink (at +x), a green and yellow sponge upright in it."""
    a, b, h = size
    wire = K.material('dr_wire', (.70, .70, .69), .22, .85)
    ringz = lambda n, z: _wire(n, [(a/2, -b/2, z), (-a/2, -b/2, z), (-a/2, b/2, z), (a/2, b/2, z)], .0015, wire, turn=0)
    parts = [ringz('rim', h), ringz('foot', .002)]
    for i in range(6):
        y = -b/2+.006+(b-.012)*i/5
        parts.append(_wire(f'rib_{i}', [(-a/2+.0002, y, h-.0034), (-a/2+.0002, y, .0054)], .0014, wire, (0, 1, 0), turn=0))
        parts.append(_wire(f'rung_{i}', [(-a/2+.004, y, .0056), (a/2, y, .0056)], .0014, wire, turn=0))
    s = K.box('sponge', (-.0335, -.036, .0075), (.0265, .030, .100), K.material('sponge_yellow', (.72, .62, .07), .95), .003, 2)
    K.move(s, (0, 0, 0))
    K.paint(s, K.material('sponge_green', (.010, .10, .085), .95), lambda c, n: n.x < -.3 or c.x < .004)
    return parts+[s]


@K.model
def yellow_spatula(length=.175):
    """Small see-through yellow spatula, lies flat with its long axis along x."""
    m = K.material('spatula_yellow', (.80, .74, .10), .3)
    return [K.extrude('spatula', [(0, -.010), (.050, -.012), (.075, -.006), (length-.01, -.005), (length, 0), (length-.01, .005), (.075, .006), (.050, .012), (0, .010)], 0, .0045, m, .0012, 2)]
