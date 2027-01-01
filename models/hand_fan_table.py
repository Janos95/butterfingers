"""(glove recordings of): a printed cloth table with a paper bucket and blocks, a hand fan on an ash table, and what stands beside them."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T

GROUND = -.74


def _daisy_cloth(path, a, b, drop):
    """Print of the cloth, metres from the table's middle: a beige runner along the table with a white daisy and two words, lace lines, pink and white checks behind and in front of it."""
    from PIL import Image, ImageDraw, ImageFont
    k, W, H = 1300, 2*(a+drop), 2*(b+drop)
    w, h = round(W*k), round(H*k)
    y, x = np.mgrid[0:h, 0:w]/k
    x, y = x-W/2, H/2-y
    s = .026
    t = ((x/s % 2) < 1)*.5+((y/s % 2) < 1)*.5
    rgb = T._mix([.930, .895, .895], [.820, .740, .700], t)
    noise = T._noise(h, w, (90, 90), 3)
    beige = T._mix([.800, .640, .520], [.760, .600, .485], noise)
    runner = (y > -.250) & (y < .055) & (x > -.368)
    rgb = np.where(runner[..., None], beige, rgb)
    rgb = np.where((x < -.368)[..., None], [.90, .89, .88], rgb)
    im = Image.fromarray((np.clip(rgb, 0, 1)*255).astype(np.uint8))
    d, at = ImageDraw.Draw(im), lambda u, v: ((u+W/2)*k, (H/2-v)*k)
    for v in (-.240, .046):
        for u in np.arange(-.366, a+drop, .011):         # lace
            q = at(u, v)
            d.ellipse([q[0]-6, q[1]-3, q[0]+6, q[1]+3], outline=(246, 236, 224), width=2)
    c, r = np.array([.061, -.098]), .088
    for j in range(5):
        g = 2*pi*j/5+1.35
        u, v = np.array([cos(g), sin(g)]), np.array([-sin(g), cos(g)])
        f = np.linspace(0, 1, 40)
        half = .40*r*np.sin(pi*f**.8)**.7
        mid = c+r*(.14+.86*f)[:, None]*u
        d.polygon([at(*p) for p in np.vstack([mid+half[:, None]*v, (mid-half[:, None]*v)[::-1]])], fill=(247, 245, 244))
    q = at(*c)
    d.ellipse([q[0]-.021*k, q[1]-.021*k, q[0]+.021*k, q[1]+.021*k], fill=(228, 172, 112))
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/lato/Lato-LightItalic.ttf', round(.075*k))
    except OSError:
        font = ImageFont.load_default(round(.075*k))
    for word, u in (('Flower', -.120), ('Jasmine', .265)):
        d.text(at(u, -.085), word, fill=(246, 238, 228), font=font, anchor='mm', stroke_width=2, stroke_fill=(246, 238, 228))
    im.save(path, quality=92)
    return path


@K.model
def daisy_table(size=(.790, .575), drop=.170, leg=.70):
    """Table under a printed cloth that hangs over its edge; origin its middle, on top, the printed side with the checks is +y."""
    a, b = size[0]/2, size[1]/2
    cloth = K.material('hand_fan_table_daisy_cloth', rough=.9, image=_daisy_cloth(K.TEX/'hand_fan_table_daisy_cloth.jpg', a, b, drop))
    base = K.subdivide(K.rounded_rect((-a, -b), (a, b), .020, 6), .02)
    n, run, normal, along = len(base), 0., [], []
    for i, p in enumerate(base):
        q, s = base[i-1], base[(i+1) % n]
        l = ((s[0]-q[0])**2+(s[1]-q[1])**2)**.5
        normal.append(((s[1]-q[1])/l, -(s[0]-q[0])/l))
        along.append(run)
        run += ((s[0]-p[0])**2+(s[1]-p[1])**2)**.5
    waves, loops, flat = round(run/.15), [], []

    def ring(z, out, inset=0.):
        d = -z/drop
        w = [out-inset+d*(.008+.008*sin(2*pi*waves*s/run)) for s in along]
        loops.append([(p[0]+q[0]*k, p[1]+q[1]*k, z) for p, q, k in zip(base, normal, w)])
        flat.extend((p[0]+q[0]*(out-z), p[1]+q[1]*(out-z)) for p, q in zip(base, normal))
    steps = [-.0045-(drop-.0045)*k/6 for k in range(7)]
    ring(-.0018, -.0010)
    for z in steps:
        ring(z, .0040, .0016)
    for z in steps[::-1]:
        ring(z, .0040)
    ring(-.0012, .0030)
    ring(0, .0002)
    ob = K.loft('cloth', loops, cloth)
    uv = ob.data.uv_layers.new(name='UVMap').data
    for loop in ob.data.loops:
        x, y = flat[loop.vertex_index]
        uv[loop.index].uv = (x+a+drop)/(2*(a+drop)), (y+b+drop)/(2*(b+drop))
    white, steel = K.material('table_white', (.82, .82, .81), .5), K.material('leg_steel', (.33, .34, .35), .4, .6)
    parts = [ob, K.box('board', (-a+.004, -b+.004, -.026), (a-.004, b-.004, -.0019), white, .002, 2)]
    return parts+[K.box(f'leg_{i}{j}', (i*(a-.05)-.015, j*(b-.05)-.015, GROUND), (i*(a-.05)+.015, j*(b-.05)+.015, -.0261),
                        steel, .003, 2) for i in (-1, 1) for j in (-1, 1)]


def _tub_print(path):
    """Cream card with pale green triangles and a word, wrapped round the bucket."""
    from PIL import Image, ImageDraw, ImageFont
    w, h = 2048, 640
    im = Image.fromarray((np.clip(T._mix([.880, .865, .760], [.850, .835, .725], T._noise(h, w, (8, 24), 4)), 0, 1)*255).astype(np.uint8))
    d, g = ImageDraw.Draw(im), np.random.default_rng(96)
    for i in range(11):
        x, y, s = i*190+30, 150+130*(i % 3), 120+30*(i % 2)
        a = g.uniform(0, 2*pi)
        d.polygon([(x+s*cos(a+q), y+.8*s*sin(a+q)) for q in (0, 2.1, 4.0)], fill=[(150, 200, 180), (185, 212, 180), (168, 206, 196)][i % 3])
    font = ImageFont.load_default(64)
    for x in (380, 1400):
        d.text((x, 470), 'JUMBUCK', fill=(120, 126, 118), font=font)
    d.line([(0, 455), (w, 455)], fill=(196, 190, 160), width=5)
    im.save(path)
    return path


@K.model
def cream_bucket(rim=.0984, foot=.0860, height=.168, wall=.0030):
    """Cream paper bucket with pale green triangles, wider at the top, with a rolled rim; brown-grey inside. Its wall leans in, with points every 12 mm round the rim."""
    card = K.material('hand_fan_table_tub', rough=.55, image=_tub_print(K.TEX/'hand_fan_table_tub.png'))
    inside = K.material('hand_fan_table_tub_inside', (.62, .55, .38), .7)
    lean = lambda z: foot+(rim-.0022-foot)*z/height
    zs = [.0040, .030, .060, .090, .120, .150, height-.006]
    out = [(0, .0004), (foot-.004, .0004), (foot-.001, .0010)]+[(lean(z), z) for z in zs]+[(rim-.0004, height-.0050),
           (rim, height-.0025), (rim-.0010, height-.0004), (rim-.0030, height)]
    inn = [(rim-.0048, height-.0008), (lean(height-.006)-wall, height-.0060)]+[(lean(z)-wall, z) for z in zs[:-1][::-1]]+[(foot-wall-.003, .0040), (0, .0040)]
    ob = K.revolve('bucket', out+inn, inside, 52)
    K.paint(ob, card, lambda c, n: (c.x*n.x+c.y*n.y > 0 or c.z > height-.002) and c.z > .002)
    uv = ob.data.uv_layers['UVMap'].data                 # one print round the outside, from the foot to the rim
    for f in ob.data.polygons:
        ang = [np.arctan2(ob.data.vertices[ob.data.loops[l].vertex_index].co.y,
                          ob.data.vertices[ob.data.loops[l].vertex_index].co.x)/(2*pi) % 1 for l in f.loop_indices]
        far = max(ang)-min(ang) > .5
        for l, t in zip(f.loop_indices, ang):
            uv[l].uv = t+1 if far and t < .5 else t, ob.data.vertices[ob.data.loops[l].vertex_index].co.z/height
    return [ob]


@K.model
def hand_block(size=(.0355, .0355, .0350), rgb=(.40, .72, .10), name='green', step=.005):
    """Painted building block standing at z = 0, edges broken by 1 mm, points every 5 mm on its sides."""
    x, y, z = size[0]/2, size[1]/2, size[2]
    ob = K.box('block', (-x, -y, 0), (x, y, z), K.material(f'hand_fan_table_block_{name}', rgb, .5), .0010, 1)
    K.bisect(ob, (-x, -y, 0), (x, y, z), step)
    return [ob]


@K.model
def hand_fan(r=.0237, head=.0370, high=.0585, reach=.112):
    """White hand fan lying on its back at z = 0: a round handle along -y, its middle 23.7 mm high, with a round end at y = -reach, and at the origin a bowl-shaped head whose grille of 18 blades looks up.
    A ring of points every 5 mm along the handle."""
    white, dark = K.material('hand_fan_table_fan_white', (.86, .85, .80), .38), K.material('hand_fan_table_fan_dark', (.30, .30, .29), .6)
    end = [(r*sin(q), reach-r*.55+r*.55*cos(q)) for q in np.linspace(pi/2, 0, 7)]
    line = [(0, .010), (r, .010)]+[(r, z) for z in np.arange(.015, reach-r*.55-.002, .005)]+end[:-1]+[(0, reach)]
    fan = K.move(K.revolve('fan', line, white, 40), (0, 0, r), (90, 0, 0))
    m = high-.0045
    bowl = [(0, 0), (.020, 0), (.0245, .0015), (.0310, .0095), (.0352, .0200), (head-.0004, .0320), (head, .0420),
            (head-.0006, .0505), (head-.0040, .0565), (head-.0058, high)]
    top = K.revolve('head', bowl+[(head-.0075, high-.0006), (head-.0078, m), (0, m)], white, 64)
    K.paint(top, dark, lambda c, n: n.z > .95 and abs(c.z-m) < 1e-4)
    K.join(fan, top)
    K.join(fan, K.revolve('hub', [(0, m-.001), (.0080, m-.001), (.0080, high-.0012), (.0065, high-.0004), (0, high-.0004)], white, 28))
    for k in range(18):
        blade = K.box(f'blade_{k}', (.0070, -.0011, m-.001), (head-.0070, .0011, high-.0010), white)
        K.join(fan, K.move(blade, (0, 0, 0), (0, 0, 20*k)))
    return [fan]


@K.model
def ash_table(size=(.645, .645), r=.050, t=.026):
    """Small square table of pale ash with round corners on a dark column foot; origin its middle, on top."""
    from models.furniture import _ash
    a, b = size[0]/2, size[1]/2
    wood, dark = K.material('ash', rough=.42, image=_ash(K.TEX/'ash.jpg')), K.material('frame_dark', (.07, .075, .08), .45, .3)
    top = K.box_uv(K.extrude('top', K.rounded_rect((-a, -b), (a, b), r, 10), -t, 0, wood, .003, 2), .8)
    return [top, K.box('column', (-.035, -.035, GROUND+.0141), (.035, .035, -t-.0001), dark, .004, 2),
            K.box('foot', (-.20, -.20, GROUND+.0002), (.20, .20, GROUND+.014), dark, .004, 2)]


@K.model
def green_frosted_cup(r=.0385, foot=.0300, height=.112, wall=.0024):
    """Frosted green plastic cup, wider at the top, open."""
    m = K.material('hand_fan_table_frosted', (.60, .72, .64), .5)
    lean = lambda z: foot+(r-foot)*z/height
    out = [(0, .0008), (foot-.003, .0008), (foot-.0015, 0),
           (foot, .0015)]+[(lean(z), z) for z in (.02, .04, .06, .08, .10)]+[(r, height-.0008), (r-wall/2, height)]
    return [K.revolve('cup',
                      out+[(r-wall, height-.0008)]+[(lean(z)-wall, z) for z in (.10, .08, .06, .04, .02)]+[(foot-wall-.001, .0040), (0, .0040)],
                      m, 48)]


@K.model
def box_file(L=.309, W=.240, H=.040, C=.236, bite=(-.125, .125), opens=114.):
    """Pale yellow cardboard box file, 309 x 240 x 40 mm, open: a tray with a grey-white paper bag in it, spine with a steel-rimmed finger hole at -x, and a cover hinged on the spine's upper edge (part 'cover': 0 shut),
    which has a small dark steel tab at the middle of its free edge. Origin under the tray's middle. bite: where along y the cover has points every 5 mm."""
    card, lining = K.material('hand_fan_table_card', (.80, .74, .47), .68), K.material('hand_fan_table_card_in', (.84, .79, .56), .75)
    steel, dark = K.material('hand_fan_table_ring', (.70, .71, .72), .3, .85), K.material('hand_fan_table_tab', (.10, .10, .11), .4, .3)
    paper = K.material('hand_fan_table_bag', (.80, .80, .81), .7)
    x, y, t = W/2, L/2, .0024
    tray = K.box('tray', (-x, -y, .0002), (x, y, H-.0004), card, .0008, 1)
    K.cut(tray, K.box('room', (-x+t, -y+t, t), (x-t, y-t, H+.01), lining))
    K.cut(tray, K.move(K.revolve('hole', [(0, -.006), (.0105, -.006), (.0105, .006), (0, .006)], lining, 32), (-x, -y+.095, H/2), (0, -90, 0)))
    ring = K.move(K.revolve('ring', [(.0092, -.0027), (.0125, -.0002), (.0125, .0010), (.0105, .0014), (.0092, .0008)], steel, 32),
                  (-x, -y+.095, H/2), (0, -90, 0))
    g = np.random.default_rng(5)
    n, m = 14, 18
    us, vs = np.linspace(-x+.016, x-.020, n), np.linspace(-y+.018, y-.014, m)
    bump = lambda i, j: .0125+.0045*sin(1.1*i+.5*j)+.0025*sin(1.7*j-.4*i)+.0012*g.normal()
    loops = [[(u, v, bump(i, j) if 0 < i < n-1 and 0 < j < m-1 else .0050) for i, u in enumerate(us)]+[(u, v,
               t+.0003) for u in us[::-1]] for j, v in enumerate(vs)]
    bag = K.loft('bag', loops, paper)
    ys = [-y, *np.arange(bite[0], bite[1]+.001, .005), y]
    ring_ = [(0, v) for v in ys[::-1]]+[(u, -y) for u in np.arange(.02, C-.005, .02)]+[(C, v) for v in ys]+[(u, y) for u in np.arange(.02, C-.005, .02)[::-1]]
    cover = K.extrude('cover', ring_, 0, .0022, card)
    K.paint(cover, lining, lambda c, n: n.z < -.7)
    tab = K.box('tab', (C-.016, -.014, .0021), (C-.004, .014, .0030), dark, .0003, 1)
    K.join(cover, tab)
    q = np.radians(opens)
    return [tray, ring, bag, cover], {'cover': K.hinged(cover, (-x+.0004, 0, H), (0, float(q)), float(q-np.radians(.5)), (0., -1., 0.))}


@K.model
def bowed_desk(length=1.38, depth=.45, bow=.035, r=.07):
    """White desk whose near side (-y) is softly bowed, on a pale steel frame; origin its middle, on top."""
    white, steel = K.material('hand_fan_table_desk_white', (.88, .89, .90), .35), K.material('desk_steel', (.86, .87, .87), .4)
    a, b = length/2, depth/2
    ring = [(x, y-(bow*(1-(x/a)**2) if y < 0 else 0)) for x, y in K.subdivide(K.rounded_rect((-a, -b), (a, b), r, 8), .03)]
    top = K.extrude('top', ring, -.025, 0, white, .003, 2)
    parts = [top]
    for i, x in enumerate((-a+.16, a-.16)):
        parts += [K.box(f'column_{i}', (x-.03, -.03, GROUND+.0252), (x+.03, .03, -.0252), steel, .004, 2),
                  K.box(f'foot_{i}', (x-.035, -b+.03, GROUND+.0002), (x+.035, b-.03, GROUND+.025), steel, .006, 2)]
    return parts


@K.model
def brown_pen_box(size=(.064, .112, .085), wall=.006):
    """Open box of brown wood for pens, with three pens in it; origin under its middle."""
    wood, x, y, z = K.material('hand_fan_table_brown', (.33, .20, .12), .55), size[0]/2, size[1]/2, size[2]
    ob = K.box('box', (-x, -y, 0), (x, y, z), wood, .0015, 2)
    K.cut(ob, K.box('room', (-x+wall, -y+wall, wall), (x-wall, y-wall, z+.02), wood))
    for i, (u, v, lean, rgb) in enumerate(((-.012, -.030, 7, (.08, .10, .30)), (.010, .004, -9, (.55, .06, .08)), (-.008, .032, 6, (.10, .10, .11)))):
        K.join(ob, K.move(K.revolve(f'pen_{i}', [(0, 0), (.0040, 0), (.0040, .125), (.0028, .133), (0, .133)],
                                    K.material(f'hand_fan_table_pen_{i}', rgb, .4), 16), (u, v, wall+.0008), (0, lean, 0)))
    return [ob]
