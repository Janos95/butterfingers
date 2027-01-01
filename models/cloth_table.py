"""Glove recordings of the dining table, writing desk and fire extinguisher box."""
from math import pi, sin
from pathlib import Path

import numpy as np

from models import kit as K, textures as T

TEX = Path(__file__).parent/'tex'
model = K.model


def _grain(path, rgb, spread, cells=(4, 60), seed=3):
    """Straight wood grain along x."""
    if path.exists():
        return path
    n = 1024
    g = np.random.default_rng(seed)
    f, fine = T._noise(n, n, (cells[1], cells[0]), 5)-.5, g.normal(0, 1, (n, 1))
    fine = np.convolve(fine[:, 0], np.ones(3)/3, 'same')[:, None]
    return T._save(path, np.clip(np.asarray(rgb)*(1+spread*(1.6*f+.12*fine))[..., None], 0, 1))


@model
def draped_table(size=(.82, .64), drop=.17, height=.74, rgb=(.30, .405, .62), power=9.):
    """Table under a plain blue cloth that hangs down on all sides. The origin is in the middle of the top."""
    n = 512
    path = TEX/('cloth_table_cloth_%02x%02x%02x.jpg' % tuple(int(255*c) for c in rgb))
    if not path.exists():
        g = np.random.default_rng(1)
        weave = .5*g.normal(0, 1, (n, 1))+.5*g.normal(0, 1, (1, n))+.5*g.normal(0, 1, (n, n))
        T._save(path, np.clip(np.asarray(rgb)*(.94+.12*T._noise(n, n, (5, 5), 5)+.022*weave)[..., None], 0, 1))
    cloth = K.material('cloth_table_cloth_%d' % int(1e4*rgb[0]+1e2*rgb[1]+rgb[2]), rough=.92, image=path)
    wood = K.material('cloth_table_dark_legs', (.20, .17, .15), .5)
    a, b = size[0]/2, size[1]/2
    parts = [K.box_uv(K.extrude('cloth_table_cloth', K.oval(0, 0, a, b, b, power, 96), -drop, 0, cloth, .006, 3), .5)]
    for i, (x, y) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        parts.append(K.box(f'cloth_table_cloth_leg_{i}', (x*(a-.08)-.02, y*(b-.08)-.02, -height), (x*(a-.08)+.02, y*(b-.08)+.02, -drop-.0002), wood, .003, 2))
    return parts


def _shell(name, outer, wall, floor, outside, inside=None, n=48):
    """A turned open vessel; `outer` (r, z) from the foot up, with a point about every 5 mm where jaws may hold its wall."""
    top, r1 = outer[-1][1], outer[-1][0]
    inn = [(r-wall, z) for r, z in outer if z > floor+.006]
    p = [(0, .0012), (outer[0][0]-.006, .0012), (outer[0][0]-.004, 0), *outer[:-1], (r1, top-.0010), (r1-.0010, top),
         (r1-wall+.0010, top), (r1-wall, top-.0010)]
    p += [(r, z) for r, z in reversed(inn[:-1])]+[(inn[0][0]-.003, floor+.0015), (inn[0][0]-.009, floor), (0, floor)]
    ob = K.revolve(name, p, outside, n)
    if inside is not None:
        r_at = lambda z: float(np.interp(z, [q[1] for q in outer], [q[0] for q in outer]))
        K.paint(ob, inside, lambda c, m: c.z > floor-.0005 and (c.x*c.x+c.y*c.y)**.5 < r_at(c.z)-wall*.55)
    return ob


@model
def cloth_yellow_cup(r=.0355, foot=.0245, height=.089, wall=.0036):
    """Yellow plastic cup, wider at its rim, pale inside."""
    yellow, pale = K.material('cloth_table_cup_yellow', (.93, .86, .16), .4), K.material('cloth_table_cup_pale', (.93, .94, .72), .5)
    outer = [(foot, .0006), (foot+.0008, .0030), *[(foot+.0008+(r-.0004-foot-.0008)*k/11, .0030+(height-.0062)*k/11) for k in range(1, 12)], (r, height)]
    return [_shell('cloth_yellow_cup', outer, wall, .0050, yellow, pale)]


@model
def tan_bowl(r=.0575, foot=.0300, height=.055, wall=.0036):
    """Light brown bowl with a round side."""
    tan = K.material('cloth_table_bowl_tan', (.70, .565, .385), .35)
    side = K.smooth([(foot, .0006), (foot+.007, .0050), (r*.865, .020), (r*.965, .037), (r, height)], 5)
    return [_shell('tan_bowl', [(p[0], p[1]) for p in side], wall, .0055, tan)]


@model
def small_white_plate(r=.0705, height=.012):
    """Small flat white plate with a slightly raised rim."""
    white = K.material('cloth_table_plate_white', (.90, .915, .91), .2)
    return [K.revolve('small_white_plate', [(0, .0015), (.042, .0015), (.044, 0), (.047, 0), (.050, .0025),
            (r-.003, height-.0025), (r, height-.0010), (r-.0010, height), (r-.0035, height-.0003), (.052, .0064),
            (.046, .0055), (0, .0055)], white, 56)]


# --- writing desk (N1) ----------------------------------------------------------------------------------------------------------------------------------------

@model
def wave_desk(w=1.36, d=.80, dent=.060, bulge=.050, height=.74):
    """Pale rubberwood desk whose front (-y) curves inward to its sitter and whose back bows outward, on black steel legs. Origin in the middle of the top."""
    wood = K.material('cloth_table_rubberwood', rough=.40, image=_grain(TEX/'cloth_table_rubberwood.jpg', (.80, .69, .53), .20, (3, 34), 9))
    black, slot = K.material('cloth_table_black_steel', (.045, .047, .05), .4), K.material('cloth_table_cable_slot', (.42, .40, .36), .5)
    a, b, n, r = w/2, d/2, 28, .035
    front = [(-a+r+(w-2*r)*k/n, -b+dent*sin(pi*k/n)) for k in range(n+1)]
    back = [(a-r-(w-2*r)*k/n, b+bulge*sin(pi*k/n)) for k in range(n+1)]
    ring = front+[(a-r*.3, -b+r*.3), (a, -b+r)]+[(a, b-r), (a-r*.3, b-r*.3)]+back+[(-a+r*.3, b-r*.3), (-a, b-r)]+[(-a, -b+r), (-a+r*.3, -b+r*.3)]
    parts = [K.box_uv(K.extrude('cloth_table_top', ring, -.025, 0, wood, .004, 2), .8)]
    parts.append(K.extrude('cloth_table_slot', K.rounded_rect((-.045, -b+dent+.035), (.045, -b+dent+.063), .013, 6), .0001, .0016, slot, .0004, 1))
    for i, (x, y) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        parts.append(K.box(f'cloth_table_leg_{i}', (x*(a-.09)-.025, y*(b-.09)-.025, -height), (x*(a-.09)+.025, y*(b-.09)+.025, -.0252), black, .003, 2))
    return parts


@model
def small_cutter(length=.117, width=.0133, thick=.0105):
    """Small yellow snap-off cutter lying flat along x, its black slider and cap at +x, a slanted nose at -x. Origin under its middle, on the table."""
    shell = K.material('cloth_table_cutter_yellow', (.90, .72, .035), .36)
    black = K.material('cloth_table_cutter_black', (.030, .032, .034), .42)
    steel = K.material('cloth_table_cutter_steel', (.55, .56, .57), .35, .7)
    a, w = length/2, width/2
    body = K.extrude('small_cutter', [(-a, -w), (a-.012, -w), (a-.012, w), (-a+.006, w)], 0, thick, shell, .0014, 3)
    cap = K.extrude('cloth_table_cutter_cap', [(a-.0125, -w), (a-.004, -w), (a, -w*.45), (a, w*.45), (a-.004, w), (a-.0125, w)], 0, thick, black, .0012, 2)
    K.join(body, cap)
    K.join(body, K.extrude('cloth_table_cutter_slot', K.rounded_rect((a-.050, -.0030), (a-.010, .0030), .0016, 4), thick-.002, thick+.0008, black, .0004, 1))
    return [K.join(body, K.box('cloth_table_cutter_blade', (-a-.0002, -.0036, thick*.42), (-a+.012, .0040, thick*.42+.0008), steel))]


@model
def cloth_pen(r=.0044, length=.150, rgb=(.70, .72, .745), spots=False, dark=True):
    """Ballpoint pen along x: metal tip and cone at +x, a push button and a clip at -x, the clip up. Origin in the middle of its axis."""
    skin, steel = K.material(f'cloth_table_pen_{rgb}', rgb, .3), K.material('cloth_table_pen_steel', (.62, .60, .56), .3, .8)
    black = K.material('cloth_table_pen_black', (.04, .045, .06), .35)
    a = length/2
    line = [(0, -a), (.0017, -a), (.0019, -a+.007), (r-.0006, -a+.0075),
            (r, -a+.010)]+[(r, z) for z in np.linspace(-a+.016, a-.022, 16)]+[(r*.80, a-.012), (.0017, a-.0045),
            (.0011, a-.0008), (0, a)]
    pen = K.revolve('cloth_pen', line, skin, 28)
    K.paint(pen, steel, lambda c, n: c.z > a-.0046)
    if dark:
        K.paint(pen, black, lambda c, n: -a+.012 < c.z < -a+.042)
    if spots:
        K.paint(pen, black, lambda c, n: c.z < a-.03 and sin(c.z*700+2*c.x/r)*sin(c.z*263+3*c.y/r) > .72)
    pen = K.join(pen, K.box('cloth_table_pen_clip', (-r-.0016, -.0016, -a+.010), (-r+.0006, .0016, -a+.044), skin, .0005, 1))
    pen.name = 'cloth_pen'
    return [K.move(pen, rot=(0, 90, 0))]


def _cover(path):
    if path.exists():
        return path
    from PIL import Image, ImageDraw
    m = Image.new('RGB', (820, 1024), (226, 228, 238))
    d = ImageDraw.Draw(m)
    d.rectangle((0, 0, 820, 90), fill=(236, 226, 74))
    d.rectangle((0, 990, 820, 1024), fill=(236, 226, 74))
    for x, y, u, v, c in ((120, 380, 420, 700, (120, 124, 160)), (430, 300, 640, 520, (52, 54, 70)),
                          (560, 560, 740, 840, (150, 154, 190)), (200, 700, 360, 880, (60, 62, 80))):
        d.ellipse((x, y, u, v), fill=c)
    for k in range(9):
        d.rectangle((60, 130+18*k, 60+(620, 420, 660, 300, 520, 610, 260, 480, 350)[k], 138+18*k), fill=(70, 72, 90))
    m.save(path, quality=90)
    return path


@model
def magazine(size=(.265, .232, .007)):
    """Magazine lying flat, its yellow back at -x."""
    w, d, h = size
    ob = K.box('magazine', (-w/2, -d/2, 0), (w/2, d/2, h), K.material('cloth_table_mag_pages', (.88, .88, .87), .5), .0008, 1)
    top = K.box('cloth_table_magazine_cover', (-w/2+.0004, -d/2+.0004, h+.0001), (w/2-.0004, d/2-.0004, h+.0006),
                K.material('cloth_table_mag_cover', rough=.35, image=_cover(TEX/'magazine.jpg')))
    uv = (top.data.uv_layers.get('UVMap') or top.data.uv_layers.new(name='UVMap')).data
    for p in top.data.polygons:
        for i in p.loop_indices:
            c = top.data.vertices[top.data.loops[i].vertex_index].co
            uv[i].uv = (.5-c.y/d, 1-(c.x/w+.5))
    return [ob, top]


# --- toy desk (N4) --------------------------------------------------------------------------------------------------------------------------------------------

def _how_to(path):
    """White lines on red: a frame, three small pictures, a heading and small print."""
    if path.exists():
        return path
    from PIL import Image, ImageDraw
    m = Image.new('RGB', (1024, 560), (186, 26, 14))
    d, w = ImageDraw.Draw(m), (238, 232, 226)
    d.rounded_rectangle((110, 90, 914, 470), 26, outline=w, width=5)
    for k in range(7):                                    # a heading of seven signs that say nothing
        x = 170+k*102
        for a, b in (((0, 8), (52, 8)), ((26, 0), (26, 56)), ((4, 30), (48, 30)), ((6, 56), (26+4*(k % 3), 34)), ((46, 56), (28, 34))):
            d.line((x+a[0], 112+a[1], x+b[0], 112+b[1]), fill=w, width=7)
    for k in range(3):
        x = 160+k*245
        d.rectangle((x, 190, x+215, 330), outline=w, width=4)
        d.rounded_rectangle((x+70, 240, x+120, 322), 12, outline=w, width=4)
        d.line((x+95, 240, x+110, 214, x+160, 226), fill=w, width=5)
    for k in range(5):
        d.line((250, 356+20*k, 250+(560, 520, 580, 430, 300)[k], 356+20*k), fill=w, width=5)
    d.polygon([(180, 420), (214, 420), (197, 388)], outline=w, width=4)
    m.save(path, quality=92)
    return path


@model
def red_extinguisher_box(w=.315, d=.165, h=.168, skirt=.030, low=.078, q0=0., stop=165.):
    """Red sheet steel box for two fire extinguishers, on the floor: pale inside, the flap of its front hanging down, a lid with a turned-down rim, hinged along its back. Origin on the floor under the middle of its front (-y)."""
    red, pale = K.material('cloth_table_box_red', (.62, .030, .012), .30), K.material('cloth_table_box_pale', (.62, .68, .66), .45)
    clasp = K.material('cloth_table_clasp', (.62, .62, .60), .3, .8)
    t, a, e = .003, w/2, .0002
    box = lambda n, lo, hi, m, r=.0006: K.box(f'cloth_table_box_{n}', lo, hi, m, r, 1)
    parts = [box('floor', (-a, 0, 0), (a, d, t), red), box('left', (-a, 0, t+e), (-a+t, d, h), red),
             box('right', (a-t, 0, t+e), (a, d, h), red), box('rear', (-a+t+e, d-t, t+e), (a-t-e, d, h), red),
             box('front', (-a+t+e, 0, t+e), (a-t-e, t, low), red), box('rail', (-a+t+e, t+e, low-.018), (a-t-e, .020, low-.015), red),
             box('lining', (-a+t+2*e, t+e, t+e), (a-t-2*e, d-t-e, t+.001), pale, 0),
             box('lining_rear', (-a+t+2*e, d-t-.0012, t+.0014), (a-t-2*e, d-t-e, h-.006), pale, 0),
             box('lining_left', (-a+t+e, t+e, t+.0014), (-a+t+.0012, d-t-.0016, h-.006), pale, 0),
             box('lining_right', (a-t-.0012, t+e, t+.0014), (a-t-e, d-t-.0016, h-.006), pale, 0)]
    flap = K.box('cloth_table_box_flap', (-a+.004, -.0015, -.066), (a-.004, .0015, 0), pale, .0006, 1)
    parts.append(K.move(flap, (0, -.0045, low-.002), (-28, 0, 0)))
    for i, x in enumerate((-.08, .08)):
        parts.append(box(f'clasp_{i}', (x-.016, -.0030, low-.024), (x+.016, -e, low-.004), clasp))
    # the lid, around its hinge
    k, y0 = a+.0045, -d-.0050
    lid, n = K.box('cloth_table_box_lid', (-k, y0, 0), (k, .001, t), red, .0010, 1), 40
    rim = [(-k+2*k*i/n, -skirt) for i in range(n+1)]+[(k-2*k*i/n, .001) for i in range(n+1)]      # points every 8 mm, where the fingers push
    lid = K.join(lid, K.extrude('cloth_table_lid_front', rim, y0, y0+t, red, axes='xzy'))
    for n, lo, hi in (('left', (-k, y0, -skirt), (-k+t, -.006, .001)), ('right', (k-t, y0, -skirt), (k, -.006, .001))):
        lid = K.join(lid, K.box(f'cloth_table_lid_{n}', lo, hi, red))
    K.paint(lid, pale, lambda c, n: (n.z < -.5 and c.z > -.002) or (abs(c.x) < k-t+.0005 and c.y > y0+t-.0005 and c.z < -.0005 and abs(n.z) < .5))
    plate = K.box('cloth_table_box_print', (-k+.012, y0+.012, t-.0004), (k-.012, -.012, t+.0002),
                  K.material('cloth_table_box_print', rough=.32, image=_how_to(TEX/'cloth_table_how_to.jpg')))
    K.fit_uv(plate, (-k+.012, y0+.012), (k-.012, -.012), (0, 1))
    lid = K.join(lid, plate)
    lid.name = 'lid'
    return parts+[lid], {'lid': K.hinged(lid, (0, d-.001, h+.0012), (0, np.radians(stop)), np.radians(q0), (-1., 0., 0.))}
