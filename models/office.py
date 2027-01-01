"""Desk things, and the brick-walled office corner they were recorded in. Tabletops are at z = 0, the floor at GROUND."""
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K, textures as T
from models.room import GROUND, ceiling, lamps
from models.tableware import _oak


def _leather(path):
    """Fine black grain."""
    n = 1024
    g = T._noise(n, n, (90, 90), 3)
    return T._save(path, T._mix([.020, .024, .026], [.045, .052, .055], np.clip((g-.3)*2.2, 0, 1)))


def _marker(path, name='MARKER'):
    """Print on a pen's barrel: u around, v from the cap to the tail. Black with white type, then a pale label."""
    w, h = 384, 1024
    im = Image.new('RGB', (h, w), (20, 21, 24))
    d = ImageDraw.Draw(im)
    pale, ink = (206, 212, 212), (28, 29, 33)
    d.rectangle([0, 0, 16, w], fill=pale)                # ring at the cap
    split, end = int(.40*h), int(.965*h)
    d.rectangle([split, 0, end, w], fill=pale)
    for k in range(2):                                   # the print runs along the pen, on two sides
        y = w*(.25+.5*k)
        d.text((split*.55, y), 'fine 0.5', fill=pale, font=ImageFont.load_default(74), anchor='mm')
        d.text(((split+end)/2-60, y), name, fill=ink, font=ImageFont.load_default(96), anchor='mm')
        for i in range(12):
            d.rectangle([end-110+i*8, y-40, end-107+i*8+(i % 3), y+40], fill=ink)
    im.transpose(Image.ROTATE_90).save(path)
    return path


def _old_brick(path):
    """Reclaimed bricks, 18 courses of 58 mm by 1.04 m: long pink faces between short ones with a dark burnt square."""
    n, rows = 2048, 18
    r = np.random.default_rng(21)
    im, h = Image.new('RGB', (n, n), (142, 128, 117)), n//rows
    d, px = ImageDraw.Draw(im), n/1.04
    for j in range(rows):
        x = -r.random()*.2
        while x < 1.04:                                  # the last brick runs over the edge and is drawn again at the start
            burnt = r.random() < .52
            w = .058 if burnt else r.choice([.105, .215, .215])
            if x+w > 1.04 and x > .9:
                w = max(.04, 1.04-x)
            tone = np.array([(160, 112, 96), (148, 99, 83), (164, 124, 107), (150, 122, 108), (170, 142, 126)][r.integers(5)])
            box = [x*px+4, j*h+5, (x+w)*px-4, (j+1)*h-5]
            d.rounded_rectangle(box, 7, fill=tuple(int(v) for v in tone))
            if burnt:
                s, k = .22*h+r.random()*.1*h, .25+.4*r.random()
                c = tuple(int(v*k) for v in (140, 122, 110))
                cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
                d.rounded_rectangle([cx-.8*h/2, cy-.72*h/2, cx+.8*h/2, cy+.72*h/2], 10, fill=c)
                d.ellipse([cx-s/2, cy-s/2, cx+s/2, cy+s/2], outline=tuple(min(255, v+26) for v in c), width=5)
            x += w
    a = np.asarray(im, float)/255
    a *= (.80+.26*T._noise(n, n, (12, 12), 6)+.16*(T._noise(n, n, (160, 160), 3)-.5))[..., None]
    return T._save(path, a)


def _floorboards(path, rows=9):
    """Dark red-brown varnished boards along u."""
    n = 2048
    r = np.random.default_rng(8)
    y, x = np.mgrid[0:n, 0:n]
    row = y*rows//n
    u = (x/n+r.random(rows)[row]) % 1
    tone = r.random(rows*2)[row*2+(u*2).astype(int)]
    grain = T._noise(n, n, (220, 5), 4)
    rgb = T._mix([.175, .075, .045], [.36, .19, .115], np.clip(.55*tone+.7*(grain-.25), 0, 1))
    h = n/rows
    edge = np.minimum(np.minimum(y % h, h-1-y % h), np.minimum(u % .5, .5-u % .5)*n)
    return T._save(path, rgb*(.45+.55*np.clip(edge/3, 0, 1))[..., None])


@K.model
def marker_pen(cap=.0102, barrel=.0095, length=.085, tail=.0045):
    """Capped marker along z: the cap's lip is at z = 0, the cap below it, the barrel above. The clip points to +x."""
    black, print_ = K.material('pen_black', (.055, .058, .065), .30), K.material('pen_print', rough=.35, image=_marker(K.TEX/'marker.png'))
    R, r = cap/2, barrel/2
    z1 = length-.020                                     # end of the printed part
    capside = [(0, -.0455), (R*.62, -.0455), (R*.80, -.0450), (R*.90, -.0435), (R*.95, -.0400), (R, -.0300), (R, -.0150),
               (R, -.0060), (R, -.0006), (R-.0003, 0)]
    rod = [(r, .0001), (r, .010), (r, .022), (r, .034), (r, .046), (r, .056), (r, z1), (r-.0002, z1+.0006), (r-.0002, z1+.0014), (r, z1+.0020),
           (r*.97, z1+.006), (r*.88, z1+.013), (r*.76, length-.0012), (r*.68, length-.0003), (r*.55, length), (0, length)]
    pen = K.revolve('pen', capside+rod, black, 48)
    K.paint(pen, print_, lambda c, n: .0002 < c.z < z1 and n.z**2 < .2)
    uv = pen.data.uv_layers['UVMap'].data
    for f in pen.data.polygons:
        if f.material_index == 1:
            for li in f.loop_indices:
                uv[li].uv = uv[li].uv[0], pen.data.vertices[pen.data.loops[li].vertex_index].co.z/z1
    # Clip: springs from the end of the cap, runs along it and touches down near its free end.
    line = [(R-.0030, -.0462), (R+.0008, -.0470), (R+.0019, -.0448), (R+.0021, -.0380), (R+.0018, -.0260), (R+.0014, -.0175), (R+.0013, -.0140)]
    clip = K.sweep('clip', [(x, 0, z) for x, z in K.smooth(line, 3)], K.rounded_rect((-.0017, -.0006), (.0017, .0006), .0004, 2), black, (0, 1, 0))
    pen = K.join(pen, clip)
    return [K.join(pen, K.box('clip_foot', (R-.0012, -.0011, -.0168), (R+.0016, .0011, -.0145), black, .0003, 1))]


@K.model
def pen_holder(half=.041, height=.110, wall=.0055, pitch=.0050):
    """Square leather box, open at the top, with a white seam around each side."""
    hide = K.material('leather', rough=.52, image=_leather(K.TEX/'leather.jpg'))
    felt, thread = K.material('holder_lining', (.030, .032, .034), .95), K.material('thread', (.86, .86, .82), .8)
    box = K.extrude('holder', K.rounded_rect((-half, -half), (half, half), .0030, 4), 0, height, hide, .0016, 3)
    i = half-wall
    K.cut(box, K.extrude('cavity', K.rounded_rect((-i, -i), (i, i), .0020, 3), .0050, height+.01, felt))
    K.bevel(box, .0010, 2, 60)
    K.box_uv(box, .12)
    # One closed bead of thread per stitch, sunk half way into the hide.
    a, lo, hi = half-.0050, .0050, height-.0050
    runs = [((-a, lo), (a, lo)), ((a, lo), (a, hi)), ((a, hi), (-a, hi)), ((-a, hi), (-a, lo))]
    import bmesh
    bm = bmesh.new()
    for side in range(4):
        c, s = round(cos(side*pi/2)), round(sin(side*pi/2))
        for (x0, z0), (x1, z1) in runs:
            L = abs(x1-x0)+abs(z1-z0)
            n = round(L/pitch)
            tx, tz = (x1-x0)/L, (z1-z0)/L
            for k in range(n):
                m = (k+.5)*L/n
                x, z = x0+tx*m, z0+tz*m
                loops = []
                for t, w in ((-.0017, .55), (-.0010, 1.), (.0010, 1.), (.0017, .55)):
                    ring = []
                    for p, q in ((-.00040, -.0004), (.00040, -.0004), (.00030, .00035), (-.00030, .00035)):   # across, outward
                        u, v, o = x+tx*t-tz*p*w, z+tz*t+tx*p*w, half+(q*w if q > 0 else q)
                        ring.append(bm.verts.new((c*o-s*u, s*o+c*u, v)))
                    loops.append(ring)
                for A, B in zip(loops, loops[1:]):
                    for j in range(4):
                        bm.faces.new((A[j], A[(j+1) % 4], B[(j+1) % 4], B[j]))
                bm.faces.new(loops[0])
                bm.faces.new(loops[-1])
    return [box, K._object('stitches', bm, thread)]


@K.model
def cable_grommet(r=.0285):
    """Metal cable outlet set in a desk: a flange and a lid with an open notch for the cables."""
    steel, dark = K.material('grommet', (.60, .62, .62), .38, .75), K.material('grommet_hole', (.02, .02, .022), .9)
    ring = K.revolve('flange', [(r-.004, 0), (r-.0004, 0), (r, .0006), (r-.0002, .0018), (r-.0014, .0026), (r-.0034, .0028), (r-.004, .0022)], steel, 72)
    lid = K.extrude('lid', K.circle(r-.0044, 72), 0, .0021, steel, .0004, 2)
    K.cut(lid, K.extrude('notch', [(x-.008, y-.013) for x, y in K.circle(.0085, 32)], .0005, .01, dark))
    return [ring, lid]


@K.model
def desk(x0=-.38, x1=.35, y0=.072, y1=.622, t=.025):
    """Plain white laminate desk with a pale wood edge and a white steel frame."""
    top, edge = K.material('desk_white', (.88, .91, .90), .42), K.material('desk_edge', (.86, .82, .70), .5)
    steel = K.material('desk_steel', (.86, .87, .87), .4)
    slab = K.box('desk_top', (x0, y0, -t), (x1, y1, 0), edge, .0012, 2)
    K.paint(slab, top, lambda c, n: abs(n.z) > .9)
    parts = [slab]
    for i, (x, y) in enumerate(((x0+.05, y0+.05), (x1-.05, y0+.05), (x0+.05, y1-.05), (x1-.05, y1-.05))):
        parts.append(K.box(f'leg_{i}', (x-.015, y-.015, GROUND), (x+.015, y+.015, -t-.0001), steel, .002, 2))
    for i, y in enumerate((y0+.05, y1-.05)):
        parts.append(K.box(f'rail_{i}', (x0+.066, y-.010, -t-.045), (x1-.066, y+.010, -t-.0001), steel, .002, 2))
    for i, x in enumerate((x0+.05, x1-.05)):
        parts.append(K.box(f'side_{i}', (x-.010, y0+.066, -t-.045), (x+.010, y1-.066, -t-.0001), steel, .002, 2))
    return parts


@K.model
def steel_rack(length=1.30, depth=.50, shelves=(-.66, -.03, .24, .92), top=1.50):
    """White slotted-steel shelving along x, its back at y = 0 and its left end at x = 0. Heights are above the tabletop."""
    white, grey = K.material('rack_steel', (.87, .88, .88), .38), K.material('rack_board', (.84, .87, .87), .45)
    parts = []
    for i, x in enumerate((0, length-.04)):
        for j, y in enumerate((-.04, -depth)):
            post = K.extrude(f'post_{i}{j}',
                             [(x, y), (x+.04, y), (x+.04, y+.04), (x+.034, y+.04), (x+.034, y+.006), (x+.006, y+.006), (x+.006, y+.04), (x, y+.04)],
                             GROUND, top, white)
            parts.append(K.bevel(post, .0008, 1))
        parts.append(K.sweep(f'brace_{i}', [(x+.02, -depth+.046, .30), (x+.02, -.046, .86)],
                             K.rounded_rect((-.003, -.014), (.003, .014), .001, 1), white, (1, 0, 0)))
    for k, z in enumerate(shelves):
        parts.append(K.box(f'board_{k}', (.0405, -depth+.0415, z-.018), (length-.0405, -.0415, z), grey, .002, 2))
        for j, y in enumerate((-.0410, -depth+.0010)):
            parts.append(K.box(f'beam_{k}{j}', (.0405, y, z-.050), (length-.0405, y+.040, z+.004), white, .003, 2))
    return parts


@K.model
def water_bottle(r=.031, height=.215, rgb=(.62, .74, .82), label=(.10, .16, .58)):
    """Clear drink bottle with a coloured sleeve and screw cap."""
    body, print_ = K.material('bottle_clear', rgb, .08), K.material('bottle_label', label, .35)
    prof = [(0, .003), (r*.6, .003), (r*.8, 0), (r*.95, .002), (r, .010), (r, .050), (r*.97, .054), (r, .058), (r, .120),
            (r*.97, .124), (r, .130), (r*.9, .150), (r*.55, .178), (r*.42, .186), (r*.42, .192), (0, .192)]
    b = K.revolve('water_bottle', prof, body, 48)
    K.paint(b, print_, lambda c, n: .058 < c.z < .120 and abs(n.z) < .1)
    return [K.join(b, K.revolve('cap', [(0, .190), (.0140, .190), (.0146, .1908), (.0146, height-.001), (.0136, height), (0, height)], print_, 48))]


@K.model
def hex_cup(r=.045, height=.085, wall=.003):
    """Six-sided black desk cup."""
    black = K.material('cup_black', (.035, .036, .04), .5)
    cup = K.extrude('hex_cup', K.circle(r, 6), 0, height, black, .0015, 2)
    return [K.cut(cup, K.extrude('inside', K.circle(r-wall, 6), .004, height+.01, black))]


@K.model
def brick_office(x0=-3.2, x1=2.2, y0=-3.0, y1=.645, pole=-1.52, beam=1.60, h=2.35):
    """Loft office. The wall at +y is old brick between a white pole and a steel beam, the floor dark boards."""
    wall, white = K.material('wall_paint', (.86, .865, .86), .85), K.material('steel_white', (.86, .875, .875), .45)
    old = K.material('old_brick', rough=.45, image=_old_brick(K.TEX/'old_brick.jpg'))
    ground = K.box_uv(K.box('floor', (x0-.2, y0-.2, GROUND-.1), (x1+.2, y1+.2, GROUND),
                            K.material('floorboards', rough=.28, image=_floorboards(K.TEX/'floorboards.jpg'))), 1.25)
    parts = [ground, K.box_uv(K.box('wall_brick', (x0, y1, GROUND), (x1, y1+.2, beam), old), 1.04), K.box('wall_above', (x0, y1, beam), (x1, y1+.2, h), wall),
             K.box_uv(K.box('wall_right', (x1, y0, GROUND), (x1+.2, y1+.2, h), old), 1.04), K.box('wall_left', (x0-.2, y0, GROUND), (x0, y1+.2, h), wall),
             K.box('wall_front', (x0, y0-.2, GROUND), (x1, y0, h), wall)]
    parts += [K.box('beam', (x0, y1-.10, beam-.02), (x1, y1-.0005, beam+.12), white, .004, 2),
              K.box('pole', (pole-.05, y1-.13, GROUND), (pole+.05, y1-.03, beam-.0205), white, .010, 3),
              K.box('skirting', (pole+.06, y1-.014, GROUND), (x1, y1-.0003, GROUND+.05), K.material('skirting', (.10, .05, .035), .5), .003, 2)]
    for i, x in enumerate((-1.9, -.7, .5, 1.7)):         # roof beams towards the viewer
        parts.append(K.box(f'joist_{i}', (x-.05, y0, h-.16), (x+.05, y1, h-.001), white, .004, 2))
    for i, (z, y, r) in enumerate(((1.92, .30, .022), (1.98, .18, .016))):
        parts.append(K.move(K.revolve(f'pipe_{i}', [(0, x0), (r, x0), (r, x1), (0, x1)], white, 20), (0, y, z), (0, 90, 0)))
    return parts+[ceiling(x0, x1, y0, y1, h)]+lamps(((-1.3, -.55), (-.1, -.75), (1.1, -.55), (-.7, -2.2), (.7, -2.2)), h-.06)


@K.model
def capped_pen(length=.137, cap=.0104, barrel=.0098, split=.074):
    """Capped marker along z, standing on its rounded foot at z = 0. The cap (smoky below, black above) starts at z = split; its clip points to +x."""
    black, smoke = K.material('pen_black', (.055, .058, .065), .30), K.material('pen_smoke', (.13, .115, .09), .16)
    print_, end = K.material('pen_print', rough=.35, image=_marker(K.TEX/'marker.png')), K.material('pen_end', (.35, .36, .37), .5)
    R, r = cap/2, barrel/2
    side = [(0, 0), (r*.45, .0002), (r*.72, .0016), (r*.88, .0050), (r*.96, .0100), (r, .0160)]
    side += [(r, z) for z in (.030, .045, .060, split-.0002)]+[(R-.0003, split), (R, split+.0004)]
    side += [(R, z) for z in (split+.012, split+.024, split+.034, split+.0345, length-.012)]+[(R*.98, length-.0012), (R*.90, length), (R*.62, length), (R*.58, length-.0006), (0, length-.0006)]
    pen = K.revolve('pen', side, black, 48)
    K.paint(pen, print_, lambda c, n: .012 < c.z < split-.0001)
    K.paint(pen, smoke, lambda c, n: split < c.z < split+.034)
    K.paint(pen, end, lambda c, n: c.z > length-.0009)
    uv = pen.data.uv_layers['UVMap'].data
    for f in pen.data.polygons:
        if f.material_index == 1:
            for li in f.loop_indices:
                uv[li].uv = uv[li].uv[0], 1-pen.data.vertices[pen.data.loops[li].vertex_index].co.z/split
    line = [(R-.0016, length+.0002), (R+.0008, length+.0007), (R+.0019, length-.0020), (R+.0020, length-.012), (R+.0016, length-.026), (R+.0013, length-.034), (R+.0013, length-.037)]
    clip = K.sweep('clip', [(x, 0, z) for x, z in K.smooth(line, 3)], K.rounded_rect((-.0016, -.0006), (.0016, .0006), .0004, 2), black, (0, 1, 0))
    pen = K.join(pen, clip)
    return [K.join(pen, K.box('clip_foot', (R-.0012, -.0011, length-.0364), (R+.0015, .0011, length-.0340), black, .0003, 1))]


@K.model
def letter_holder(width=.073, depth=.0745, rim=.0985, back=.155, wall=.0040):
    """Taupe leatherette pen box, open at the top, its back panel standing higher than the other sides."""
    hide, cut = K.material('taupe', (.285, .262, .235), .62), K.material('taupe_edge', (.47, .43, .385), .7)
    felt = K.material('holder_lining', (.030, .032, .034), .95)
    x, y = width/2, depth/2
    # Seen from the side the box is an L: low body, tall back.
    box = K.extrude('letter_holder', [(-y, 0), (y, 0), (y, back), (y-wall, back), (y-wall, rim), (-y, rim)], -x, x, hide)
    # The outline (y, z) was drawn in the plane and raised along z; turn it so that it is raised along x.
    from mathutils import Matrix
    box.data.transform(Matrix(((0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1))))
    K.cut(box, K.extrude('cavity', K.rounded_rect((-x+wall, -y+wall), (x-wall, y-wall-.0002), .0008, 2), .0040, rim+.05, felt))
    K.bevel(box, .0009, 2, 60)
    K.paint(box, cut, lambda c, n: n.z > .5 and c.z > rim-.002)
    return [box]


@K.model
def oak_desk(x0=-.19, x1=.755, y0=.090, y1=1.045, bow=(.017, .035), oak=True):
    """Brown wood table with softly bowed sides and grey steel legs."""
    top, edge = (K.material('oak', rough=.42, image=_oak(K.TEX/'oak.jpg')),
                 K.material('oak_edge', (.70, .50, .31), .5)) if oak else (K.material('table_white', (.90, .92, .92), .32),
                 )*2
    steel = K.material('leg_steel', (.33, .34, .35), .4, .6)
    cx, cy, hx, hy = (x0+x1)/2, (y0+y1)/2, (x1-x0)/2, (y1-y0)/2
    line = [(x+(x-cx)/hx*bow[0]*(1-((y-cy)/hy)**2),
             y+(y-cy)/hy*bow[1]*(1-((x-cx)/hx)**2)) for x, y in K.subdivide(K.rounded_rect((x0, y0), (x1, y1), .025, 6),
             .06)]
    slab = K.extrude('table_top', line, -.025, 0, edge, .0015, 2)
    K.paint(slab, top, lambda c, n: n.z > .9)
    parts = [K.box_uv(slab, .9)]
    for i, (x, y) in enumerate(((x0+.09, y0+.09), (x1-.09, y0+.09), (x0+.09, y1-.09), (x1-.09, y1-.09))):
        parts.append(K.box(f'leg_{i}', (x-.02, y-.02, GROUND), (x+.02, y+.02, -.0251), steel, .003, 2))
    for i, y in enumerate((y0+.09, y1-.09)):
        parts.append(K.box(f'rail_{i}', (x0+.112, y-.012, -.07), (x1-.112, y+.012, -.0251), steel, .002, 2))
    return parts


@K.model
def phone(size=(.0745, .1565, .0082)):
    """Phone lying on its back, dark screen up, long side along y."""
    w, l, t = size
    black, glass = K.material('phone_case', (.03, .032, .036), .4), K.material('phone_glass', (.012, .013, .016), .06)
    body = K.extrude('phone', K.rounded_rect((-w/2, -l/2), (w/2, l/2), .0095, 8), 0, t, black, .0014, 3)
    return [K.paint(body, glass, lambda c, n: n.z > .95)]


@K.model
def arm_lamp(rgb=(.80, .81, .82)):
    """Desk lamp: a heavy round foot, a leaning post and a bent arm with a small bell shade, pointing to -x."""
    steel, white, black = K.material('lamp_steel', rgb, .22, .85), K.material('lamp_bulb', (.95, .95, .92), .4), K.material('cord', (.03, .03, .032), .5)
    foot = K.revolve('foot', [(0, 0), (.068, 0), (.072, .002), (.072, .008), (.064, .014), (.022, .020), (.012, .030), (.012, .040), (0, .040)], steel, 64)
    post = K.sweep('post', [(0, 0, .032), (.02, .02, .19), (.045, .045, .34)], K.circle(.0095, 20), steel)
    arm = K.sweep('arm', [(.045, .045, .335), (-.02, .035, .395), (-.10, .02, .405), (-.165, .005, .37)], K.circle(.005, 14), steel)
    arm2 = K.sweep('arm_low', [(.040, .040, .305), (-.02, .035, .365), (-.10, .02, .375), (-.155, .005, .345)], K.circle(.004, 14), steel)
    shade = K.revolve('shade', [(0, .052), (.016, .050), (.020, .040), (.026, .024), (.040, 0), (.0385, 0), (.0245, .024), (.0185, .038), (.015, .046), (0, .047)], steel, 48)
    bulb = K.revolve('bulb', [(0, -.018), (.012, -.015), (.020, -.004), (.021, .004), (.016, .016), (.010, .026), (.010, .0478), (0, .0478)], white, 32)
    for ob in (shade, bulb):
        K.move(ob, (-.170, .004, .325), (0, 25, 0))
    return [foot, post, arm, arm2, shade, bulb]


@K.model
def ring_lamp():
    """Black clip-on lamp: a post on a small foot with a flat ring head."""
    black = K.material('lamp_black', (.035, .035, .04), .4)
    parts = [K.revolve('foot', [(0, 0), (.030, 0), (.032, .003), (.030, .010), (0, .012)], black, 40),
             K.sweep('post', [(0, 0, .008), (.004, .02, .16), (.03, .05, .34), (.05, .05, .40)], K.circle(.007, 16), black)]
    ring = K.revolve('ring', [(.042, 0), (.062, 0), (.064, .004), (.062, .010), (.042, .010), (.040, .004)], black, 64)
    return parts+[K.move(ring, (.02, -.075, .020), (12, 0, 0)),
                  K.sweep('hook', [(.0, .0, .06), (.005, -.012, .055), (.012, -.026, .030)], K.circle(.004, 12), black)]


@K.model
def pouch(size=(.135, .095, .018), rgb=(.03, .10, .62)):
    """Small zipped cloth case with a strap, padded."""
    from random import Random
    cloth = K.material('pouch', rgb, .85)
    w, l, t = size
    ob = K.extrude('pouch', K.subdivide(K.rounded_rect((-w/2, -l/2), (w/2, l/2), .010, 4), .012), 0, t, cloth, .006, 4)
    zip_ = K.box('zip', (-w/2+.012, -l/2-.0012, t*.42), (w/2-.012, -l/2+.004, t*.58), K.material('zip', (.02, .03, .12), .5), .0006, 1)
    strap = K.sweep('strap', [(w/2-.008, -l/2+.004, .006), (w/2+.012, -l/2-.018, .004), (w/2+.016, -l/2-.036, .0035)],
                    K.rounded_rect((-.004, -.0010), (.004, .0010), .0005, 2), cloth, (0, 0, 1))
    return [K.join(K.join(ob, zip_), strap)]


@K.model
def glasses_case(length=.165, r=.030):
    """Hard black case for glasses along x."""
    black = K.material('case_black', (.028, .029, .032), .42)
    prof = [(0, -length/2), (r*.55, -length/2+.003), (r*.86, -length/2+.018), (r, -length/2+.050), (r, length/2-.050),
            (r*.86, length/2-.018), (r*.55, length/2-.003), (0, length/2)]
    ob = K.revolve('glasses_case', K.smooth(prof, 4), black, 48)
    K.move(ob, rot=(0, 90, 0))
    for v in ob.data.vertices:
        v.co.z = max(v.co.z*.85+r*.72, 0)
    return [ob]


@K.model
def work_bench(w=.95, d=.55, h=.74):
    """Black laboratory bench with a few boxes on it, on z = 0."""
    black, grey = K.material('bench_black', (.045, .047, .055), .5), K.material('bench_grey', (.55, .56, .57), .5)
    parts = [K.box('bench_top', (-w/2, -d/2, h-.03), (w/2, d/2, h), black, .003, 2),
             K.box('bench_shelf', (-w/2+.03, -d/2+.03, .22), (w/2-.03, d/2-.03, .24), black, .003, 2)]
    for i, (x, y) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        parts.append(K.box(f'bench_leg_{i}', (x*(w/2-.02)-.02, y*(d/2-.02)-.02, 0), (x*(w/2-.02)+.02, y*(d/2-.02)+.02, h-.0301), black, .002, 1))
    for i, (x, y, a, b, c, m) in enumerate(((-.25, .02, .30, .22, .03, grey), (.12, .05, .16, .26, .10, black),
            (.32, -.05, .10, .10, .16, grey), (-.2, .0, .34, .26, .20, grey))):
        z = .24 if i == 3 else h
        parts.append(K.box(f'bench_box_{i}', (x-a/2, y-b/2, z+.0002), (x+a/2, y+b/2, z+c), m, .004, 2))
    return parts


@K.model
def bucket(r=.125, height=.30, rgb=(.05, .19, .26)):
    """Plastic waste bucket."""
    m = K.material('bucket', rgb, .5)
    return [K.revolve('bucket', [(0, 0), (r*.80, 0), (r*.82, .003), (r, height-.012), (r+.005, height-.010),
                                 (r+.005, height), (r-.002, height), (r*.80, .006), (0, .006)], m, 56)]


@K.model
def work_hall(x0=-2.6, x1=2.6, y0=-2.4, y1=2.6, h=2.35, floor='concrete', back='white', door=None):
    """Plain office hall. floor: concrete, dark_boards, planks or grey_planks; back wall: white, brick (old, pink and burnt) or red_brick; door = x of a glazed door in it."""
    from models.household import grey_planks
    paper = dict(concrete=(T.concrete, 2.4, .25), dark_boards=(_floorboards, 1.25, .28), planks=(T.planks, 1.45, .45),
                 grey_planks=(grey_planks, 1.45, .4))[floor]
    wall, dark = K.material('wall_paint', (.86, .865, .86), .85), K.material('window_frame', (.12, .14, .15), .35)
    ground = K.material(f'work_{floor}', rough=paper[2], image=paper[0](K.TEX/f'{floor}.jpg'))
    parts = [K.box_uv(K.box('floor', (x0-.2, y0-.2, GROUND-.1), (x1+.2, y1+.2, GROUND), ground), paper[1])]
    rear = K.box('wall_back', (x0, y1, GROUND), (x1, y1+.2, h), wall if back == 'white' else K.material('old_brick',
                               rough=.45,
                               image=_old_brick(K.TEX/'old_brick.jpg')) if back == 'brick' else K.material('brick',
                               rough=.9, image=T.brick(K.TEX/'brick.jpg')))
    if back != 'white':
        K.box_uv(rear, 1.04 if back == 'brick' else .92)
    if door is not None:
        K.cut(rear, K.box('hole', (door-.45, y1-.1, GROUND+.01), (door+.45, y1+.12, GROUND+2.1), wall))
        fr = K.box('door', (door-.449, y1+.02, GROUND+.011), (door+.449, y1+.07, GROUND+2.099), dark)
        K.cut(fr, K.box('pane', (door-.36, y1, GROUND+.12), (door+.36, y1+.1, GROUND+2.0), dark))
        parts += [K.bevel(fr, .004, 2),
                  K.box('door_glass', (door-.359, y1+.040, GROUND+.121), (door+.359, y1+.048, GROUND+1.999), K.material('door_glass', (.30, .38, .40), .06))]
    parts += [rear, K.box('wall_right', (x1, y0, GROUND), (x1+.2, y1+.2, h), wall),
              K.box('wall_left', (x0-.2, y0, GROUND), (x0, y1+.2, h), wall),
              K.box('wall_front', (x0, y0-.2, GROUND), (x1, y0, h), wall)]
    if back == 'white':
        parts.append(K.box('skirting', (x0, y1-.014, GROUND), (x1 if door is None else door-.47, y1-.0003, GROUND+.08),
                           K.material('skirting_grey', (.55, .57, .57), .5), .003, 2))
    return parts+[ceiling(x0, x1, y0, y1, h)]+lamps(((-1.1, .5), (.9, .8), (0, -1.0)), h)


def _side(name, outline, x0, x1, mat, r=0.):
    """Extrude an outline drawn in the YZ plane along x."""
    from mathutils import Matrix
    ob = K.extrude(name, outline, x0, x1, mat, r, 2)
    ob.data.transform(Matrix(((0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1))))
    return ob


@K.model
def bulldog_clip(width=.070, span=.176, high=.059, reach=.063, mid=.028, neck=.0135, t=.0020):
    """Large nickel-plated bulldog clip. Its two handles form one plate in the XZ plane (y = 0 is its back), `high` in the middle, with a bar to either
    side; the jaws stick out to -y at height `mid`, `neck` thick on either side there, and end in scalloped lips. It rests on the plate's lower edge and on
    the lips, leaning towards -y."""
    nickel, dark = K.material('nickel', (.52, .53, .53), .26, .9), K.material('clip_spring', (.10, .10, .105), .4, .7)
    w = width/2
    front = K.join(K.extrude('clip', K.rounded_rect((-w, 0), (w, high), .0045, 5), 0, t, nickel, .0005, 2),
                   K.extrude('bars', K.rounded_rect((-span/2, .0004), (span/2, .0200), .0080, 6), .0002, t-.0002, nickel, .0005, 2))
    K.move(front, rot=(90, 0, 0))                        # the plate now fills y = -t .. 0
    a, b = neck, neck-.0014
    wedge = [(-.0010, mid+a), (-.0130, mid+a-.0008), (-reach+.006, mid+.0020), (-reach, mid+.0032), (-reach, mid-.0032),
             (-reach+.006, mid-.0020), (-.0130, mid-a+.0008), (-.0010, mid-a)]
    hollow = [(-t-.0002, mid+b), (-.0128, mid+b-.0008), (-reach+.016, mid+.0022), (-reach+.016, mid-.0022), (-.0128, mid-b+.0008), (-t-.0002, mid-b)]
    jaws = _side('jaws', wedge[::-1], -w+.0005, w-.0005, nickel)
    K.cut(jaws, _side('hollow', hollow[::-1], -.08, .08, dark))
    for k in range(5):                                   # scallops between five teeth
        x = (k-2)*width/4.4
        K.cut(jaws, K.move(K.extrude('scallop', K.circle(.0048, 20), -.02, .02, nickel), (x+width/8.8, -reach-.0019, mid)))
    K.bevel(jaws, .0003, 1, 50)
    K.join(front, jaws)
    r = b-.0022
    spring = K.move(K.revolve('spring',
                              [(0, -w+.003), (r, -w+.003)]+[(r-.0007*(k % 2), -w+.003+(width-.006)*k/40) for k in range(1, 40)]+[(r, w-.003), (0, w-.003)],
                              dark, 24), (0, -t-.0008-r, mid), (0, 90, 0))
    return [front, spring]


@K.model
def cream_table(r=.44):
    """Round cream table on two black posts and a black disc."""
    top, edge = K.material('cream', (.80, .79, .73), .38), K.material('cream_edge', (.70, .69, .63), .5)
    black = K.material('post_black', (.03, .031, .034), .45)
    slab = K.paint(K.extrude('table_top', K.circle(r, 128), -.025, 0, edge, .0015, 2), top, lambda c, n: n.z > .9)
    parts = [slab, K.revolve('disc', [(0, GROUND), (.255, GROUND), (.257, GROUND+.004), (.250, GROUND+.011), (0, GROUND+.012)], black, 72)]
    return parts+[K.box(f'post_{i}', (x-.045, -.025, GROUND+.0121), (x+.045, .025, -.0251), black, .003, 2) for i, x in enumerate((-.10, .10))]


@K.model
def power_box():
    """White floor socket block with a lead."""
    white = K.material('socket_white', (.86, .87, .87), .4)
    line = K.smooth([(0, -.09, .012), (.02, -.16, .004), (.10, -.24, .004), (.17, -.30, .004), (.24, -.42, .004), (.24, -.60, .004)], 6)
    return [K.box('block', (-.035, -.09, 0), (.035, .09, .035), white, .004, 3), K.sweep('lead', line, K.circle(.0035, 10), white)]


def _merge(name, parts):
    """Several closed solids as one part."""
    import bmesh
    import bpy
    bm, mats = bmesh.new(), []
    uv = bm.loops.layers.uv.new('UVMap')
    for ob in parts:
        before, slots = len(bm.faces), []
        for m in ob.data.materials:
            if m not in mats:
                mats.append(m)
            slots.append(mats.index(m))
        bm.from_mesh(ob.data)
        bm.faces.ensure_lookup_table()
        for f in bm.faces[before:]:
            f.material_index = slots[f.material_index]
        bpy.data.objects.remove(ob)
    out = K._object(name, bm, mats[0])
    for m in mats[1:]:
        out.data.materials.append(m)
    return out


def _keypad(path, w, l):
    """Key tops of a desk calculator, seen from above: a plan of w x l millimetres, 10 pixels per millimetre."""
    im = Image.new('RGB', (w*10, l*10), (18, 19, 22))
    d = ImageDraw.Draw(im)
    for x0, y0, x1, y1, text, rgb, ink in _KEYS:
        d.rectangle([x0*10-8, (l-y1)*10-8, x1*10+8, (l-y0)*10+8], fill=rgb)
        d.text(((x0+x1)*5, (l-(y0+y1)/2)*10), text, fill=ink, font=ImageFont.load_default(88 if len(text) < 2 else 62), anchor='mm')
    im.save(path)
    return path


def _keys():
    black, grey, green, pink, white, ink = (26, 27, 31), (150, 156, 164), (40, 150, 125), (206, 168, 178), (225, 228, 230), (30, 32, 36)
    out = []
    for j, row in enumerate((('0', '00', '.'), ('1', '2', '3'), ('4', '5', '6'), ('7', '8', '9'))):
        out += [(7+i*25, 6+j*20, 26+i*25, 20+j*20, t, black, white) for i, t in enumerate(row)]
    out += [(82, 6, 101, 40, '+', green, white), (107, 6, 126, 20, '=', grey, ink)]
    out += [(82, 46, 101, 60, 'x', grey, ink), (82, 66, 101, 80, '÷', grey, ink)]
    out += [(107, 26+j*20, 126, 40+j*20, t, grey, ink) for j, t in enumerate(('-', '%', '√'))]
    return out+[(7+i*25, 86, 26+i*25, 97, t, grey, ink) for i, t in enumerate(('MR', 'M-', 'M+'))]+[(82, 86, 106, 99, 'AC', pink, ink),
            (112, 86, 126, 97, 'CE', green, white)]


_KEYS = _keys()


@K.model
def calculator(scale=1., rise=27., t=.0126, shell=0., overhang=.020):
    """Twelve-digit desk calculator. The origin is under the middle of its key end, +y runs to the display, whose panel is raised by `rise` degrees
    and stands out over the battery foot below it. t is the thickness of the case, of which `shell` is a lower half set back by 1.2 mm."""
    case, foot = K.material('calc_case', (.030, .031, .036), .38), K.material('calc_foot', (.045, .05, .055), .55)
    lens = K.material('calc_display', (.17, .19, .16), .12)
    tops = K.material('calc_keys', rough=.42, image=_keypad(K.TEX/'calc_keys.png', 134, 106))
    width, keys, panel = .134*scale, .106*scale, .060*scale
    a, w = rise*pi/180, width/2
    lo, hi = .0020, .0020+.0035*scale                                # height of the case's underside at the key end and at the bend
    y1, z_end = keys+panel*cos(a), hi+panel*sin(a)
    def layer(name, z0, z1, d, mat):
        """The case between the heights z0 and z1 above its underside, d smaller all round."""
        at = lambda y, z, h: (y-h*sin(a), z+h*cos(a))
        profile = [(d, lo+z0), (keys-z0*sin(a)*.5, hi+z0), at(y1-d*cos(a), z_end-d*sin(a), z0),
                   at(y1-d*cos(a), z_end-d*sin(a), z1), (keys-z1*sin(a)*.5, hi+z1), (d, lo+z1)]
        body = _side(name, profile, -w+d, w-d, mat, min(.0022, (z1-z0)*.25))
        return K.boolean(body, K.extrude('corners', K.rounded_rect((-w+d, -.012), (w-d, y1), .009, 4), -.01, .10, mat), 'INTERSECT')
    body = layer('calculator', shell, t, 0, case)
    if shell:
        K.join(body, layer('shell', 0, shell+.0008, .0012, foot))
    # Battery foot: from the bend to `overhang` short of the display's edge, 7 mm in from either side, down to the table.
    ya, yb = keys-.030*scale, keys+(panel-overhang)*cos(a)
    ha, hb = lo+(hi-lo)*ya/keys, hi+(panel-overhang)*sin(a)
    base = _side('foot', [(ya, 0), (yb-.003, 0), (yb, .004), (yb, hb+.0008), (keys, hi+.0008), (ya, ha+.0008)], -w+.007, w-.007, foot, .0012)
    pads = [K.box(f'pad_{i}', (x-.006, .004, 0), (x+.006, .012, .0030), foot, .0006, 1) for i, x in enumerate((-w+.014, w-.014))]
    # Display window and a strip for the solar cell, 0.6 mm proud of the panel.
    def on_panel(ob):
        for v in ob.data.vertices:
            x, y, z = v.co
            v.co = x, keys+y*cos(a)-(z+t)*sin(a), hi+y*sin(a)+(z+t)*cos(a)
        return ob
    window = on_panel(K.box('window', (-w+.008, .024*scale, -.0010), (w-.008, .053*scale, .0006), lens, .0004, 1))
    cell = on_panel(K.box('cell', (-w+.008, .010*scale, -.0010), (w-.048*scale, .019*scale, .0005), K.material('calc_cell', (.05, .035, .05), .2), .0004, 1))
    slope, k = (hi-lo)/keys, 1e-3*scale
    caps = []
    for i, (x0, q0, x1, q1, *_) in enumerate(_KEYS):
        cap = K.extrude(f'key_{i}', K.rounded_rect((x0*k-w, q0*k), (x1*k-w, q1*k), .0026*scale, 2), -.0010, .0032, tops, .0008, 1)
        for v in cap.data.vertices:
            v.co.z += lo+t+v.co.y*slope
        caps.append(cap)
    pad = K.fit_uv(_merge('keys', caps), (-w, 0), (w, keys))
    return [body, base, window, cell, pad]+pads


@K.model
def black_box(size=(.31, .125, .075)):
    """Black carton with a lid."""
    w, d, h = size
    lid, low = K.material('box_black', (.025, .025, .03), .5), K.material('box_dark', (.06, .055, .075), .6)
    return [K.box('carton', (-w/2+.002, -d/2+.002, 0), (w/2-.002, d/2-.002, h-.030), low, .001, 1),
            K.box('lid', (-w/2, -d/2, h-.0295), (w/2, d/2, h), lid, .0015, 2),
            K.box('label', (-w*.05, -d*.30, h+.0001), (w*.30, d*.30, h+.0006), K.material('box_label', (.16, .16, .17), .4), .0002, 1)]


def _cutter(path, w, l):
    """Seen from above, w x l millimetres at 10 pixels per millimetre: pale blue plastic with a handwritten paper label."""
    im = Image.new('RGB', (w*10, l*10), (108, 164, 190))
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = 145, l*10-425, 275, l*10-165
    d.rectangle([x0, y0, x1, y1], fill=(203, 182, 208))
    ink = (52, 40, 66)
    for k, strokes in enumerate((((2, 2, 8, 1), (5, 0, 2, 8), (3, 4, 9, 8), (7, 0, 5, 8), (11, 1, 9, 5), (10, 3, 14, 8)),
                                 ((1, 3, 13, 3), (7, 0, 7, 9), (7, 3, 2, 8), (7, 3, 12, 8), (3, 1, 5, 2)),
                                 ((2, 0, 2, 9), (2, 0, 12, 0), (12, 0, 12, 9), (2, 3, 12, 3), (2, 6, 12, 6), (7, 0, 7, 9)))):
        for a, b, c, e in strokes:
            d.line([x0+22+a*6, y0+18+k*78+b*7, x0+22+c*6, y0+18+k*78+e*7], fill=ink, width=5)
    im.save(path)
    return path


@K.model
def safety_cutter(length=.117, width=.031, far=.0235, t=.0175):
    """Pale blue plastic knife with a hidden blade, lying flat along y: round and wide at -y, narrower at +y where a hanging hole goes through it.
    Its upper face is flat with a broad bevel on the -x side. The origin is on the table under its middle."""
    blue, top = K.material('cutter_blue', (.425, .645, .745), .32), K.material('cutter_top', rough=.34, image=_cutter(K.TEX/'cutter.png', 34, 122))
    half, L, n = width/2, length/2, 40
    # Cross-section for half width 1 and thickness 1, rounded.
    ring = K.rounded_rect((-1, 0), (1, 1), .16, 4)
    ring = [(x, z) for x, z in ring]
    def section(y):
        u = (y+L)/length
        w = half*(1-max(0, u-.30)/.70*(1-far/width))
        near, end = half*.98, .0100
        if y < -L+near:
            w *= max(1-((near-(y+L))/near)**2, 0)**.5
        if y > L-end:
            w *= .40+.60*max(1-((end-(L-y))/end)**2, 0)**.5
        h = t*(1-.35*max(0, 1-(y+L)/.012)**2-.25*max(0, 1-(L-y)/.008)**2)
        out = []
        r = min(.0042, w*.7)
        for x, z in K.rounded_rect((-w, 0), (w, h), r, 5):
            cut = z-(h-max(0, (-w*.18)-x)*.62)                      # the bevel falls away towards -x
            out.append((x, y, z-max(cut, 0)))
        return out
    ys = [-L+.0002, -L+.0008, -L+.002, -L+.004, -L+.007, -L+.011, -L+.016]+list(np.linspace(-L+.022, L-.014, 12))+[L-.010, L-.007, L-.0045, L-.0025, L-.0010, L-.0003]
    body = K.loft('cutter', [section(y) for y in ys], blue)
    K.box_uv(body)
    K.paint(body, top, lambda c, m: m.z > .9)
    K.fit_uv(body, (-.017, -.061), (.017, .061))
    hole = K.smooth([(-.0006, L-.0045), (-.0034, L-.0070), (-.0026, L-.0105), (.0008, L-.0135), (.0036, L-.0095), (.0032, L-.0060)], 4, True)
    K.cut(body, K.extrude('hole', hole, -.01, .03, blue))
    button = K.revolve('button', [(0, -.002), (.0052, -.002), (.0050, .0002), (.0040, .0009), (0, .0011)], blue, 28)
    return [K.join(body, K.move(button, (.0035, -.002, t-.0002)))]


@K.model
def dried_vase(branches=26, seed=5):
    """White lumpy vase with a bush of dried red twigs."""
    from random import Random
    R = Random(seed)
    white, twig = K.material('lumpy_white', (.93, .92, .87), .5), K.material('twig_red', (.42, .17, .13), .8)
    line = [(0, 0), (.030, 0), (.043, .006), (.049, .020), (.044, .033), (.036, .038), (.042, .046), (.043, .056), (.036, .068), (.026, .073), (.024, .070), (.024, .030), (0, .030)]
    pot = K.revolve('vase', line[:2]+[p for p in K.smooth(line[1:11], 4)][1:]+line[11:], white, 56)
    for v in pot.data.vertices:
        a = np.arctan2(v.co.y, v.co.x)
        k = 1+.10*np.cos(2*a)*(1 if v.co.z < .069 and np.hypot(v.co.x, v.co.y) > .026 else 0)
        v.co.x, v.co.y = v.co.x*k, v.co.y*k
    parts = [pot]
    for i in range(branches):
        a, s = 2.399963*i, (i+.5)/branches
        out, up = .030+.105*s**.8, .235-.115*s+.02*R.random()
        base = (.012*s*cos(a), .012*s*sin(a), .0296)
        top = (.021*s*cos(a), .021*s*sin(a), .075)
        tip = (out*cos(a), out*sin(a), .06+up)
        path = K.smooth([base, top, (top[0]*.6+tip[0]*.4+R.uniform(-.006, .006), top[1]*.6+tip[1]*.4+R.uniform(-.006, .006), (top[2]+tip[2])/2), tip], 3)
        parts.append(K.sweep(f'twig_{i}', path, K.circle(.0011, 6), twig))
        for j in range(5):
            p = np.array(path[-2-j]) if j < len(path)-3 else np.array(path[-2])
            b, l = a+R.uniform(-1.6, 1.6), R.uniform(.022, .048)
            q = p+np.array([l*.7*cos(b), l*.7*sin(b), l*R.uniform(.25, .9)])
            parts.append(K.sweep(f'side_{i}_{j}', [tuple(p), tuple((p+q)/2+[0, 0, .003]), tuple(q)], K.circle(.0009, 5), twig))
    return parts


@K.model
def lid_jar(r=.042, height=.165, rgb=(.80, .84, .85)):
    """Clear jar with a white screw lid."""
    glass, white = K.material('jar_glass', rgb, .10), K.material('jar_lid', (.93, .93, .92), .4)
    jar = K.revolve('jar', [(0, .004), (r*.7, .004), (r*.78, 0), (r-.003, .002), (r, .008), (r, height-.045), (r-.004, height-.036), (r-.004, height-.0290), (0, height-.0290)], glass, 64)
    lid = K.revolve('jar_lid', [(0, height-.0288), (r, height-.0288), (r+.001, height-.027), (r+.001, height-.003), (r-.002, height), (0, height)], white, 64)
    tab = K.box('tab', (r-.002, -.006, height-.016), (r+.011, .006, height-.010), white, .002, 2)
    return [jar, K.join(lid, tab)]


@K.model
def wiping_cloth(size=(.165, .165), rgb=(.075, .20, .74)):
    """Microfibre cloth folded twice, one corner turned back."""
    cloth = K.material('microfibre', rgb, .95)
    a, b = size[0]/2, size[1]/2
    parts = []
    for i, (outline, z0, z1) in enumerate((([(-a, -b), (a*.92, -b*.90), (a, b*.62), (-a*.96, b*.80)], 0, .008), ([(-a*.02, -b*.97), (a*.90, -b*.84), (a*.98, b*.66), (a*.80, b*1.12), (a*.10, b*.60)], .0083, .016))):
        ob = K.extrude(f'cloth_{i}', K.subdivide(K.smooth([p for q, r in zip(outline, outline[1:]+outline[:1]) for p in (q, ((q[0]+r[0])/2, (q[1]+r[1])/2))], 4, True), .01), z0, z1, cloth, .0032, 3)
        parts.append(ob)
    return parts


@K.model
def snap_cutter(length=.100, width=.0168, tip=.0128, t=.0098, rgb=(.90, .74, .10)):
    """Slim snap-off cutter lying along y, blade drawn in at +y, a black end cap at -y with a black slider bar in front of it. Origin on the table under its middle."""
    shell, black = K.material('snap_shell', rgb, .38), K.material('snap_black', (.035, .037, .04), .42)
    steel = K.material('snap_steel', (.70, .71, .73), .3, .85)
    L, w, n = length/2, width/2, tip/2
    body = K.extrude('snap_cutter',
                     [(-w, -L+.012), (w, -L+.012), (w, -L+.045), (n+.0004, L-.004), (n, L), (-n+.0010, L-.0045), (-n-.0004, L-.010), (-w, -L+.045)],
                     0, t, shell, .0016, 3)
    K.cut(body, K.box('mouth', (-n+.0018, L-.055, t*.34), (n-.0018, L+.01, t*.56), black))          # the blade's channel, open at the nose
    blade = K.extrude('blade', [(-n+.0022, -L+.060), (n-.0022, -L+.060), (n-.0022, L-.0030), (-n+.0022, L-.0085)], t*.40, t*.40+.0008, steel)
    K.join(body, K.box('blade_foot', (-n+.0020, L-.056, t*.30), (n-.0020, L-.046, t*.60), black))
    K.join(body, blade)
    cap = K.extrude('end_cap', K.rounded_rect((-w-.0007, -L), (w+.0007, -L+.0125), .0045, 6), -.0000, t+.0006, black, .0014, 3)
    K.join(body, cap)
    bar = K.extrude('slider', K.rounded_rect((-.0024, -L+.008), (.0024, -L+.043), .0023, 6), t-.0006, t+.0018, black, .0006, 2)
    return [K.join(body, bar)]


@K.model
def lattice_cup(r=.036, foot=.031, height=.098, wall=.0024, cols=26, rows=9, rgb=(.86, .66, .63)):
    """Plastic pen cup with rows of small square holes all round."""
    import bmesh
    mat = K.material('lattice_cup', rgb, .5)
    n, (z0, z1) = cols*2, (.012, height-.010)
    zs = [0, z0]+[z0+(z1-z0)*(k+f)/rows for k in range(rows) for f in (.62, 1)]+[height]
    bm = bmesh.new()
    at = lambda i, k, d: (lambda R, a: bm.verts.new((R*cos(a), R*sin(a), zs[k])))(foot+(r-foot)*zs[k]/height-d, 2*pi*(i+(.18 if i % 2 else 0))/n)
    out, inn = [[[at(i, k, d) for i in range(n)] for k in range(len(zs))] for d in (0, wall)]
    hole = lambda i, k: i % 2 == 1 and 1 <= k < len(zs)-2 and k % 2 == 1
    for k in range(len(zs)-1):
        for i in range(n):
            j = (i+1) % n
            if hole(i, k):                               # the four sides of a hole
                bm.faces.new((out[k][i], inn[k][i], inn[k][j], out[k][j])); bm.faces.new((out[k+1][j], inn[k+1][j], inn[k+1][i], out[k+1][i]))
                bm.faces.new((out[k+1][i], inn[k+1][i], inn[k][i], out[k][i])); bm.faces.new((out[k][j], inn[k][j], inn[k+1][j], out[k+1][j]))
            else:
                bm.faces.new((out[k][i], out[k][j], out[k+1][j], out[k+1][i])); bm.faces.new((inn[k][j], inn[k][i], inn[k+1][i], inn[k+1][j]))
    for i in range(n):
        j = (i+1) % n
        bm.faces.new((out[-1][i], out[-1][j], inn[-1][j], inn[-1][i])); bm.faces.new((out[0][j], out[0][i], inn[0][i], inn[0][j]))
    bm.normal_update()
    cup = K._object('lattice_cup', bm, mat)
    return [K.join(cup, K.revolve('cup_floor', [(0, .0012), (foot-wall*.4, .0012), (foot-wall*.4+.0002, .0040), (0, .0040)], mat, n))]


def _tape_core(path):
    """Print inside the paper core of a roll of tape: u around, v up."""
    im = Image.new('RGB', (1536, 300), (222, 226, 226))
    d = ImageDraw.Draw(im)
    for k in range(3):
        x = k*512
        d.ellipse([x+40, 60, x+190, 240], fill=(70, 150, 176))
        d.text((x+320, 100), 'CLEAR TAPE', fill=(40, 60, 76), font=ImageFont.load_default(44), anchor='mm')
        d.text((x+330, 190), '48 mm x 100 m', fill=(90, 110, 122), font=ImageFont.load_default(26), anchor='mm')
    im.save(path)
    return path


@K.model
def tape_roll(r=.0605, core=.0385, height=.048):
    """Nearly full roll of clear packing tape lying on its side, on a printed paper core 2.5 mm thick that stands out by 0.3 mm."""
    tape, paper = K.material('clear_tape', (.80, .83, .80), .22), K.material('tape_core', rough=.6, image=_tape_core(K.TEX/'tape_core.png'))
    line = [(core, .0006), (core+.0006, 0), (core+.0025, 0), (core+.0027, .0003), (r-.0008, .0003), (r, .0011),
            (r, height-.0011), (r-.0008, height-.0003), (core+.0027, height-.0003), (core+.0025, height),
            (core+.0006, height), (core, height-.0006), (core, .0006)]
    n = 96
    # A ring: swept round once and closed on itself.
    import bmesh
    bm = bmesh.new()
    rings = [[bm.verts.new((q*cos(2*pi*k/n), q*sin(2*pi*k/n), z)) for q, z in line[:-1]] for k in range(n)]
    uv = bm.loops.layers.uv.new('UVMap')
    for k in range(n):
        a, b = rings[k], rings[(k+1) % n]
        for i in range(len(a)):
            j = (i+1) % len(a)
            f = bm.faces.new((a[i], b[i], b[j], a[j]))
            for loop, u in zip(f.loops, (k, k+1, k+1, k)):
                loop[uv].uv = 1-u/n, loop.vert.co.z/height
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ob = K._object('tape_roll', bm, tape)
    K.paint(ob, paper, lambda c, m: np.hypot(c.x, c.y) < core+.0026)
    return [ob]


@K.model
def gaming_mouse(width=.0702, length=.136, height=.040):
    """Black wired gaming mouse, +y to the front where the buttons end in a notched arrow. The sides are widest near the table and lean in above.
    The cable comes out of the front, left of the notch, at (-.013, .066, .008). Origin on the table under its middle."""
    black, plate = K.material('mouse_black', (.040, .044, .046), .42), K.material('mouse_plate', (.085, .105, .10), .5)
    white, dark = K.material('mouse_white', (.88, .89, .88), .4), K.material('mouse_dark', (.012, .013, .014), .35)
    w0 = width/2
    knots = np.array([(-66, 5), (-64.5, 11), (-61, 17), (-55, 23), (-47, 28), (-38, 31.6), (-28, 33.4), (-19, 33.2),
                      (-10, 31.9), (-3, 31.4), (5, 32.6), (12, 34.2), (20, 35.1), (30, 35.1), (40, 35.1), (48, 34.8),
                      (53, 33.2), (58, 27), (63, 19.5), (67, 13), (69.5, 8.5)])
    top = np.array([(-66, 9), (-61, 17), (-55, 24), (-45, 31), (-33, 36.5), (-20, 39.4), (-5, 40), (10, 39), (25, 36.4), (40, 32), (55, 26), (69.5, 19)])
    ys = np.concatenate([np.array([-66, -65.4, -64, -61.5, -58, -54, -49, -43, -37, -31, -26, -21.5, -17]),
                         np.linspace(-13, 47, 25), [50, 52.5, 55, 58, 61, 64, 67, 69.5]])
    loops = []
    for y in ys:
        w = np.interp(y, knots[:, 0], knots[:, 1])*w0/.0351*1e-3
        h = np.interp(y, top[:, 0], top[:, 1])*height/40
        side = [(.90, 0), (.965, .0010), (1, .0042), (1, .0085), (1, .0120), (.972, .0160),
                (.940, .0205)] if h > .026 else [(.90, 0), (.965, .0010), (1, .003), (1, min(.0085, h*.40)), (.995, h*.52),
                (.972, h*.64), (.94, h*.74)]
        z0 = side[-1][1]
        dome = [(.940*cos(a)**.62, z0+(h-z0)*sin(a)**.92) for a in np.linspace(0, pi/2, 11)[1:-1]]
        right = [(w*a, .0008+b) for a, b in side+dome]
        ring = right+[(0, .0008+h)]+[(-x, z) for x, z in right[::-1]]
        # Rows bend back beside the middle, so that the seam between buttons and palm rest is a V.
        bend = lambda x: -.55*abs(x)*float(np.clip(min((y+42)/25, (40-y)/22), 0, 1))
        loops.append([(x, y*length/136+bend(x), z) for x, z in ring])
    body = K.loft('gaming_mouse', loops, black)
    seam = lambda c: c.y+.55*abs(c.x)
    K.paint(body, plate, lambda c, n: seam(c) > .0065 and c.z > .0205)
    notch = K.extrude('notch', [(-.0058, .034), (.0058, .034), (.0072, .10), (-.0072, .10)], .0125, .06, dark)
    K.cut(body, notch)
    wheel = K.move(K.revolve('wheel', [(0, -.0036), (.0095, -.0036), (.0108, -.0024), (.0108, .0024), (.0095, .0036), (0, .0036)], dark, 40),
                   (0, .0455, .0215), (0, 90, 0))
    K.join(body, wheel)
    # Two small buttons in a white frame, on the slope behind the wheel.
    a = -9.5
    frame = K.box('frame', (-.0056, -.0135, -.004), (.0056, .0135, .0012), white, .0006, 2)
    for s in (-1, 1):
        K.cut(frame, K.box('well', (-.0040, s*.0062-.0050, 0), (.0040, s*.0062+.0050, .01), dark))
    K.join(body, K.move(frame, (0, .0185, .0385), (a, 0, 0)))
    feet = [K.box(f'foot_{i}', (x-.007, y-.003, 0), (x+.007, y+.003, .0012), dark, .0003,
                  1) for i, (x, y) in enumerate(((0, .050), (-.013, -.045), (.013, -.045)))]
    for f in feet:
        K.join(body, f)
    sleeve = K.move(K.revolve('sleeve', [(0, -.012), (.0026, -.012), (.0026, .003), (.0020, .0045), (0, .0045)], dark, 20), (-.013, .060, .0080), (-90, 0, 0))
    return [K.join(body, sleeve)]


@K.model
def usb_plug():
    """USB-A plug on its cable's end, lying along y: metal tongue to +y, the cable leaves at y = 0. Origin on its axis."""
    dark, steel = K.material('mouse_dark', (.012, .013, .014), .35), K.material('usb_steel', (.72, .73, .74), .25, .9)
    inside = K.material('usb_tongue', (.92, .92, .90), .5)
    grip = K.box('usb_plug', (-.0078, 0, -.0040), (.0078, .0290, .0040), dark, .0016, 3)
    shell = K.box('usb_shell', (-.0061, .0284, -.00225), (.0061, .0420, .00225), steel, .0002, 1)
    K.cut(shell, K.box('mouth', (-.0056, .0310, -.0018), (.0056, .06, .0018), inside))
    K.join(grip, shell)
    return [K.join(grip, K.box('usb_tongue', (-.0055, .0300, -.0017), (.0055, .0412, .0001), inside))]


def _twin(path, body, ink):
    """Print of a twin-tip marker: u around, v from the small cap to the big one."""
    w, h = 384, 1024
    im = Image.new('RGB', (h, w), body)
    d = ImageDraw.Draw(im)
    for k in range(2):
        y = w*(.25+.5*k)
        d.rounded_rectangle([40, y-34, h-40, y+34], 20, outline=ink, width=5)
        d.text((h/2, y), 'TWIN  MARKER', fill=ink, font=ImageFont.load_default(74), anchor='mm')
        d.text((h/2, y+82), 'permanent ink   fine 0.5   medium 1.0', fill=ink, font=ImageFont.load_default(26), anchor='mm')
    im.rotate(90, expand=True).save(path)
    return path


@K.model
def twin_marker(barrel=.0105, body=(22, 24, 27), cap_rgb=(.045, .05, .055)):
    """Two-ended marker, 147 mm long, along x: the big cap with its clip to -x, the small cap to +x. The origin is on the axis, 49 mm from the small end."""
    tag = '_'.join(map(str, body))
    black, white = K.material('twin_cap_'+tag, cap_rgb, .34), K.material('twin_ring', (.86, .87, .87), .4)
    print_ = K.material('twin_print_'+tag, rough=.36, image=_twin(K.TEX/f'twin_{tag}.png', body, (214, 218, 220) if sum(body) < 400 else (40, 50, 150)))
    R, r = barrel/2+.0006, barrel/2
    # z runs from the small end (-.049) to the top of the big cap (.098).
    line = [(0, -.049), (r*.62, -.049), (r*.74, -.0484), (r*.80, -.0470), (r*.88, -.0312), (r*.88, -.0304), (r*.97, -.0302),
            (r, -.0296), (r, -.0132), (r-.0003, -.0128), (r-.0003, -.0120), (r, -.0116)]
    line += [(r, z) for z in np.linspace(0, .050, 6)]+[(r-.0003, .0514), (R-.0002, .0516), (R, .0520),
            (R, .0534)]+[(R, z) for z in (.060, .075, .088)]+[(R*.93, .0955), (R*.80, .0975), (R*.60, .098), (0, .098)]
    pen = K.revolve('twin_marker', line, black, 40)
    K.paint(pen, print_, lambda c, n: -.0115 < c.z < .0505)
    K.paint(pen, white, lambda c, n: .0516 < c.z < .0534 and (n.z*n.z) < .5)
    uv = pen.data.uv_layers['UVMap'].data
    for f in pen.data.polygons:
        if f.material_index == 1:
            for li in f.loop_indices:
                uv[li].uv = uv[li].uv[0], (pen.data.vertices[pen.data.loops[li].vertex_index].co.z+.0116)/.0616
    clip = K.sweep('clip',
                   [(R-.0008, 0, .0940), (R+.0010, 0, .0935), (R+.0017, 0, .0900), (R+.0016, 0, .0750), (R+.0011, 0, .0610), (R+.0007, 0, .0585)],
                   K.rounded_rect((-.0018, -.0006), (.0018, .0006), .0004, 2), black, (0, 1, 0))
    K.join(pen, clip)
    K.join(pen, K.box('clip_foot', (R-.0008, -.0012, .0590), (R+.0009, .0012, .0612), black, .0003, 1))
    return [K.move(pen, rot=(0, -90, 0))]


def _doodles(path):
    """White board with a few faint pen strokes; 1.0 x .9 m."""
    im = Image.new('RGB', (2000, 1800), (214, 222, 224))
    d = ImageDraw.Draw(im)
    ink = (52, 56, 62)
    for k in range(12):
        d.line([170+k*17, 300+(k*k)//9, 160+k*17, 372+(k*k)//9], fill=ink, width=4)
    d.arc([150, 270, 420, 460], 190, 350, fill=ink, width=5)
    d.arc([110, 110, 380, 300], 200, 340, fill=ink, width=4)
    d.ellipse([330, 190, 400, 240], outline=ink, width=4)
    for a in (0, 26, 60):
        d.arc([1300, 300+a, 1880, 640+a], 215, 320, fill=(110, 116, 122), width=4)
    d.line([1560, 210, 1660, 420], fill=(110, 116, 122), width=4)
    d.line([1640, 200, 1590, 410], fill=(110, 116, 122), width=4)
    im.save(path)
    return path


@K.model
def board_stand(x0=-.42, x1=.545, height=.86, tray=(-.142, .289), depth=.054):
    """Whiteboard on a wheeled black stand, facing -y. The face of the board is the plane y = 0; the floor of its pen tray, an open steel channel in front of
    the board's lower rail, is z = 0."""
    white, black, wheel = K.material('board_white', rough=.12, image=_doodles(K.TEX/'doodles.png')), K.material('board_black', (.035, .037, .04), .42), K.material('castor', (.10, .10, .11), .5)
    zb, r = .012, .011                                       # lower edge of the white face, half width of the frame's bars
    panel = K.box('panel', (x0+.012, 0, zb-.004), (x1-.012, .012, height-.004), white)
    K.fit_uv(panel, (x0, zb), (x1, height), (0, 2))
    parts = [panel]
    for name, lo, hi in (('rail_low', (x0+.0225, -.0050, zb-.0265), (x1-.0225, .020, zb-.0045)), ('rail_top', (x0+.0225, -.0050, height-.0035), (x1-.0225, .020, height+.020)),
                         ('post_left', (x0-.012, -.0050, -.60), (x0+.0115, .020, height+.020)), ('post_right', (x1-.0115, -.0050, -.60), (x1+.012, .020, height+.020)),
                         ('cross', (x0+.0120, -.004, -.42), (x1-.0120, .019, -.397))):
        parts.append(K.box(name, lo, hi, black, .002, 2))
    for i, x in enumerate((x0, x1)):
        parts.append(K.box(f'leg_{i}', (x-.014, -.27, -.655), (x+.014, .27, -.6005), black, .003, 2))
        for j, y in enumerate((-.25, .25)):
            parts.append(K.move(K.revolve(f'castor_{i}{j}', [(0, -.011), (.030, -.011), (.034, -.008), (.034, .008), (.030, .011), (0, .011)], wheel, 28), (x, y, -.7000), (0, 90, 0)))
            parts.append(K.box(f'fork_{i}{j}', (x-.018, y-.012, -.6650), (x+.018, y+.012, -.6555), black, .002, 1))
    d, t = depth, .0016                                      # the tray's section: front lip, floor, back
    y1 = -.0056
    section = [(y1-d, .0085), (y1-d, -t), (y1, -t), (y1, .016), (y1-t, .016), (y1-t, 0), (y1-d+t, 0), (y1-d+t, .0085)]
    parts.append(_side('tray', section, tray[0], tray[1], black, .0005))
    return parts


@K.model
def magnet(rgb=(.05, .55, .10), r=.0145, t=.0085):
    """Round board magnet, its back on the plane y = 0, standing out to -y."""
    return [K.move(K.revolve('magnet', [(0, 0), (r-.0006, 0), (r, .0006), (r, t-.003), (r-.003, t), (0, t)],
                             K.material('magnet_%d_%d' % (rgb[0]*100, rgb[1]*100), rgb, .35), 40), rot=(90, 0, 0))]


def _sketch(path):
    """A small botanical drawing on white card."""
    im = Image.new('RGB', (600, 460), (232, 234, 234))
    d = ImageDraw.Draw(im)
    for k in range(9):
        a = -1.2+.3*k
        x, y = 300+120*sin(a), 230-95*cos(a)
        d.line([300, 340, x, y], fill=(70, 74, 78), width=3)
        for r in (10, 20, 28):
            d.ellipse([x-r, y-r*.7, x+r, y+r*.7], outline=(60, 64, 68), width=2)
    im.save(path)
    return path


@K.model
def photo_frame(size=(.157, .120), depth=.0175, bar=.0115, panel=.0062, stand=False):
    """Black picture frame lying on its face at z = 0, long side along x. Its back is open: behind a border `bar` wide the brown backing lies in a recess,
    `panel` above the glass. stand: with a strut for standing upright, leaning back by 12 degrees."""
    black, kraft, card = K.material('frame_black', (.030, .030, .032), .32), K.material('frame_kraft', (.64, .50, .36), .8), K.material('frame_card', rough=.10, image=_sketch(K.TEX/'sketch.png'))
    x, y = size[0]/2, size[1]/2
    ob = K.box('photo_frame', (-x, -y, 0), (x, y, depth), black, .0012, 2)
    face = .0010
    K.cut(ob, K.box('recess', (-x+bar, -y+bar, face+panel), (x-bar, y-bar, .1), black))
    K.cut(ob, K.box('front', (-x+bar*.75, -y+bar*.75, -.1), (x-bar*.75, y-bar*.75, face), black))
    K.paint(ob, kraft, lambda c, n: n.z > .95 and abs(c.z-face-panel) < 1e-4)
    K.paint(ob, card, lambda c, n: n.z < -.95 and abs(c.z-face) < 1e-4)
    K.fit_uv(ob, (-x+bar, -y+bar), (x-bar, y-bar), flip=True)
    if stand:
        K.join(ob, K.sweep('strut', [(0, -.005, face+panel-.001), (0, .070, .050)], K.rounded_rect((-.014, -.0010), (.014, .0010), .0006, 2), black))
    return [ob]


def _linen(path, rgb=(.245, .300, .315)):
    """Fine grey-green book cloth."""
    n = 512
    y, x = np.mgrid[0:n, 0:n]
    weave = .5+.25*np.sin(x*2*pi/8)*np.sin(y*2*pi/8)+.35*(T._noise(n, n, (120, 120), 3)-.5)
    return T._save(path, np.array(rgb)*(.86+.28*weave)[..., None])


def _dots(path):
    """Cream page with a grid of grey dots, 148 x 210 mm."""
    im = Image.new('RGB', (1036, 1470), (238, 237, 228))
    d = ImageDraw.Draw(im)
    for x in range(35, 1036, 35):
        for y in range(35, 1470, 35):
            d.ellipse([x-2, y-2, x+2, y+2], fill=(196, 197, 192))
    im.save(path, quality=94)
    return path


def _palace(path, rgb):
    """Cover picture, 210 x 148 mm: a palace on its terraces, a blossoming branch and water, in gold and white lines on slate. u runs from the head to the foot of the book."""
    w, h = 1040, 1480                                    # drawn upright, turned at the end
    a = np.array(rgb)*(.92+.16*T._noise(h, w, (12, 9), 4))[..., None]
    y = np.linspace(0, 1, h)[:, None, None]
    a = a*(1-np.clip((y-.80)/.2, 0, 1))+np.array([.04, .11, .22])*np.clip((y-.80)/.2, 0, 1)
    im = Image.fromarray((255*np.clip(a, 0, 1)).astype('uint8'))
    d, g = ImageDraw.Draw(im), np.random.default_rng(3)
    gold, pale, red = (176, 160, 140), (206, 210, 206), (150, 118, 112)
    def roof(cx, y, half, up):
        d.polygon([(cx-half, y), (cx-half*.80, y-up*.35), (cx-half*.52, y-up), (cx+half*.52, y-up), (cx+half*.80, y-up*.35), (cx+half, y)],
                  fill=red, outline=gold)
        for k in range(1, 24):
            d.line([(cx-half+2*half*k/24, y), (cx+half*.52*(k/12-1), y-up)], fill=gold, width=1)
        d.line([(cx-half, y), (cx+half, y)], fill=pale, width=4)
    for i, (hw, yy) in enumerate(((60, 700), (75, 745), (92, 795))):
        roof(330, yy, hw, 34)
        d.rectangle([330-hw*.6, yy, 330+hw*.6, yy+14], fill=red)
    roof(430, 930, 390, 74)
    d.rectangle([110, 932, 750, 960], fill=(96, 92, 96))
    roof(430, 1010, 440, 46)
    d.rectangle([60, 1012, 800, 1070], fill=(86, 86, 94))
    for x in range(75, 800, 30):
        d.rectangle([x, 1014, x+7, 1070], fill=gold)
    for k, yy in enumerate((1085, 1110, 1135)):
        d.line([(0, yy), (1040, yy)], fill=pale, width=5)
        for x in range(0, 1040, 22):
            d.line([(x, yy), (x, yy+18)], fill=pale, width=3)
    for x in (300, 430, 560):
        d.arc([x-40, 1165, x+40, 1270], 180, 360, fill=pale, width=4)
    def branch(x, yy, a0, l, w0):
        if l < 24:
            d.ellipse([x-11, yy-11, x+11, yy+11], outline=pale, width=4)
            return
        for _ in range(3):
            q, z = x+.34*l*cos(a0), yy+.34*l*sin(a0)
            d.line([(x, yy), (q, z)], fill=pale, width=w0)
            x, yy, a0 = q, z, a0+g.normal(0, .25)
            if g.random() < .7:
                r = 9+6*g.random()
                d.ellipse([x-r, yy-r, x+r, yy+r], outline=pale, width=4)
        for t in (-.6, .5):
            branch(x, yy, a0+t+g.normal(0, .15), l*.62, max(3, w0-2))
    branch(1040, 700, 3.0, 190, 8)
    branch(1040, 860, 2.7, 170, 7)
    for k in range(6):
        d.line([(860, 1290+16*k), (1010, 1290+16*k)], fill=pale, width=3)
    im.transpose(Image.ROTATE_90).save(path, quality=94)
    return path


@K.model
def notebook(along=.215, deep=.158, block=.0205, board=.0034, hem=.004, flap=0., bend=40., spine=.0245,
             rgb=(.245, .300, .315), printed=False, q0=0., low=0., corner=0., loop=True, ribbon=True, strap=0.):
    """Cloth-bound notebook, its spine along x at y = 0, `along` long. The page block lies on +y; the front cover with a few pages is the hinged part 'cover': at angle 0 it lies
    open on -y, level at the spine's height, at 180 degrees it lies on the pages. Its last `hem` before y = -deep is bare, and
    a stiff `flap` may follow there, bent towards the pages by `bend` degrees. `low` is how far below level it may sink, in degrees. `strap` is the place along the spine of a buckled closing strap lying beside the book."""
    tag = ''.join(f'{int(255*v):02x}' for v in rgb)
    cloth = K.material(f'linen_{tag}', rough=.8, image=_linen(K.TEX/f'linen_{tag}.png', rgb))
    page, edge = K.material('dot_page', rough=.8, image=_dots(K.TEX/'dot_page.jpg')), K.material('page_edge', (.86, .85, .80), .85)
    wire = K.material('pen_loop', (.06, .065, .07), .5)
    x0, x1, h = 0, along, board/2
    back = _side('notebook_back',
                 [(-.0046, .0004), (-.0040, 0), (deep, 0), (deep, .0022), (-.0022, .0022), (-.0022, spine-h-.0012), (-.0046, spine-h-.0012)],
                 x0, x1, cloth)
    pages = K.box('page_block', (x0+.004, -.0020, .0021), (x1-.004, deep-.005, block), edge, .0006, 1)
    K.fit_uv(pages, (0, 0), (deep, along), (1, 0))
    K.paint(pages, page, lambda c, n: n.z > .9)
    back = K.join(back, pages)
    t = board*.6                                         # the cover alone, without its pages
    c, q, m = cos(np.radians(bend)), sin(np.radians(bend)), t*np.tan(np.radians(bend/2))
    line = [(-.0058, -h+t), (-.0058, -h),
            (-deep, -h)]+([(-deep-flap*c, -h+flap*q), (-deep-flap*c+t*q, -h+flap*q+t*c), (-deep+m, -h+t)] if flap else [(-deep, -h+t)])
    cover = _side('cover', line[::-1], x0, x1, cloth, .0004)
    if corner:
        K.boolean(cover, K.extrude('corners', K.rounded_rect((x0, -deep), (x1, .05), corner, 8), -.05, .05, cloth), 'INTERSECT')
    if printed:                                          # the picture stands upright when the closed book is turned with its spine to the left
        K.fit_uv(cover, (x0, 0), (x1, -deep), (0, 1))
        K.paint(cover, K.material('palace_print', rough=.42, image=_palace(K.TEX/'palace.jpg', rgb)), lambda c, n: n.z < -.9)
    sheet = K.box('cover_pages', (x0+.004, -deep+hem, -h+t-.0002), (x1-.004, -.0064, h), edge)
    K.fit_uv(sheet, (0, 0), (deep, along), (1, 0))
    K.paint(sheet, page, lambda c, n: n.z > .9)
    cover = K.join(cover, sheet)
    parts = [back, cover]
    if loop:
        parts.append(K.sweep('pen_loop', K.smooth([(x0-.0003, .060, .0012), (x0-.012, .054, .0014), (x0-.024, .048, .0016),
                (x0-.026, .043, .0016), (x0-.020, .042, .0014),
                (x0-.0003, .049, .0012)], 4), K.circle(.0009, 8), wire, (0, 0, 1)))
    if ribbon:
        parts.append(K.sweep('ribbon',
                             K.smooth([(x0+.092, -.0048, .0012), (x0+.093, -.022, .0007), (x0+.090, -.045, .0007)], 4),
                             K.rounded_rect((-.0005, -.0016), (.0005, .0016), .0002, 1), wire, (0, 0, 1)))
    if strap:
        band = K.sweep('strap', [(strap, deep+.0003, .0013), (strap, deep+.040, .0013), (strap-.003, deep+.078, .0013)],
                       K.rounded_rect((-.0012, -.0070), (.0012, .0070), .0004, 1), cloth, (0, 0, 1))
        buckle = K.extrude('buckle', K.rounded_rect((strap-.0105, deep+.038), (strap+.0085, deep+.056), .0015, 3), .0027,
                           .0047, K.material('buckle', (.72, .72, .70), .25, .9), .0004, 1)
        K.cut(buckle, K.box('buckle_hole', (strap-.0080, deep+.0405, .0020), (strap+.0060, deep+.0535, .0060),
                            K.material('buckle', (.72, .72, .70), .25, .9)))
        parts += [band, buckle]
    cover.location = (0, 0, spine)                       # it was drawn around the hinge
    return parts, {'cover': dict(joint='hinge', axis=[-1., 0., 0.], limits=[-np.radians(low), 3.13], q0=q0)}


@K.model
def square_fan(size=(.108, .124), thick=.026, tilt=20., rgb=(.70, .90, .50)):
    """Small square desk fan leaning back on a wire foot, front to -y."""
    green, rib = K.material('fan_green', rgb, .45), K.material('fan_rib', tuple(.93*v for v in rgb), .5)
    dark, knob = K.material('fan_dark', (.30, .40, .24), .7), K.material('fan_button', (.05, .055, .05), .4)
    w, z = size[0]/2, size[1]
    body = K.extrude('fan_body', K.rounded_rect((-w, 0), (w, z), .017, 8), 0, thick, green, .004, 3, axes='xzy')
    cx, cz, r = 0, z-w+.001, w*.80
    K.cut(body, K.move(K.revolve('well', [(r*.20, -.010), (r, -.010), (r, .0040), (r*.20, .0040)], dark, 72), (cx, 0, cz), (-90, 0, 0)))
    for k in range(36):
        a = 2*pi*k/36
        p = [(cx+q*cos(a+b), .0008, cz+q*sin(a+b)) for q, b in ((r*.185, 0), (r*.62, .07), (r*1.012, .16))]
        K.join(body, K.loft(f'rib_{k}',
                            [[(x-sin(a)*.0006*i, y, zz+cos(a)*.0006*i) for i, y in ((-1, .0005), (1, .0005), (1, .0046), (-1, .0046))] for x, _, zz in p],
                            rib))
    K.join(body, K.extrude('fan_button', K.rounded_rect((.006, .010), (.026, .021), .0052, 6), -.0010, .003, knob, .0004, 1, axes='xzy'))
    K.move(body, (0, 0, .0004), (-tilt, 0, 0))
    lean = np.radians(tilt)
    top = (thick*cos(lean)+.055*sin(lean), -thick*sin(lean)+.055*cos(lean))
    foot = K.sweep('fan_foot', K.smooth([(-.030, top[0]-.002, top[1]), (-.031, .070, .0052), (-.020, .076, .0050),
            (.020, .076, .0050), (.031, .070, .0052),
            (.030, top[0]-.002, top[1])], 5), K.circle(.0020, 8), green, (0, .3, 1))
    low = min(v.co.z for v in body.data.vertices)
    K.move(body, (0, 0, -low+.0002))
    return [body, foot]


def _rosettes(path):
    """White cloth with black ink rosettes, 400 mm wide."""
    n, g = 1536, np.random.default_rng(5)
    im = Image.new('RGB', (n, n), (222, 224, 218))
    d = ImageDraw.Draw(im)
    at = []
    for r in [118]*90+[74]*200+[40]*300:
        x, y = g.random(2)*n
        if all((x-a)**2+(y-b)**2 > (r+q+8)**2 for a, b, q in at):
            at.append((x, y, r))
    ink = (24, 26, 28)
    for x, y, r in at:
        t, m = g.random()*6, 12 if r > 50 else 8
        for k in range(m):
            a = t+2*pi*k/m
            c, s, w = cos(a), sin(a), r*.24
            d.polygon([(x+c*r*.28, y+s*r*.28), (x+c*r*.80-s*w, y+s*r*.80+c*w), (x+c*r*.98, y+s*r*.98), (x+c*r*.80+s*w, y+s*r*.80-c*w)],
                      outline=ink, width=5, fill=ink if r > 100 else None)
            if r > 100:
                d.line([(x+c*r*.36, y+s*r*.36), (x+c*r*.88, y+s*r*.88)], fill=(222, 224, 218), width=4)
        d.ellipse([x-r*.22, y-r*.22, x+r*.22, y+r*.22], outline=ink, width=6)
        d.ellipse([x-r*.08, y-r*.08, x+r*.08, y+r*.08], fill=ink)
    im.save(path, quality=94)
    return path


@K.model
def rosette_stool(r=.175, height=.46):
    """Round stool with a padded seat in black and white rosette cloth, on the floor at z = 0."""
    cloth, leg = K.material('rosette_cloth', rough=.85, image=_rosettes(K.TEX/'rosettes.jpg')), K.material('stool_leg', (.045, .048, .05), .45)
    seat = K.revolve('seat', [(0, height-.07), (r-.012, height-.07), (r-.002, height-.062), (r, height-.045),
                              (r-.004, height-.022), (r-.022, height-.007), (r*.6, height), (0, height+.002)], cloth, 72)
    K.fit_uv(seat, (-.2, -.2), (.2, .2))
    parts = [seat]
    for k in range(4):
        a = pi/4+k*pi/2
        c, s = cos(a), sin(a)
        parts.append(K.sweep(f'stool_leg_{k}', [(.115*c, .115*s, height-.0703), (.165*c, .165*s, 0)], K.circle(.011, 14), leg, (-s, c, 0)))
    return parts


@K.model
def bow_desk(x0=-.45, x1=1.15, depth=.60, bow=.10, t=.025, chest=True):
    """White desk whose far edge bows out; the near edge is y = 0. An oak-faced chest carries its left end."""
    white, oak = K.material('desk_white', (.88, .91, .90), .42), K.material('pale_oak', rough=.5, image=_oak(K.TEX/'oak.jpg'))
    steel = K.material('desk_steel', (.86, .87, .87), .4)
    n = 24
    far = [(x1+(x0-x1)*k/n, depth+bow*(1-(2*k/n-1)**2)) for k in range(n+1)]
    parts = [K.extrude('desk_top', [(x0, 0), (x1, 0)]+far, -t, 0, white, .002, 2)]
    if chest:
        parts.append(K.box_uv(K.box('chest', (x0+.02, .03, GROUND+.03), (x0+.40, depth-.02, -t-.0002), oak, .002, 2), .6))
        parts.append(K.box('plinth', (x0+.04, .05, GROUND), (x0+.38, depth-.04, GROUND+.0298), steel))
    for i, y in enumerate((.05, depth-.05)):
        parts.append(K.box(f'desk_leg_{i}', (x1-.12, y-.02, GROUND), (x1-.08, y+.02, -t-.0002), steel, .003, 2))
    return parts


@K.model
def bowed_table(half=(.57, .33), power=6., bow=.05, height=.74):
    """White meeting table with softly bowed sides and round corners on a steel frame; its origin is in the middle of the top."""
    white, steel = K.material('round_white', (.91, .92, .92), .3), K.material('desk_steel', (.86, .87, .87), .4)
    a, b = half
    ring = [((a+bow*(1-(y/b)**2))*(x/a), (b+bow*(1-(x/a)**2))*(y/b)) for x, y in K.oval(0, 0, a, b, b, power, 128)]
    parts = [K.extrude('bow_top', ring, -.022, 0, white, .003, 3)]
    for i, x in enumerate((-a+.14, a-.14)):
        parts += [K.box(f'column_{i}', (x-.03, -.03, -height+.0252), (x+.03, .03, -.0402), steel, .004, 2),
                  K.box(f'foot_{i}', (x-.035, -b+.04, -height), (x+.035, b-.04, -height+.025), steel, .006, 2),
                  K.box(f'arm_{i}', (x-.025, -b+.10, -.040), (x+.025, b-.10, -.0222), steel, .003, 2)]
    return parts


def _file_label(path, rows):
    """Printed paper label, 60 x 26 mm."""
    im = Image.new('RGB', (720, 312), (236, 238, 238))
    d = ImageDraw.Draw(im)
    for i, (text, size) in enumerate(rows):
        d.text((36, 24+i*84), text, fill=(40, 42, 46), font=ImageFont.load_default(size))
    for i in range(60):
        d.rectangle([420+i*4, 210, 421+i*4+(i*7 % 3), 290], fill=(30, 30, 32))
    im.save(path, quality=94)
    return path


def _spine_label(path):
    """Paper strip on the spine of a box file, 45 x 201 mm, its head at the top."""
    im = Image.new('RGB', (450, 2010), (214, 224, 224))
    d = ImageDraw.Draw(im)
    d.rectangle([24, 30, 426, 330], fill=(120, 160, 168))
    d.rectangle([24, 350, 426, 392], fill=(140, 150, 152))
    d.text((225, 460), 'FILE BOX', fill=(70, 80, 84), font=ImageFont.load_default(84), anchor='mm')
    d.text((225, 545), 'A4-S  55mm', fill=(90, 100, 104), font=ImageFont.load_default(50), anchor='mm')
    for i in range(48):
        d.rectangle([110+i*5, 1720, 110+i*5+(i*7 % 4), 1800], fill=(60, 66, 68))
    d.rectangle([110, 1870, 340, 1884], fill=(150, 130, 60))
    d.text((225, 1920), 'HL 5024', fill=(50, 56, 58), font=ImageFont.load_default(50), anchor='mm')
    im.save(path, quality=94)
    return path


@K.model
def file_box(size=(.245, .315, .062), rgb=(.60, .74, .80), board=.0026, over=.0025, clasp=True, eye=None, long_label=False):
    """Cardboard box file lying flat, its middle at the origin of x and y, its underside at z = 0. The spine is at -x; two boards wrap round a hollow case and stand out a little on the
    other three sides. `clasp` is the black print on the opening side, `eye` the colour of the steel-rimmed finger hole near the -y end of the spine,
    which carries a small label below the hole or a long one above it."""
    tag = ''.join(f'{int(255*v):02x}' for v in rgb)
    paper, inner = K.material(f'file_card_{tag}', rgb, .62), K.material(f'file_case_{tag}', tuple(.90*v for v in rgb), .7)
    dark = K.material('file_print', (.05, .055, .06), .5)
    x, y, z = size[0]/2, size[1]/2, size[2]
    wrap = K.extrude('file_wrap', K.rounded_rect((-x, 0), (x, z), .0016, 3), -y, y, paper, axes='xzy')
    K.cut(wrap, K.box('file_opening', (-x+board, -y-.01, board), (x+.01, y+.01, z-board), inner))
    case = K.box('file_case', (-x+board-.0003, -y+over, board-.0003), (x-over, y-over, z-board+.0003), inner, .0006, 1)
    ob = K.join(wrap, case)
    label = K.material('file_label', rough=.55, image=_file_label(K.TEX/'file_label.jpg', (('FILE BOX', 64), ('A4-S  55mm', 52))))
    if eye is None:
        plate = K.box('file_label', (-.045, .045, z-.0004), (.015, .071, z+.0003), label)
        K.fit_uv(plate, (-.045, .045), (.015, .071))
    else:                                                # a ring on the spine, its label below
        K.cut(ob, K.move(K.revolve('eye_hole', [(0, -.012), (.0120, -.012), (.0120, .004), (0, .004)], K.material(f'eye_{int(255*eye[0])}', eye, .5), 40),
                         (-x, -y+.062, z/2), (0, -90, 0)))
        K.join(ob, K.move(K.revolve('eye_ring',
                                    [(.0092, -.0030), (.0123, -.0030), (.0128, .0004), (.0128, .0010), (.0110, .0014), (.0092, .0008)],
                                    K.material('eye_steel', (.72, .73, .74), .25, .9), 40), (-x, -y+.062, z/2), (0, -90,
                                    0)))
        lo, hi = ((-y+.092, .0085), (y-.022, z-.0085)) if long_label else ((-y+.008, z/2-.014), (-y+.044, z/2+.014))
        plate = K.box('file_label', (-x-.0003, lo[0], lo[1]), (-x+.0004, hi[0], hi[1]),
                      K.material('spine_label', rough=.4, image=_spine_label(K.TEX/'spine_label.jpg')) if long_label else label)
        K.fit_uv(plate, (lo[1], lo[0]), (hi[1], hi[0]), (2, 1))
    K.join(ob, plate)
    if clasp:
        K.join(ob, K.box('file_clasp', (x-.018, y-.085, z-.0004), (x-.006, y-.055, z+.0003), dark))
    return [ob]


@K.model
def shelf_table(r=.26, height=.50, shelf=.155, drop=.28):
    """Round light-oak side table: four splayed legs and a smaller round shelf between them, its top at z = 0."""
    oak, leg = K.material('pale_oak', rough=.5, image=_oak(K.TEX/'oak.jpg')), K.material('oak_leg', (.62, .42, .22), .5)
    disc = lambda name, q, z, t: K.box_uv(K.revolve(name, [(0, z-t), (q-.003, z-t), (q, z-t+.003), (q, z-.002), (q-.002, z), (0, z)], oak, 96), .6)
    parts = [disc('table_top', r, 0, .018), disc('table_shelf', shelf, -drop, .014)]
    for k in range(4):
        a = pi/4+k*pi/2
        c, s = cos(a), sin(a)
        parts.append(K.loft(f'table_leg_{k}',
                            [[(q*c+u, q*s+v, z) for u, v in K.circle(w, 16)] for z, q, w in ((-height, r*.98, .0085), (-.0182, r*.72, .0130))],
                            leg))
        parts.append(K.sweep(f'table_arm_{k}', [((shelf-.02)*c, (shelf-.02)*s, -drop-.0222),
                ((r*.72+(r*.26)*(drop+.0222)/height)*c, (r*.72+(r*.26)*(drop+.0222)/height)*s, -drop-.0222)], K.rounded_rect((-.008, -.010),
                (.008, .010), .002, 2), leg, (0, 0, 1)))
    return parts


@K.model
def open_hutch(depth=.20, widths=(.300, .304, .235), tall=.545, shelves=(-.203, -.203, -.263)):
    """The grey oak desk and hutch of `ledge_hutch`, but with one wide open bay below the left and the middle shelf."""
    from models.furniture import ledge_hutch
    parts = ledge_hutch(depth=depth, widths=widths, tall=tall, shelves=shelves, lined=True)
    parts = [p for p in parts if p.name != 'grommet']
    post = next(p for p in parts if p.name == 'upright_1')
    K.cut(post, K.box('bay', (-.05, -.05, -tall-.05), (.05, depth+.05, shelves[0]-.0152), post.data.materials[0]))
    x0 = -.016
    parts.append(K.box_uv(K.box('back_joint', (x0+.0001, depth-.0100, -tall+.0002), (-.0001, depth-.0006, shelves[0]-.0154), post.data.materials[0]), .7))
    parts.append(K.move(K.revolve('grommet', [(0, 0), (.022, 0), (.020, .004), (0, .004)], K.material('cable_hole', (.88, .88, .86), .5), 32), (.03, depth-.0102, -tall+.095), (90, 0, 0)))
    return parts


@K.model
def red_table(size=(.90, .70), drop=.24):
    """Folding table under a red cloth that hangs over its edges; the origin is its middle, on top."""
    red, steel = K.material('red_cloth', rough=.92, image=_linen(K.TEX/'red_cloth.jpg', (.52, .055, .075))), K.material('leg_steel', (.33, .34, .35), .4, .6)
    (a, b), n = (size[0]/2, size[1]/2), 200
    base = K.subdivide(K.rounded_rect((-a, -b), (a, b), .020, 6), .02)
    ring = lambda z, out, wave=0.: [(x*(1+out/a+wave*np.sin(.9*i)*.012/a), y*(1+out/b+wave*np.sin(.9*i)*.012/b), z) for i, (x, y) in enumerate(base)]
    skirt = K.loft('cloth', [ring(-drop, .012, 1.), ring(-drop*.6, .008, .6), ring(-drop*.25, .004, .2), ring(-.006, .001), ring(-.0015, -.0006), ring(0, -.003)], red)
    parts = [K.box_uv(skirt, .16)]
    return parts+[K.box(f'leg_{i}{j}', (i*(a-.07)-.015, j*(b-.07)-.015, GROUND), (i*(a-.07)+.015, j*(b-.07)+.015, -drop-.0002), steel, .003, 2) for i in (-1, 1) for j in (-1, 1)]


@K.model
def cell_tray(size=(.177, .181, .115), strip=.057, mid=.084, short=.122, wall=.0070, floor=.006):
    """Open wooden desk box with four cells, its middle at the origin: a strip along the far (+y) side, one long cell on the left, two small ones on the right.
    `strip`, `short`: middle of the cross walls from the far side, `mid`: middle of the long wall from the left."""
    oak, edge = K.material('pale_oak', rough=.5, image=_oak(K.TEX/'oak.jpg')), K.material('tray_edge', (.74, .60, .46), .55)
    x, y, h, w = size[0]/2, size[1]/2, size[2], wall/2
    ob = K.box('tray', (-x, -y, 0), (x, y, h), oak, .0008, 2)
    cells = [((-x+wall, y-strip+w), (x-wall, y-wall)), ((-x+wall, -y+wall), (-x+mid-w, y-strip-w)), ((-x+mid+w, y-short+w), (x-wall, y-strip-w)), ((-x+mid+w, -y+wall), (x-wall, y-short-w))]
    for i, (p, q) in enumerate(cells):
        K.cut(ob, K.box(f'cell_{i}', (*p, floor), (*q, h+.02), oak))
    K.box_uv(ob, .35)
    K.paint(ob, edge, lambda c, n: n.z > .9 and c.z > h-.004)
    return [ob]


@K.model
def bell_lamp(high=.390, lean=.010, tail=.095, r=.0280, tilt=40., q0=0., cords=.150):
    """Black desk lamp: a flat drop-shaped foot with a round hole towards +x, a slim stem and a head, one long tube that widens to an obliquely cut bell. The
    head turns about a pin that the stem, `high` tall, carries just below the tube; at zero its tail points back (-x) and `tilt` degrees up, and it
    tips over backwards with a growing angle. The cord hangs in tied loops on the stem, `cords` high. The origin is under the foot of the stem."""
    black, inner, cord = K.material('visor_black', (.030, .032, .035), .42), K.material('visor_white', (.86, .86, .84), .5), K.material('cord', (.03, .03, .032), .5)
    rr, cx, tip = .052, .097, -.020                      # the foot: a circle at the front, a small round tip behind the stem
    q = np.arccos(rr/(cx-tip-.012))
    drop = [(cx+rr*cos(a), rr*sin(a)) for a in np.linspace(-(pi-q), pi-q, 60)]+[(tip+.012+.012*cos(a), .012*sin(a)) for a in np.linspace(pi-q, pi+q, 14)]
    foot = K.extrude('foot', drop, 0, .012, black, .002, 3)
    K.cut(foot, K.move(K.revolve('hole', [(0, -.01), (.043, -.01), (.043, .03), (0, .03)], black, 64), (cx+.001, 0, 0)))
    K.join(foot, K.sweep('stem', [(0, 0, .008), (lean*.5, 0, high*.5), (lean*(1-.013/high), 0, high-.013)], K.circle(.00525, 24), black, (0, 1, 0)))
    K.join(foot, K.move(K.revolve('stem_tip', [(0, -.0140), (.00525, -.0140), (.00525, -.0128), (.0024, -.0064), (0, -.0064)], black, 24), (lean, 0, high)))
    turns = []                                           # the cord: long loops beside the stem, tied at the top
    for s in np.linspace(0, 6*pi, 150):
        w = .5-.5*cos(s)
        turns.append((.0040*cos(s*.5)+.0075*sin(s)*w, .0100+.0014*s/pi+.018*w, cords-.022-.095*w-.004*s/pi))
    K.join(foot, K.sweep('cord', turns, K.circle(.0024, 8), cord, (0, 1, 0)))
    for k, z in enumerate((cords-.030, cords-.021)):
        K.join(foot, K.sweep(f'tie_{k}', [(.0095*cos(a), .0045+.0140*sin(a), z+.0012*a) for a in np.linspace(0, 1.9*pi, 30)], K.circle(.0021, 8), cord, (0, 0, 1)))

    def ring(x0, z0, x1, z1, half, inset=0.):            # a round section through its top and bottom point, the tube along +x with its middle at z = r+.0015
        cx, cz, ux, uz = (x0+x1)/2, (z0+z1)/2, (x0-x1)/2, (z0-z1)/2
        f = 1-inset/half
        return [(cx+f*ux*cos(a), f*half*sin(a), cz+f*uz*cos(a)+r+.0015) for a in np.linspace(0, 2*pi, 64, endpoint=False)]

    def bell(t, inset=0.):
        return ring(.030+.154*t, r+(.024-r)*t+.010*sin(pi*t), .030+.055*t, -r-(.082-r)*t**1.25, r+(.0715-r)*t**1.1, inset)
    tube = lambda x, d=0.: ring(x, r-d, x, -r+d, r-d)
    steps = np.linspace(0, 1, 12)
    head = K.loft('head', [tube(-tail, .0015), tube(-tail+.0015), tube(.0140), tube(.0146, .0008), tube(.0156, .0008), tube(.0162)]+[bell(t) for t in steps]+[bell(t, .0016) for t in steps[::-1]]+[tube(.020, .0016)], black)
    bulb = K.move(K.revolve('bulb', [(0, 0), (.013, 0), (.013, .030), (.020, .055), (.0215, .070), (.018, .088), (.009, .098), (0, .100)], inner, 32), (.0190, 0, r+.0015), (0, 90, 0))
    pin = K.move(K.revolve('pin', [(0, -.010), (.0040, -.010), (.0045, -.0095), (.0045, .0095), (.0040, .010), (0, .010)], black, 24), (0, 0, 0), (90, 0, 0))
    for y in (-.0085, .0085):                            # two ears hold the pin under the tube
        K.join(pin, K.box(f'ear_{y}', (-.0040, y-.0014, 0), (.0040, y+.0014, .0050), black, .0004, 1))
    for ob in (bulb, pin):
        K.join(head, ob)
    head.data.transform(__import__('mathutils').Matrix.Rotation(np.radians(tilt), 4, 'Y'))
    head.location = (lean, 0, high)
    return [foot, head], {'head': dict(joint='hinge', axis=[0, -1, 0], limits=[-.3, 2.6], q0=q0)}


@K.model
def trough_case(size=(.145, .046, .030), wall=.0016, crown=.0080, q0=0.):
    """White leatherette case for glasses: a trough along x with round-headed ends and a curved lid hinged along the top of its back (+y). The origin is on the table under the
    middle of its front; at zero the lid is shut."""
    skin, felt = K.material('case_white', (.85, .85, .80), .5), K.material('case_felt', (.55, .57, .56), .9)
    (l, d, h), r = size, .010
    arc = lambda x, z, a0, a1, rr: [(x+rr*cos(a), z+rr*sin(a)) for a in np.linspace(a0, a1, 7)]
    trough = lambda t: [(t, h), *arc(r, r, pi, 1.5*pi, r-t), *arc(d-r, r, 1.5*pi, 2*pi, r-t), (d-t, h)]
    base = K.extrude('case', trough(0), -l/2, l/2, skin, axes='yzx')
    K.cut(base, K.extrude('inside', [(wall, h+.01), *trough(wall)[1:-1], (d-wall, h+.01)], -l/2+wall, l/2-wall, felt, axes='yzx'))
    s = np.linspace(0, 1, 21)
    for e in (-1, 1):                                    # the ends reach up under the lid
        head = [(.0030+(d-.0060)*u, h-.0010+.0010+(crown-.0022)*4*u*(1-u)) for u in s]
        a, b = sorted((e*(l/2-.0002), e*(l/2-wall+.0002)))
        K.join(base, K.extrude(f'end_{e}', [(.0030, h-.004), (d-.0030, h-.004)]+head[::-1], a, b, skin, axes='yzx'))
    pin = (d+.0008, h+.0012)
    out = [(-(d+.0010)*u, wall+crown*4*u*(1-u)) for u in s]
    lid = K.extrude('lid', [(y, z) for y, z in out[::-1]]+[(y, z-wall) for y, z in out], -l/2+.0002, l/2-.0002, skin, axes='yzx')
    lid.location = (0, *pin)
    return [base, lid], {'lid': dict(joint='hinge', axis=[-1, 0, 0], limits=[0, 2.82], q0=q0)}
