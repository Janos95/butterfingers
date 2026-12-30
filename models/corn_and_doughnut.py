"""Toys on the walnut desk of DROID's RAIL lab in October and July 2023 (): red bowl, green corn cob, grapes, steel frying pan, doughnut, can of corn, orange cloth, milk carton on its side."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K
from models.kit import TEX, model


def _dense(line, step=.005):
    out = [line[0]]
    for a, b in zip(line, line[1:]):
        k = max(1, int(np.ceil(np.hypot(b[0]-a[0], b[1]-a[1])/step)))
        out += [(a[0]+(b[0]-a[0])*i/k, a[1]+(b[1]-a[1])*i/k) for i in range(1, k)]+[b]
    return out


@model
def wide_red_bowl(r=.0776, height=.0530, foot=.0430, wall=.0028):
    """Wide shiny red plastic bowl on z = 0, its rim a narrow bead."""
    red = K.material('corn_red', (.70, .035, .020), .22)
    h = height
    out = [tuple(p[:2]) for p in K.smooth([(foot, .0022, 0), (.60*r+.012, .22*h, 0), (.88*r, .55*h, 0), (.955*r, .85*h, 0), (r-.0005, h-.0026, 0)], 4)]
    inn = [tuple(p[:2]) for p in K.smooth([(r-wall, h-.0022, 0), (.955*r-wall, .85*h, 0), (.88*r-wall, .57*h, 0), (.60*r+.012-wall, .22*h+.0024, 0), (foot-.004, .0050, 0), (.020, .0042, 0)], 4)]
    return [K.revolve('bowl', [(0, .0012), (foot-.006, .0012), (foot-.004, 0), (foot-.0012, 0)]+out+[(r, h-.0010), (r-.0010, h), (r-wall+.0006, h-.0004)]+inn+[(0, .0042)], red, 72)]


def _corn_kernels(path):
    """Sixteen rows of glossy green kernels, unrolled; two rows on each side are smooth husk."""
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (1000, 1000), (0, 58, 30))
    d = ImageDraw.Draw(im)
    for i in range(16):
        smooth = abs(sin(2*pi*(i+.5)/16-.9)) > .93
        for k in range(1 if smooth else 13):
            d.rounded_rectangle([62.5*i+(0 if smooth else 9), 0 if smooth else 77*k+10-38*(i % 2), 62.5*i+(62 if smooth else 54), 1000 if smooth else 77*k+66-38*(i % 2)], 22, fill=(16, 170, 96) if smooth else (24, 196, 112))
    im.save(path)
    return path


@model
def green_corn(length=.104, r=.0208):
    """Green plastic toy corn cob lying along x, blunt at -x, narrower at +x: ten rows of kernels, two smooth strips of husk. Lies on z = 0; the gaps between kernels are painted darker."""
    skin = K.material('corn_corn_kernels', rough=.34, image=_corn_kernels(TEX/'corn_corn_kernels.png'))
    n, loops = 80, []
    for k in range(37):
        u = -1+k/18
        w = max(.13, (1-abs(u)**(3.4 if u < 0 else 2.2))**.55)*(1 if u < 0 else 1-.10*u)
        row = []
        for i in range(n):
            q = 2*pi*i/n
            kern = 0 if abs(sin(q-.9)) > .93 else .075*abs(sin(5*q))*(1-.6*(k % 2))               # kernels stand out, the husk is smooth
            s = r*w*(.930+kern)
            row.append((.5*length*u, s*cos(q), r+max(s*sin(q), -.96*r)))
        loops.append(row)
    ob = K.loft('corn', loops, skin)
    uv = (ob.data.uv_layers.new() if not ob.data.uv_layers else ob.data.uv_layers[0]).data
    for k, f in enumerate(ob.data.polygons):             # as loft makes them, ring by ring, then the two ends
        for i, l in zip(((0, 0), (1, 0), (1, 1), (0, 1)), f.loop_indices):
            uv[l].uv = ((k % n+i[0])/n, (k//n+i[1])/36) if k < 36*n else (.001, .001)
    return [ob]


@model
def corn_steel_pan(r=.0676, height=.0240, foot=.0440, wall=.0013, reach=.1370, gap=.0088, wire=.0018):
    """Small steel frying pan with sloping sides and a rolled rim on z = 0; its handle is one loop of wire along +x that ends `reach` from the middle. The rim has a point every 4 mm, where the jaws hold it."""
    steel = K.material('corn_steel', (.74, .74, .73), .20, .92)
    line = [(0, .0004), (foot-.004, .0004), (foot-.002, 0), (foot, .0008), (.5*(foot+r)-.0005, .5*height), (r-.0030, height-.0044), (r-.0006, height-.0024), (r, height-.0012), (r-.0006, height-.0002), (r-.0016, height), (r-.0026, height-.0010),
            (r-.0030-wall*.8, height-.0040), (.5*(foot+r)-.0005-wall, .5*height+.0004), (foot-wall, .0030), (foot-.004, .0021), (0, .0021)]
    pan = K.revolve('pan', _dense(line, .006), steel, 100)
    z, x0 = height-.0060, r-.0040
    side = [(x, gap, z+.0030*(x-x0)/(reach-x0)) for x in np.linspace(x0+.004, reach-gap-wire, 12)]
    end = [(reach-gap-wire+gap*sin(t), gap*cos(t), z+.0030) for t in np.linspace(0, pi, 11)[1:-1]]
    loop = K.sweep('loop', [(x0-.0006, gap, z)]+side+end+[(x, -y, q) for x, y, q in side[::-1]]+[(x0-.0006, -gap, z)], K.circle(wire, 10), steel, (0, 0, 1))
    return [K.join(pan, loop)]


@model
def doughnut(r=.0265, tube=.0110, height=.0215):
    """Brown toy doughnut with a wavy icing of dark chocolate, lying on z = 0."""
    dough, icing = K.material('corn_dough', (.50, .17, .06), .5), K.material('corn_icing', (.055, .022, .016), .28)
    m = r-tube
    ob = K.revolve('doughnut', [(m+tube*cos(a), .5*height+.5*height*np.clip(1.06*sin(a), -1, 1)) for a in np.linspace(-pi, pi, 28, endpoint=False)][::-1], dough, 64)
    K.paint(ob, icing, lambda c, n: c.z > .5*height+.0030+.0024*sin(7*np.arctan2(c.y, c.x)))
    return [ob]


def _corn_label(path):
    """Label of a can of corn, unrolled: kernels below, a dark green band with CORN and a cob above."""
    from PIL import Image, ImageDraw, ImageFont
    w, h, g = 1536, 384, np.random.default_rng(9)
    im = Image.new('RGB', (w, h), (214, 158, 14))
    d = ImageDraw.Draw(im)
    for j in range(9):
        for i in range(44):
            x, y = i*36+18*(j % 2)+g.uniform(-4, 4), 176+j*26+g.uniform(-3, 3)
            c = g.uniform(-18, 16)
            d.ellipse((x-17, y-14, x+17, y+14), fill=(int(228+c), int(182+c), int(26+.4*c)), outline=(176, 112, 8), width=2)
    d.rectangle((0, 0, w, 172), fill=(8, 62, 50))
    d.rectangle((0, 164, w, 176), fill=(20, 96, 62))
    font = ImageFont.load_default(132)
    for k in range(3):
        x = 40+k*512
        d.text((x, 86), 'CORN', fill=(196, 208, 40), font=font, anchor='lm', stroke_width=5, stroke_fill=(196, 208, 40))
        d.ellipse((x+372, 58, x+452, 116), fill=(206, 200, 36)); d.polygon([(x+440, 66), (x+474, 86), (x+440, 108)], fill=(120, 170, 40))
    im.save(path)
    return path


@model
def corn_can(r=.0318, height=.0555, rim=.0332):
    """Low toy can of corn with a grey plastic lid, on z = 0; the label is printed on it. Rings of points every 5 mm where the jaws hold it."""
    grey = K.material('corn_can_grey', (.50, .51, .52), .45)
    lid = height-.0100
    line = [(0, .0006), (r-.004, .0006), (r-.003, 0), (r-.0010, 0), (r, .0010)]+[(r, z) for z in np.linspace(.0055, lid-.0008, 9)]
    line += [(rim-.0004, lid), (rim, lid+.0008), (rim, height-.0050), (rim, height-.0008), (rim-.0008, height), (rim-.0024, height), (rim-.0032, height-.0008), (rim-.0036, height-.0040), (0, height-.0044)]
    ob = K.revolve('can', line, grey, 64)
    label = K.material('corn_can_label', rough=.45, image=_corn_label(TEX/'corn_corn_label.png'))
    K.paint(ob, label, lambda c, n: .0012 < c.z < lid-.0010 and np.hypot(c.x, c.y) > r-.0025)
    uv, slot, me = ob.data.uv_layers['UVMap'].data, len(ob.data.materials)-1, ob.data
    for p in me.polygons:
        if p.material_index == slot:
            for i in p.loop_indices:
                uv[i].uv = uv[i].uv[0], min(max((me.vertices[me.loops[i].vertex_index].co.z-.001)/(lid-.0018), .002), .998)
    return [ob]


@model
def corn_cloth(outline, mid, h=.016, seed=3, folds=4, rgb=(.86, .24, .02), pads=(), flat=1.):
    """A microfibre cloth folded on a table, one stiff lump, 3.5 mm thick at its edge times `flat`; pads: black sewn tabs as (x, y, z, length, yaw)."""
    from models.lab_tableware import Heap
    parts = [Heap(outline, mid, h, seed, folds).mesh('cloth', K.material('corn_cloth_%02x%02x%02x' % tuple(int(255*c) for c in rgb), rgb, .95))]
    for v in parts[0].data.vertices:
        v.co.z *= flat
    return parts+[K.move(K.box(f'tab_{i}', (-l/2, -.007, 0), (l/2, .007, .005), K.material('tab_black', (.03, .03, .032), .7), .002, 2), (x, y, z), (0, 0, yaw)) for i, (x, y, z, l, yaw) in enumerate(pads)]


@model
def milk_lying(w=.0440, d=.0450, h=.0760, top=.1090):
    """The toy milk carton of this lab lying on z = 0 on a side with its name, the other one up, its gable towards +x: the ridge stands upright, the jaws hold the two sides with the cow."""
    from models.hat_and_racket import hat_milk
    return [K.move(K.move(hat_milk(w=w, d=d, h=h, top=top)[0], (0, 0, 0), (0, 0, -90)), (0, 0, w/2), (0, 90, 0))]
