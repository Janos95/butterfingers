"""Mouldings and pad printing of the processor in HD-EPIC P01, Feb 3.
Dimensions in mm. Artwork drawn here. The diagrams and switch positions
are interpretations of the small marks in the recording.
"""
from math import atan2, cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K
from models.processor_and_chess import mm


def ink(name, im, rough, metal=0.):
    path = K.TEX/f'c3_{name}.png'
    im.save(path)
    return K.material(f'c3_{name}', (1, 1, 1), rough, metal, image=path)


def write(d, at, text, size, color):
    d.text(at, text, fill=color, anchor='mm', font=ImageFont.truetype('DejaVuSans-Bold.ttf', size))


def controls():
    im = Image.new('RGB', (768, 768), (18, 18, 22))
    d = ImageDraw.Draw(im)
    fg = (207, 206, 203)
    for n, a in zip('P012', (-42, 0, 42, 84)):
        x, y = sin(radians(a)), -cos(radians(a))
        write(d, (384+232*x, 384+232*y), n, 35, fg)
        d.line([(384+r*x, 384+r*y) for r in (199, 207)], fg, 5)
    d.arc((171, 171, 597, 597), -124, -98, fg, 2)
    d.arc((171, 171, 597, 597), -82, -56, fg, 2)
    d.arc((171, 171, 597, 597), -40, -14, fg, 2)
    write(d, (384, 617), 'FOOD PROCESSOR', 29, fg)
    return ink('control', im, .203)


def spun():
    """Fine concentric tool marks, with the faint lobes of the spun finish."""
    y, x = np.mgrid[-256:256, -256:256]
    r, a = np.hypot(x, y), np.arctan2(y, x)
    rng = np.random.default_rng(21)
    v = (162+13*np.cos(2*a-1.9)+30*np.cos(4*a-2.7)+7*np.sin(r*3.6)
         +rng.normal(0, 6, 400)[r.astype(int)]+rng.normal(0, 2, r.shape))
    im = Image.fromarray(np.uint8(np.clip(v[:, :, None]+[3, 2, 3], 0, 255)))
    ImageDraw.Draw(im).rounded_rectangle((249, 19, 263, 64), 4, fill=(27, 25, 28))
    return ink('spin', im, .31, .75)


def motor():
    case = K.material('c3_case', (.071, .071, .087), .20)
    seam = K.material('c3_seam', (.025, .023, .031), .46)
    boot = K.material('c3_skirt', (.096, .092, .102), .39)
    silver = K.material('c3_bead', (.68, .67, .66), .24, .82)
    # Keep the original shoulder and all the way across the deck.
    section = [(90, 5, 4), (92.3, 5, 6), (92.9, 5, 7.7), (93, 5, 13), (92.6, 5, 13.6),
               (91.8, 5, 13.9), (91.8, 5, 14.6), (92.5, 5, 14.8), (92.95, 5, 15.6),
               (92.5, 5, 40), (91.5, 4.6, 80), (90.5, 3.8, 112), (90, 3., 128),
               (89, 2.4, 138), (87.5, 2.1, 143), (85, 2., 145.)]
    body = K.loft('block', [[(x, y, z/1e3) for x, y in K.oval(0, 0, r/1e3, r/1e3, r/1e3, p, 72)]
                            for r, p, z in section], case)
    K.paint(body, boot, lambda c, n: c.z < .0136)
    K.paint(body, seam, lambda c, n: .0136 <= c.z < .0148)
    K.paint(body, controls(), lambda c, n: c.y < -.083 and abs(c.x) < .050 and .015 < c.z < .11)
    K.fit_uv(body, (-.054, .002), (.054, .110), axes=(0, 2))

    def dial(name, section, mat):
        ob = K.revolve(name, mm(section), mat, 64 if name == 'socket' else 128)
        if name == 'knob':
            K.fit_uv(ob, (-.022, -.022), (.022, .022))
        return K.move(ob, (0, -.0915, .056), (90, 0, 0))

    return [body, dial('bezel', [(19, -2), (25, -2), (25, 1.4), (24.4, 2.4), (23.3, 2.8),
                                  (22.9, 2.5), (22.9, 1.7), (19, 1.7)], boot),
            dial('socket', [(0, 0), (22.8, 0), (22.8, 1.6), (0, 1.6)], seam),
            dial('grip', [(0, 1.5), (21, 1.5), (22.1, 3), (22, 12.6), (21.7, 13.4),
                          (21.1, 14), (20, 14), (20, 13.5), (0, 13.5)], case),
            dial('bead', [(20.3, 13.6), (21, 13.6), (20.8, 14.2), (20.3, 14.4)], silver),
            dial('knob', [(0, 13.4), (20.3, 13.4), (20.3, 14.35), (20, 14.5), (0, 14.5)], spun())]


def lid_print(lid):
    """Two little perspective drawings of the bowl and lid, with turn arrows.
    Print directly on an existing sector of the lid, opposite the feed tube.
    """
    im = Image.new('RGB', (832, 384), (210, 210, 200))
    d = ImageDraw.Draw(im)
    grey, red = (46, 46, 47), (137, 39, 26)
    for i, x in enumerate((158, 674)):
        def oval(y, w, h):
            d.ellipse((x-w, y-h, x+w, y+h), outline=grey, width=6)
        oval(266, 86, 34)
        oval(175, 96, 32)
        for sign in (-1, 1):
            d.line((x+sign*86, 267, x+sign*96, 175), grey, 6)
        d.arc((x+70, 180, x+126, 255), -90, 90, grey, 6)
        if i:
            oval(159, 97, 30)
            d.rounded_rectangle((x+10, 62, x+63, 159), 12, outline=grey, width=6)
        else:
            oval(110, 98, 28)
            d.line((x, 42, x, 81), red, 9)
            d.polygon([(x-16, 72), (x+16, 72), (x, 95)], red)
        d.arc((x-72, 252, x+74, 325), 20, 158, red, 8)
        d.polygon([(x-75, 293), (x-36, 300), (x-62, 321)], red)
    write(d, (416, 168), 'TWIST', 48, grey)
    write(d, (416, 224), 'TO LOCK', 39, grey)
    K.paint(lid, ink('instructions', im, .44),
            lambda c, n: n.z > .99 and abs(c.z-.0028) < 1e-6 and
            .03 < c.length < .06 and abs(atan2(c.y, -c.x)) < pi/4)
    uv = lid.data.uv_layers.active.data
    for f in lid.data.polygons:
        if f.material_index:
            for i in f.loop_indices:
                p = lid.data.vertices[lid.data.loops[i].vertex_index].co
                uv[i].uv = .5+atan2(p.y, -p.x)*2/pi, (p.xy.length-.030)/.030


def coupling(ob, center=0.):
    """The hard moulded rim catches more light than the satin recess."""
    satin = K.material('c3_inset', (.095, .09, .11), .37)
    K.paint(ob, satin, lambda p, n: (p.x-center)*n.x+p.y*n.y < -.002 or n.z < -.8)


def bowl_edges(ob):
    rim = K.material('c3_lip', (.81, .86, .92), .08, clear=.82)
    K.paint(ob, rim, lambda p, n: p.z > .112 or (p.z < .016 and p.xy.length > .078))


def lid_edges(ob):
    lip = K.material('c3_smoke', (.68, .73, .81), .09, clear=.76)
    K.paint(ob, lip, lambda p, n: p.xy.length > .084 or p.z < -.018)


def brushed_blades(low, high):
    """Both blanks are cut from one sheet. Leave the original outline and
    mark the narrower ground edge along the convex side in the steel finish.
    """
    rng = np.random.default_rng(789)
    y, x = np.mgrid[:768, :768]
    grain = rng.normal(0, 5, (768, 1))+rng.normal(0, 3, x.shape)
    tone = 190+grain+15*np.cos(x/101+y/36)
    im = Image.fromarray(np.uint8(np.clip(tone[..., None]+[0, 2, 7], 0, 255)))
    d = ImageDraw.Draw(im)
    for blade in (low, high):
        # The two long curves share a narrow flat at the tip.
        edge = [(384+5010*v.co.x, 384-5010*v.co.y) for v in list(blade.data.vertices)[:28]]
        d.line(edge, fill=(245, 243, 238), width=17, joint='curve')
        a, b = edge[5]
        a, b = 384+.85*(a-384), 384+.85*(b-384)
        d.ellipse((a-5, b-5, a+5, b+5), fill=(84, 83, 87))
        d.ellipse((a-3, b-3, a+3, b+3), fill=(148, 147, 149))
    steel = ink('blade_face', im.resize((512, 512), Image.Resampling.LANCZOS), .32, .79)
    for blade in (low, high):
        blade.data.materials[0] = steel
        K.fit_uv(blade, (-.07665, -.07665), (.07665, .07665))


def drive_surface(step):
    """Scuff rings in the moulding where the bowl twists into place."""
    rng = np.random.default_rng(691)
    im = Image.new('RGB', (512, 512), (20, 20, 24))
    d = ImageDraw.Draw(im)
    for j in range(150):
        a, r, v = rng.uniform(0, 360), rng.integers(76, 257), int(rng.integers(12, 36))
        d.arc((256-r, 256-r, 256+r, 256+r), a, a+rng.uniform(3, 73), (v, v, v+5))
    for radius in (65, 70, 227, 230):
        d.ellipse((256-radius, 256-radius, 256+radius, 256+radius), outline=(46, 45, 52), width=2)
    K.paint(step, ink('seat', im, .235), lambda c, n: n.z > .98)
    K.fit_uv(step, (-.056, -.056), (.056, .056))


def refine_bowl(ob):
    """Split the outer side only, between the foot and the moulded lip.
    Ease each chord midpoint three quarters of the way to the true circle.
    """
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    edges = [e for e in bm.edges if e.verts[0].co.z == e.verts[1].co.z and
             all(.010 < v.co.z < .100 and v.co.xy.length > .0815+v.co.z*.047 for v in e.verts)]
    split = bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True)
    scale = 1+.75*(1/cos(pi/96)-1)
    for v in split['geom_split']:
        if isinstance(v, bmesh.types.BMVert):
            v.co.x *= scale
            v.co.y *= scale
    bm.to_mesh(ob.data)
    bm.free()
