"""The drawing table. Dimensions estimated from the wrist video."""
from math import cos, sin, pi

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from models import kit as K
from models.room import shell


def printed(name, pic, rough, grain=1.2):
    a = np.asarray(pic, float)
    a += np.random.default_rng(5).normal(0, grain, (*a.shape[:2], 1))
    paper = K.TEX/(name+'.png')
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(paper)
    return K.material(name, (1, 1, 1), rough, image=paper)


@K.model
def paper_crayon(colour):
    # Paper ends just short of the wax shoulder. Axial texture coordinates are in mm.
    paper, wax, ink = {
        'lime': ('#cece61', '#a1b328', '#27251e'),
        'leaf': ('#d6cf69', '#a7a122', '#28201c'),
        'blue': ('#438fbf', '#1c3668', '#11213c'),
        'aqua': ('#91c7d4', '#305985', '#1b3045'),
        'yellow': ('#f2d459', '#ecaf23', '#45291e'),
        'pink': ('#ec7371', '#be4254', '#4b2430'),
    }[colour]
    length = 85 if colour in ('leaf', 'lime') else 79
    pic = Image.new('RGB', (length*10, 352), wax)
    draw = ImageDraw.Draw(pic)
    draw.rectangle((35, 0, (length-14)*10, 351), paper)
    for x in (58, (length-22)*10):
        for dx, w in [(0, 12), (24, 21)]:
            draw.rectangle((x+dx, 0, x+dx+w, 351), ink)
    for y in (88, 264):
        draw.ellipse((163, y-47, 532, y+47), ink)
        draw.ellipse((171, y-42, 524, y+42), outline=paper, width=2)
        draw.text((346, y), 'COLOUR', paper, ImageFont.load_default(59), anchor='mm', stroke_width=1)
        draw.text((350, y+64), 'W A X     C R A Y O N', ink, ImageFont.load_default(21), anchor='mm')
    # A curling paper overlap and flecks of wax on the rubbed ends.
    edge = (length-14)*10
    dust = ImageDraw.Draw(pic, 'RGBA')
    dust.line([(35, 176), (223, 178), (edge, 175)], (49, 34, 11, 110), 5)
    dust.line([(35, 173), (223, 175), (edge, 172)], (255, 246, 213, 150), 3)
    for x in (35, edge):
        dust.line((x, 0, x, 351), (68, 38, 9, 88), 5)
        dust.line((x+2, 0, x+2, 351), (255, 250, 218, 122), 3)
    rng = np.random.default_rng(11)
    for _ in range(330):
        x, y = rng.integers(0, 145), rng.integers(352)
        x = length*10-x if x > 36 else x
        dust.line((x, y, x+rng.integers(1, 12), y+2), (255, 237, 191, 66), 2)
    mat = printed('wrap_'+colour, pic, .68, 3)
    r, l = .0055, length*.001
    profile = [(0, 0), (r, 0), (r, .006), (r, .009), (r, .030), (r, .055),
               (r, l-.021), (r, l-.018), (r, l-.012), (.0032, l-.003),
               (.00235, l-.001), (.0015, l-.0002), (.0008, l), (0, l)]
    ob = K.revolve('crayon', profile, mat, 20)
    phase = dict(leaf=.05, yellow=.16, pink=.46).get(colour, .27)
    for loop, data in zip(ob.data.loops, ob.data.uv_layers.active.data):
        z = ob.data.vertices[loop.vertex_index].co.z
        data.uv = np.clip(z/l, .012, .988), phase-data.uv[0]
    return [K.move(ob, (-l/2, 0, r), (0, 90, 0))]


def grain(name, base, rough):
    rng = np.random.default_rng(23)
    a = rng.normal(size=(512, 1024))
    values = np.zeros_like(a)
    for scale, level in [(1, 5), (9, 8), (26, 11)]:
        layer = gaussian_filter(a, (scale, 50), mode='wrap')
        values += level*layer/layer.std()
    pic = Image.fromarray(np.clip(base+values[..., None], 0, 255).astype(np.uint8))
    return printed(name, pic, rough)


@K.model
def drawing_desk():
    rng = np.random.default_rng(39)
    # Fine continuous variations in paint thickness along the brush direction.
    noise = rng.normal(size=(1536, 1536))
    stroke = gaussian_filter(noise, (.48, 95), mode='wrap')
    stroke *= 5/stroke.std()
    pic = Image.fromarray(np.clip([237, 231, 216]+stroke[..., None], 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(pic)
    for _ in range(26):
        x, y = rng.integers(1536, size=2)
        for _ in range(4):
            x, y = x+rng.integers(-12, 12), y+rng.integers(-5, 5)
            draw.line((x, y, x+rng.integers(3, 16), y+rng.integers(-2, 3)), '#998368', 2)
    paint = printed('ivory paint', pic, .115)
    pine = grain('pine edge', (212, 166, 113), .48)
    parts = [K.slab('desk', (-.6, -.08, -.044), (.62, .70, -.00024), paint, .63, .003),
             K.slab('edging', (-.6, .232, -.00024), (.62, .275, .007), pine, .52, .002)]
    # Two overlapping sheets on the sill. The upper writing surface is at z=0.
    paper = K.material('scrap', (.94, .933, .902), .83)
    parts.append(K.move(K.box('bottom page', (-.14, -.104, -.00024), (.14, .104, -.00012), paper),
                        (.015, .404, 0), (0, 0, -6)))
    sheet = Image.new('RGB', (1200, 960), '#f7f7f5')
    d = ImageDraw.Draw(sheet)
    d.line([(121, 339), (294, 365), (354, 382), (374, 393), (379, 424)], '#bfc8ce', 3)
    d.line([(118, 701), (145, 697), (153, 698)], '#c8c4bf', 2)
    page = K.box('drawing page', (-.117, .294, -.00012), (.16, .515, 0), printed('drawing paper', sheet, .85))
    parts.append(K.fit_uv(page, (-.117, .294), (.16, .515)))
    return parts


@K.model
def drawing_room():
    wall = K.material('plaster', (.565, .515, .46), .85)
    parts = shell(-1.5, 1.7, -1.4, 1.8, -.74, 1.9, wall, K.material('oak', (.36, .32, .29)))
    sky = K.material('skylight', (.91, .94, 1.), emit=35)
    fill = K.material('warm panel', (1., .81, .59), emit=5.6)
    pane = K.material('window', (.94, .97, 1.), emit=1.3)
    parts += [K.box('sky', (-1.426, -.44, 1.81), (-1.26, .90, 1.89), sky),
              K.box('sky2', (-1.185, -.44, 1.81), (-1.01, .90, 1.89), sky),
              K.box('fill', (.69, -.51, 1.48), (1.33, .10, 1.54), fill)]
    for i in range(3):
        y = -.27+i*.54
        parts.append(K.box(f'pane{i}', (-1.5, y, .05), (-1.47, y+.35, 1.47), pane))
    return parts


@K.model
def orchard_spinner():
    # Printed sectors with fruit, a pivot and a moulded pointer.
    pic = Image.new('RGB', (768, 768), '#ca5522')
    d = ImageDraw.Draw(pic)
    for i, colour in enumerate(['#3f9ba7', '#e1ad42', '#74323c', '#4c96ab', '#e49c2b', '#c93d29']):
        d.pieslice((22, 22, 746, 746), i*60+2, i*60+58, fill=colour)
        a = (i+.5)*pi/3
        x, y = 384+248*cos(a), 384+248*sin(a)
        d.ellipse((x-57, y-34, x+57, y+70), '#692e24')
        d.ellipse((x-54, y-33, x+54, y+62), '#e86725')
        d.ellipse((x-36, y-18, x-14, y+4), '#ffce78')
        d.ellipse((x-4, y-69, x+48, y-28), '#286647')
        d.line((x, y-23, x-14, y-70), '#562519', 10)
    d.ellipse((282, 282, 486, 486), '#772d20')
    plate = K.disc('wheel', .082, 0, .004, printed('orchard', pic, .48), 64, bevel=.00045, segments=1)
    K.fit_uv(plate, (-.082, -.082), (.082, .082))
    red = K.material('pointer red', (.86, .235, .06), .28)
    arrow = [(-70, 0), (-38, -20), (-38, -9), (39, -9), (54, -18), (48, 0),
             (54, 18), (39, 9), (-38, 9), (-38, 20)]
    hand = K.extrude('arrow', K.mm(arrow), 0, .004, red, .0008, 2)
    hub = K.disc('rivet', .008, .004, .011, K.material('orange hub', (.68, .19, .04), .33), 20)
    return [plate, hub, hand], dict(arrow=K.hinged(hand, (0, 0, .005), (-100., 100.), damping=.00012, friction=.0003))


@K.model
def beech_half_round():
    mat = grain('maple', (206, 166, 111), .54)
    outline = [(.033*cos(t), .033*sin(t)) for t in np.linspace(0, pi, 25)]
    return [K.box_uv(K.extrude('arch', outline, 0, .024, mat, .001, 2), .15)]


@K.model
def beech_steps():
    mat = grain('cherry', (171, 113, 61), .42)
    outline = [(0, 0), (24, 0), (24, 72), (0, 72), (0, 48), (16, 48), (0, 32), (16, 32), (0, 16)]
    return [K.box_uv(K.extrude('steps', K.mm(outline), 0, .025, mat, .0007, 2), .14)]


@K.model
def fox_book():
    # Original cover, with a sleeping fox under a low sun.
    pic = Image.new('RGB', (768, 960), '#fff5db')
    d = ImageDraw.Draw(pic)
    d.text((384, 104), 'Little Fox', '#382d2a', ImageFont.load_default(114), anchor='mm')
    d.text((384, 193), 'A  W O O D L A N D  T A L E', '#684938', ImageFont.load_default(29), anchor='mm')
    d.ellipse((94, 266, 674, 846), '#efad37')
    d.ellipse((139, 374, 629, 855), '#e86c2b')
    d.ellipse((30, 567, 734, 891), '#274844')
    d.ellipse((224, 535, 615, 817), '#97361b')
    d.ellipse((203, 644, 573, 813), '#db5822')
    d.polygon([(135, 409), (263, 495), (421, 416), (390, 625), (283, 708), (161, 626)], '#cc4b1b')
    d.polygon([(146, 593), (280, 654), (409, 591), (284, 720)], '#ffdd9e')
    d.ellipse((262, 685, 302, 718), '#281d1c')
    for x in (215, 343):
        d.arc((x-24, 544, x+24, 588), 12, 168, '#321f20', 7)
    cream = K.material('linen', (.885, .80, .64), .54)
    cover = K.box('cover', (-.09, -.112, .016), (.09, .112, .0185), cream, .0008, 2)
    K.paint(cover, printed('fox', pic, .46), lambda c, n: n.z > .9)
    K.fit_uv(cover, (-.09, -.112), (.09, .112))
    return [cover, K.box('back', (-.09, -.112, 0), (.09, .112, .0025), cream, .0007, 2),
            K.box('pages', (-.088, -.11, .0025), (.087, .11, .016), K.material('pages', (.95, .92, .81), .8)),
            K.box('spine', (-.091, -.112, .0025), (-.088, .112, .016), cream, .001, 2)]
