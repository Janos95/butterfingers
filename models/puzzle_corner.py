"""Models for Dimensions in metres."""
from math import pi

from models import kit as K
from models.kit import model


def corner_outline(play):
    """Offset each edge of the cut, including the two undercuts."""
    import numpy as np
    from math import cos, sin, radians
    p = [(-.020, -.016), (.020, -.016), (.020, .016), (.0037, .016)]
    for a in range(35, -216, -10):
        p.append((.006*cos(radians(a)), .011+.006*sin(radians(a))))
    p += [(-.0037, .016), (-.020, .016), (-.020, .0037)]
    for a in range(35, 286, 10):
        p.append((-.025+.006*cos(radians(a)), .006*sin(radians(a))))
    p.append((-.020, -.0037))
    e = np.roll(p, -1, axis=0)-p
    n = e[:, [1, 0]]*[1, -1]/np.linalg.norm(e, axis=1)[:, None]
    b = np.roll(n, 1, axis=0)+n
    return (p+play*b/(n*b).sum(axis=1)[:, None]).tolist()


def puzzle_print(ob, x=0., y=0.):
    """Original flower pattern. The orange flower crosses onto the last piece."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from PIL import Image, ImageDraw
    from math import cos, sin
    im = Image.new('RGB', (512, 512), '#9cdaea')
    draw = ImageDraw.Draw(im)
    draw.rectangle((41, 41, 471, 471), '#bce497', '#7c9379', 3)
    for u, v, r, colour in [(207, 248, 104, '#ea8dbc'), (361, 117, 44, '#ae92cf'),
                             (117, 100, 28, '#fdfdf6'), (374, 385, 31, '#f39852'), (80, 433, 19, '#fff6a2')]:
        for i in range(7):
            a, b = u+r*cos(i*2*pi/7), v+r*sin(i*2*pi/7)
            d = r*.58
            draw.ellipse((a-d, b-d, a+d, b+d), colour, '#a26178', 2)
        draw.ellipse((u-r*.6, v-r*.6, u+r*.6, v+r*.6), '#ffdc79', '#976943', 2)
    draw.rectangle((376, 413, 470, 469), '#fffdf1')
    for k in range(12):
        draw.rectangle((391+k*5, 430, 393+k*5, 451-(k%3)*3), '#625a77')
    with TemporaryDirectory() as folder:
        file = Path(folder)/'flowers.png'
        im.save(file)
        mat = K.material('flowers', (1, 1, 1), image=file)
        mat.node_tree.nodes.get('Image Texture').image.pack()
    K.paint(ob, mat, lambda c, n: n.z > .9)
    return K.fit_uv(ob, (-.096-x, -.096-y), (.096-x, .096-y))


@model
def last_piece():
    piece = K.extrude('piece', K.subdivide(corner_outline(0), .004), 0, .003, K.material('ply', (.81, .63, .39)))
    return [puzzle_print(piece, .060, -.064)]


@model
def corner_puzzle():
    ply = K.material('ply', (.81, .63, .39))
    top = K.box('puzzle', (-.096, -.096, .003), (.096, .096, .006), ply)
    K.cut(top, K.move(K.extrude('opening', corner_outline(.0003), .002, .007, ply), (.060, -.064, 0)))
    return [K.box('back', (-.096, -.096, 0), (.096, .096, .003), ply), puzzle_print(top)]


@model
def puzzle_block():
    return [K.box('block', (-.040, -.040, 0), (.040, .040, .065), K.material('wood', (.79, .64, .48)), .001)]
