"""Boxes, folders and toy blocks."""
from math import radians

import numpy as np

from models import kit as K
from models.kit import TEX, model


def _label(path):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (360, 96), (206, 208, 196))
    p = ImageDraw.Draw(im)
    p.rectangle([4, 4, 355, 91], outline=(96, 98, 92), width=4)
    for k in range(9):
        p.rectangle([22+36*k, 26, 44+36*k, 68], outline=(80, 82, 78), width=5)
        p.line([24+36*k, 47, 42+36*k, 47], fill=(80, 82, 78), width=4)
    im.save(path)
    return path


@model
def cream_box_file(length=.325, deep=.2675, height=.070, board=.0018, q0=90.):
    """Cream plastic box file that opens like a book. Origin on the crease between bottom and spine, z = 0 the table; the case lies on +x, `length` along y. The moving part 'cover' is the spine
    and the cover in one piece, at a right angle: at 0 degrees the file is shut, at 90 the spine lies flat on the table and the cover stands upright behind it. The case has a wide flat rim round
    a well with a stack of paper; the spine has a round finger hole."""
    cream, inner = K.material('file_cream', (.90, .905, .80), .5), K.material('file_cream_in', (.88, .885, .74), .6)
    paper = K.material('file_paper', (.90, .91, .93), .8)
    y, b, c = length/2, board, .0027                     # c: height of the crease
    case = K.box('case', (.0030, -y+.004, .0004), (deep-.016, y-.004, height-b-.0012), cream, .0012, 2)
    well = K.extrude('well', K.rounded_rect((.031, -y+.038), (.198, y-.034), .008, 6), .014, height+.01, inner)
    K.cut(case, well)
    sheets = K.box('sheets', (.040, -y+.050, .0135), (.186, y-.046, .0260), paper, .0005, 1)
    case = K.join(case, sheets)
    spine = K.box('spine', (-b, -y, .0002), (-.0002, y, height-c), cream, .0006, 1)
    top = K.box('top', (-b, -y, height-c-b), (deep-b, y, height-c), cream, .0006, 1)
    cover = K.join(spine, top)
    K.cut(cover, K.move(K.revolve('hole', [(0, -.012), (.0110, -.012), (.0110, .012), (0, .012)], K.material('file_hole', (.70, .71, .62), .5), 40), (0, -y+.092, height/2-c), (0, 90, 0)))
    plate = K.box('label', (deep-.030, -.018, height-c-.0004), (deep-.018, .024, height-c+.0002), K.material('file_tag', rough=.5, image=_label(TEX/'file_tag.png')))
    K.fit_uv(plate, (-.018, deep-.030), (.024, deep-.018), (1, 0))
    cover = K.join(cover, plate)
    cover.name = 'cover'
    cover.location = (0, 0, c)
    return [case, cover], {'cover': dict(joint='hinge', axis=[0., -1., 0.], limits=[0., radians(90)], q0=radians(q0))}
