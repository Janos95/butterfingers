"""Things of (standing up, turning over, fitting in, hanging)."""
from math import cos, pi, sin

import numpy as np

from models import kit as K


@K.model
def round_can(r=.0435, height=.060):
    """Low round tin with an orange paper label and a torn foil lid that stands up at one side, half full of brown nuts. Drawn as one closed piece with a sunk top."""
    label, tin = K.material('chessboard_label', (.62, .20, .02), .6), K.material('chessboard_tin', (.70, .69, .66), .35, .6)
    nuts, foil = K.material('chessboard_nuts', (.10, .035, .02), .8), K.material('chessboard_foil', (.80, .80, .78), .4)
    line = [(0, 0), (r-.003, 0), (r-.001, .001),
            (r-.001, .006)]+[(r-.001, z) for z in np.linspace(.010, height-.006, 10)]+[(r, height-.004), (r, height-.001),
            (r-.001, height), (r-.004, height), (r-.004, height-.018), (0, height-.015)]
    ob = K.revolve('can', line, tin, 48)
    K.paint(ob, label, lambda c, m: .006 < c.z < height-.0061 and np.hypot(c.x, c.y) > r-.0035)
    K.paint(ob, nuts, lambda c, m: np.hypot(c.x, c.y) < r-.0045 and c.z > height-.020)
    lid = K.move(K.box('foil', (-.024, -.0008, 0), (.024, .0008, .024), foil), (0, -r+.0045, height-.006), (14, 0, 0))
    return [K.join(ob, lid)]


@K.model
def round_tumbler(r=.0325, belly=.0455, height=.098, wall=.0022):
    """Round-bellied glass without a stem, narrower at its rim; drawn pale and solid-walled."""
    glass = K.material('chessboard_glass', (.60, .63, .63), .12)
    out = K.smooth([(.020, 0), (.030, .004), (.040, .018), (belly, .036), (.0435, .058), (.0375, .080), (r, height)], 4)
    inn = [(a-wall, max(z, .006)) for a, z in out[::-1]]
    return [K.revolve('tumbler', [(0, 0)]+out+inn[:-3]+[(0, .006)], glass, 48)]


@K.model
def dark_flat_lid(r=.048, height=.007, rgb=(.012, .10, .055)):
    """Dark green plastic lid of a food box, lying flat."""
    m = K.material('chessboard_green_lid', rgb, .5)
    return [K.revolve('lid',
                      [(0, 0), (r-.002, 0), (r, .002), (r, height-.001), (r-.001, height), (r-.005, height), (r-.006, height-.003), (0, height-.003)],
                      m, 48)]


@K.model
def chess_food_box(size=(.115, .085, .040)):
    """Empty clear plastic box for food, drawn milky."""
    a, b, h = size[0]/2, size[1]/2, size[2]
    ring = lambda d, z: [(x, y, z) for x, y in K.rounded_rect((-a+d, -b+d), (a-d, b-d), .016-.4*d, 5)]
    return [K.loft('box',
                   [ring(.008, 0), ring(.003, .014), ring(.001, h-.002), ring(0, h), ring(.0025, h), ring(.0055, .014), ring(.010, .002)],
                   K.material('chessboard_milky', (.55, .56, .56), .3))]


@K.model
def blue_spring_clip(thick=.0260, loop=.0262, wire=.0012):
    """The big blue towel clip of the peg stand's table (towel_clip) with the two loops of its steel spring, which stand out left and right of its pin and by which the jaws hold it. All one stiff piece: nothing opens it."""
    from models.motions import towel_clip
    clip = towel_clip(thick)[0]
    steel = K.material('chessboard_spring', (.70, .71, .73), .2, .9)
    for i, z in enumerate((.0065, thick-.0065)):
        ring = K.revolve(f'loop_{i}', [(loop-wire+wire*cos(2*pi*k/8), z+wire*sin(2*pi*k/8)) for k in range(8)], steel, 40)
        clip = K.join(clip, K.move(ring, (.0665, 0, 0)))
    return [clip]


def _pieces(kind):
    """Outline (r, z) of a turned chess piece in mm, from its foot up."""
    foot = lambda r, neck, top: [(0, 0), (r-.6, 0), (r, .8), (r, 5.), (r-.8, 6.2), (r-1.2, 8.5), (r-3.5, 10.5), (neck+2.2, 14), (neck, 19), (neck, top)]
    ball = lambda r, z, neck: [(r*cos(a), z+r*sin(a)) for a in np.linspace(-np.arccos(neck/r), np.arccos(neck/r), 9)]
    if kind == 'queen':
        return foot(17.6, 7.6, 28)+[(9.8, 30), (9.8, 32.5), (8.4, 34.5)]+ball(15., 52, 9.)+[(10.4, 67.5), (14., 70.5),
                    (14.4, 73), (14., 76), (14.4, 80), (14.6, 88), (14.4, 94), (13., 96), (11.2, 97), (10.6, 100.5),
                    (6.2, 102.5)]+ball(5.6, 107.4, 4.)+[(0, 113)]
    if kind == 'king':
        return foot(19, 8., 28)+[(10.6, 30), (9., 34)]+ball(16., 50, 9.6)+[(10., 66), (14., 70), (14.6, 84), (11., 88),
                    (13., 94), (8., 100), (4., 104), (5., 109), (3., 114), (0, 115)]
    if kind == 'rook':
        return foot(17, 7.2, 24)+ball(14.4, 38, 8.)+[(9.6, 52), (9.6, 62), (12.6, 64), (12.8, 77), (9., 77.2), (8.8, 73), (0, 73)]
    if kind == 'bishop':
        return foot(18, 7.4, 28)+ball(15.4, 45, 8.)+[(8.4, 60), (11., 63), (10.8, 70), (8., 78), (3.6, 87), (0, 92)]
    return foot(15, 6.4, 20)+ball(12.4, 33, 7.)+[(8., 46), (8.4, 50)]+ball(6.6, 57, 4.)+[(3., 65), (3.6, 68), (0, 71)]          # small


@K.model
def wooden_chess(kind='queen', dark=False):
    """Turned wooden chess piece, light or dark, with green felt under its foot. The holes that are carved into the ball of the real ones are only painted."""
    wood = K.material('chessboard_chess_dark', (.085, .035, .025), .30) if dark else K.material('chessboard_chess_light', (.78, .60, .33), .38)
    hole = K.material('chessboard_chess_hole', (.030, .014, .010) if dark else (.36, .23, .09), .7)
    felt = K.material('chessboard_felt', (.02, .24, .15), .9)
    ob = K.revolve('piece', [(.001*r, .001*z) for r, z in _pieces(kind)], wood, 48)
    mid = dict(queen=.052, king=.050, rook=.038, bishop=.045).get(kind, .033)

    def carved(c, m):
        a = np.degrees(np.arctan2(c.y, c.x)) % 60-30
        return abs(c.z-mid) < .0052 and abs(a) < 13 and np.hypot(c.x, c.y) > .010
    K.paint(ob, hole, carved)
    K.paint(ob, felt, lambda c, m: c.z < .0004 and m.z < -.5)
    return [ob]


@K.model
def grey_chess_board(outer=.386, field=.342, height=.0205, first=0):
    """Chess board with a mahogany rim; grey and near-black squares inside a white line. Middle of its underside at 0."""
    from PIL import Image, ImageDraw
    n, side = 1024, field+.022
    im = Image.new('RGB', (n, n), (26, 25, 28))
    d, k = ImageDraw.Draw(im), n/side
    a = k*.011
    d.rectangle([a-k*.0040, a-k*.0040, n-a+k*.0040, n-a+k*.0040], fill=(215, 218, 222))
    for i in range(8):
        for j in range(8):
            s = field*k/8
            d.rectangle([a+i*s, a+j*s, a+(i+1)*s, a+(j+1)*s], fill=(178, 184, 190) if (i+j+first) % 2 == 0 else (44, 44, 48))
    im.save(K.TEX/f'chessboard_board_{first}.png')
    top = K.material(f'chessboard_board_{first}', rough=.32, image=K.TEX/f'chessboard_board_{first}.png')
    wood = K.material('chessboard_mahogany', (.42, .11, .045), .28)
    o, i = outer/2, side/2
    line = lambda h, z: [(-h, -h, z), (h, -h, z), (h, h, z), (-h, h, z)]
    body = K.loft('board',
                  [line(o-.001, 0), line(o, .001), line(o, .009), line(o-.003, .0115), line(o-.0035, .0145), line(i+.0015, height-.0002), line(i, height)],
                  wood)
    K.paint(body, top, lambda c, m: c.z > height-.0001 and m.z > .9)
    lay = body.data.uv_layers.active or body.data.uv_layers.new(name='UVMap')
    for f in body.data.polygons:
        if f.normal.z > .9 and f.center.z > height-.0001:
            for l in f.loop_indices:
                v = body.data.vertices[body.data.loops[l].vertex_index].co
                lay.data[l].uv = (v.x/side+.5, v.y/side+.5)
    return [body]
