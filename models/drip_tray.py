"""Drip tray."""
import numpy as np

from models import kit as K
from models.kit import TEX, model
from models import textures as T


@model
def white_counter(size=(1.5, .95), top=(.86, .85, .82), ground=-.90):
    """Plain light worktop on a white cupboard, its top at z = 0, middle at the origin."""
    w, d = size
    return [K.box('worktop', (-w/2, -d/2, -.030), (w/2, d/2, 0), K.material('tray_table_top', top, .35), .003, 2),
            K.box('cupboard', (-w/2+.02, -d/2+.03, ground), (w/2-.02, d/2-.03, -.0302), K.material('tray_table_front', (.80, .80, .78), .5))]


@model
def grey_room(ground=-.90):
    """Plain room: grey floor, pale walls, lamps."""
    from models.room import ceiling, lamps
    wall, floor = K.material('tray_table_wall', (.70, .72, .74), .85), K.material('tray_table_floor', (.42, .41, .40), .6)
    x0, x1, y0, y1, h = -2.4, 2.4, -2.4, 2.4, 2.3
    parts = [K.box('floor', (x0-.2, y0-.2, ground-.1), (x1+.2, y1+.2, ground), floor), K.box('wall_0', (x0-.2, y0, ground), (x0, y1, h), wall), K.box('wall_1', (x1, y0, ground), (x1+.2, y1, h), wall),
             K.box('wall_2', (x0-.2, y0-.2, ground), (x1+.2, y0, h), wall), K.box('wall_3', (x0-.2, y1, ground), (x1+.2, y1+.2, h), wall), K.box('ceiling', (x0-.2, y0-.2, h), (x1+.2, y1+.2, h+.1), wall)]
    return parts+lamps([(-.9, -.9), (.9, -.9), (-.9, .9), (.9, .9)], h)


GRID = (.330, .122)                                      # the drip grid of a coffee machine: length, width
SHEET, SUNK = .002, .003                                 # its thickness; depth of the ledge it rests on below the tray's top
PLAY = .0015                                             # room on each side in the recess
CUP = (.122, .061, .039)                                 # the round stand for a cup: middle, radius


@model
def drip_grid(size=GRID, rim=SHEET):
    """Steel grid: a sheet with slots and a round cup stand full of holes. Origin: the front left corner, on its underside; its length along x, up +z."""
    (w, d), steel = size, K.material('tray_table_steel', (.80, .80, .79), .30, .85)
    out = K.subdivide([(x, y) for x, y in K.rounded_rect((0, 0), (w, d), .010, 5)], .010)
    grid = K.extrude('grid', out, 0, rim, steel, .0004, 1)
    cx, cy, r = CUP
    n, y0, pitch = 11, .0125, (d-.025)/10
    for j in range(n):
        y = y0+j*pitch
        half = (max(0, (r+.0035)**2-(y-cy)**2))**.5
        spans = [(.012, min(.072, cx-half-.003) if half else .072), *[(a, b) for a, b in ((max(.0, cx+half+.003), .202), (.210, .260), (.268, w-.012))]]
        if not half:
            spans[1] = (.080, .202)
        if half and spans[0][1] < .012+.012:
            spans.pop(0)
        for a, b in spans:
            if b-a > .012:
                K.cut(grid, K.extrude('slot', K.rounded_rect((a, y-.0030), (b, y+.0030), .0029, 3), -.02, .02, steel))
    for ring, m, w0, w1 in ((.0275, 12, .0085, .0110), (.0140, 7, .0070, .0085)):
        for k in range(m):
            o = K.extrude('hole', K.rounded_rect((ring-w1/2, -w0/2), (ring+w1/2, w0/2), .0025, 2), -.02, .02, steel)
            K.cut(grid, K.move(K.move(o, rot=(0, 0, 360*k/m)), (cx, cy, 0)))
    K.cut(grid, K.move(K.extrude('hole', K.circle(.0045, 12), -.02, .02, steel), (cx, cy, 0)))
    ridge = K.revolve('ridge', [(r-.0035, rim-.0005), (r-.0005, rim-.0005), (r-.0010, rim+.0008), (r-.0030, rim+.0008)], steel, 40)
    return [K.join(grid, K.move(ridge, (cx, cy, 0)))]


HOUSE = (.392, .182, .058)                               # its housing: length, width, height
AT = (.028, .018)                                        # the recess' front left corner in it
LEDGE = .0050                                            # the grid rests on a ledge this wide, all round


@model
def drip_tray(size=HOUSE, play=PLAY, rim=SUNK, deep=.030):
    """Grey housing of the drip tray with the recess for the grid: a ledge all round, the pan below it. Origin on its foot, at the front left corner."""
    w, d, h = size
    grey, pan = K.material('tray_table_grey', (.60, .61, .62), .38, .35), K.material('tray_table_pan', (.44, .45, .46), .5, .2)
    a, b = np.array(AT), np.array(AT)+np.array(GRID)+2*play
    body = K.extrude('tray', K.subdivide(K.rounded_rect((0, 0), (w, d), .012, 4), .03), 0, h, grey, .003, 2)
    K.cut(body, K.extrude('recess', K.subdivide(K.rounded_rect(tuple(a), tuple(b), .010+play, 5), .02), h-rim, h+.02, grey))
    K.cut(body, K.extrude('pan', K.subdivide(K.rounded_rect(tuple(a+LEDGE), tuple(b-LEDGE), .007, 4), .02), h-deep, h+.02, pan))
    return [body]


