"""Things of what is stacked in DROID's recordings. The four painted cubes and the kitchen with the maple table (WEIRD 5a211037, 12 December 2023), plain wooden blocks (RAIL d027f2ae, 20 June 2023).
Sizes were read from both room cameras and the jaws' recorded gap."""
from math import cos, pi, sin

import numpy as np

from models import kit as K


@K.model
def painted_cube(size=.050, rgb=(.05, .45, .33), name='cube', step=.005):
    """Painted wooden cube standing at z = 0, edges broken by .8 mm, points every 5 mm on its sides."""
    m = K.material(f'maple_kitchen_cube_{name}', rgb, .45)
    h = size/2
    ob = K.box('cube', (-h, -h, 0), (h, h, size), m, .0008, 1)
    K.bisect(ob, (-h, -h, 0), (h, h, size), step)
    return [ob]


@K.model
def maple_cabinet_kitchen(floor=-.905):
    """Office kitchen of DROID's WEIRD recordings with a long maple table (12 December 2023): x, y are the arm's, z = 0 the table's top. The table begins at x = .176; behind it a wall with wooden cupboards,
    dark counter, dishwasher, sink, stove and fridge, left of it a white board and blue chairs, right a second table with papers."""
    from models.checkerboard_lab import _staves, _carpet
    M = K.material
    maple = M('maple_kitchen_maple', rough=.33, image=_staves(K.TEX/'maple_kitchen_maple.jpg', seed=5))
    black, steel = M('maple_kitchen_frame', (.02, .02, .022), .5), M('maple_kitchen_stainless', (.50, .50, .49), .30, .85)
    chrome = M('maple_kitchen_chrome', (.76, .77, .78), .18, .9)
    walnut, honey = M('maple_kitchen_walnut', (.51, .37, .25), .5), M('maple_kitchen_honey', (.52, .385, .23), .5)
    stone, dark = M('maple_kitchen_stone', (.085, .09, .092), .35), M('maple_kitchen_dark', (.05, .052, .056), .7)
    concrete = M('maple_kitchen_concrete', (.54, .54, .53), .9)
    white = M('maple_kitchen_wall', (.78, .78, .76), .85)
    floor_m = M('maple_kitchen_floor', rough=.8, image=_carpet(K.TEX/'maple_kitchen_floor.jpg'))
    paper = M('maple_kitchen_sheet', (.88, .88, .88), .8)
    F = floor
    parts = []

    def table(name, y0, y1):
        top = K.box(f'{name}_top', (.176, y0, -.045), (.790, y1, 0), maple, .004, 2)
        uv = K.box_uv(top, 1.).data.uv_layers['UVMap'].data
        for d in uv:
            d.uv = d.uv[1]/2.0, d.uv[0]/.63
        out = [top, K.box(f'{name}_beam_0', (.215, y0+.05, -.125), (.255, y1-.05, -.0452), black),
               K.box(f'{name}_beam_1', (.710, y0+.05, -.125), (.750, y1-.05, -.0452), black)]
        for i, y in enumerate((y0+.06, y1-.12)):
            out += [K.box(f'{name}_leg_{i}{j}', (x, y, F+.0002), (x+.06, y+.06, -.1252), black, .002, 1) for j, x in enumerate((.205, .700))]
        return out
    parts += table('table', -1.395, .331)+table('second', -3.13, -1.399)
    parts += [K.box('papers', (.30, -1.12, .0002), (.56, -.80, .016), paper, .001, 1),
              K.box('cereal', (.44, -1.86, .0002), (.52, -1.66, .24), M('maple_kitchen_cereal', (.82, .74, .50), .6)),
              K.box('red_tray', (.38, -2.35, .0002), (.62, -1.98, .03), M('maple_kitchen_red_tray', (.60, .04, .05), .4), .004, 2),
              K.box('blue_box', (.40, -2.72, .0002), (.56, -2.48, .12), M('maple_kitchen_blue_box', (.10, .12, .40), .5))]
    # the kitchen wall
    fx, wall, top = 2.715, 3.36, -.118
    parts += [K.box('wall_kitchen', (wall, -5.2, F), (wall+.08, 5.2, 2.10), concrete),
              K.box('splash', (wall-.012, -1.93, top+.0002), (wall-.0002, 1.12, .425), dark)]
    parts.append(K.box('counter', (fx-.02, -.505, top-.040), (wall-.0002, 1.12, top), stone, .003, 2))
    parts.append(K.box('counter_right', (fx-.02, -1.90, top-.040), (wall-.0002, -1.31, top), stone, .003, 2))
    parts.append(K.box('base', (fx+.022, -.503, F+.09), (wall-.0002, .415, top-.0402), honey))
    parts.append(K.box('base_right', (fx+.022, -1.88, F+.09), (wall-.0002, -1.312, top-.0402), honey))
    parts.append(K.box('plinth', (fx+.07, -1.88, F+.0002), (wall-.0002, 1.11, F+.0898), black))
    doors = [(-.500, -.047), (-.040, .412), (-1.876, -1.600), (-1.592, -1.316)]
    for i, (a, b) in enumerate(doors):
        parts.append(K.box(f'base_door_{i}', (fx, a+.003, F+.10), (fx+.0218, b-.003, top-.065), honey, .002, 1))
        y = b-.05 if i % 2 == 0 else a+.05
        parts.append(K.box(f'base_pull_{i}', (fx-.028, y-.005, top-.22), (fx-.0002, y+.005, top-.10), chrome, .003, 2))
    parts += [K.box('dishwasher', (fx, .420, F+.10), (wall-.0002, 1.03, top-.0402), steel, .004, 2),
              K.box('dishwasher_bar', (fx-.05, .46, top-.115), (fx-.0002, .99, top-.085), chrome, .008, 3)]
    parts += [K.box('sink', (fx+.09, -.40, top+.0002), (fx+.53, .24, top+.010), steel, .003, 2),
              K.box('sink_well', (fx+.13, -.35, top+.0102), (fx+.48, .19, top+.0112), M('maple_kitchen_sink_dark', (.20, .20, .20), .4, .5)),
              K.sweep('tap',
                      K.smooth([(fx+.57, -.09, top+.0002), (fx+.57, -.09, top+.18), (fx+.52, -.09, top+.24), (fx+.42, -.09, top+.22)], 5),
                      K.circle(.012, 12), chrome),
              K.box('dish_rack', (fx+.10, .30, top+.0002), (fx+.48, .72, top+.10), black, .01, 2)]
    parts += [K.move(K.revolve(f'rack_mug_{i}', [(0, 0), (.036, 0), (.040, .09), (0, .09)], white, 24), (fx+.2+.1*i, .42+.07*i, top+.1002)) for i in range(2)]
    parts += [K.move(K.revolve(f'soap_{i}', [(0, 0), (.028, 0), (.028, .12), (.010, .15), (.010, .19), (0, .19)], paper, 24),
                     (fx+.50, -.44-.07*i+.03, top+.0002)) for i in range(1)]
    # the stove
    parts += [K.box('stove', (fx-.01, -1.305, F+.02), (wall-.0002, -.510, top-.012), black, .003, 2),
              K.box('stove_top', (fx-.03, -1.303, top-.0118), (wall-.10, -.512, top+.012), steel, .004, 2),
              K.box('hob', (fx+.10, -1.27, top+.0122), (wall-.14, -.55, top+.020), black),
              K.box('oven_glass', (fx-.032, -1.28, F+.30), (fx-.0102, -.535, top-.13), M('maple_kitchen_oven', (.015, .015, .018), .15), .003, 2),
              K.box('oven_head', (fx-.034, -1.30, top-.1298), (fx-.0102, -.515, top-.012), steel, .003, 2),
              K.box('oven_bar', (fx-.075, -1.25, top-.165), (fx-.045, -.565, top-.140), chrome, .008, 3),
              K.box('oven_foot', (fx-.032, -1.30, F+.08), (fx-.0102, -.515, F+.2998), steel, .003, 2)]
    parts += [K.box(f'oven_bar_{i}', (fx-.0448, y-.012, top-.16), (fx-.0342, y+.012, top-.145), chrome) for i, y in enumerate((-1.20, -.61))]
    parts.append(K.box('oven_note', (fx-.0332, -1.06, F+.31), (fx-.0322, -.80, top-.185), paper))
    parts += [K.box('microwave', (fx+.20, -1.86, top+.0002), (wall-.02, -1.34, top+.30), steel, .006, 2),
              K.box('microwave_door', (fx+.196, -1.72, top+.03), (fx+.1998, -1.37, top+.27), black)]
    # cupboards above, the fridge
    for i in range(7):
        a = 1.115-.4467*(i+1)
        parts.append(K.box(f'upper_{i}', (3.10, a+.002, .428), (wall-.0002, a+.4447, 1.62), walnut, .002, 1))
        y = a+.04 if i % 2 == 0 else a+.405
        parts.append(K.box(f'upper_pull_{i}', (3.072, y-.005, .46), (3.0998, y+.005, .57), chrome, .003, 2))
    parts += [K.box('fridge', (2.60, -2.98, F+.02), (wall-.0002, -2.05, .86), M('maple_kitchen_fridge', (.30, .30, .30), .32, .8), .008, 2),
              K.box('fridge_split', (2.596, -2.52, F+.05), (2.5998, -2.512, .84), black),
              K.box('fridge_note', (2.594, -2.80, .48), (2.5998, -2.62, .74), paper),
              K.box('over_fridge', (2.80, -2.98, .98), (wall-.0002, -2.03, 1.62), walnut)]
    parts += [K.box('sign', (wall-.0142, -.02, .20), (wall-.0122, .20, .34), paper),
              K.box('note', (3.0975, -1.12, .66), (3.0998, -1.02, .76), M('maple_kitchen_note', (.78, .85, .35), .8))]
    # the white board, blue chairs and black stools on the left
    board = [K.box('board', (wall-.02, 1.22, .02), (wall-.0002, 4.55, 1.15), M('maple_kitchen_board', (.74, .75, .76), .3))]
    r = np.random.default_rng(3)
    for i in range(7):
        y, z, w, h = 1.35+i*.30, r.uniform(.25, .55), .22, r.uniform(.28, .36)
        board.append(K.box(f'poster_{i}', (wall-.0222, y, z), (wall-.0202, y+w, z+h),
                           M(f'maple_kitchen_poster_{i % 3}', ((.84, .85, .88), (.42, .32, .55), (.70, .74, .80))[i % 3], .7)))
    parts += board
    blue, dk = M('maple_kitchen_chair', (.055, .20, .28), .8), M('maple_kitchen_stool', (.045, .045, .055), .85)
    for i, y in enumerate((1.55, 2.45, 3.30)):
        seat = K.revolve('chair', [(0, 0), (.06, 0), (.07, .16), (.30, .20), (.36, .30), (.36, .62), (.33, .64), (.31, .60), (.30, .34), (0, .30)], blue, 36)
        parts.append(K.move(seat, (2.90, y, F+.0002)))
    parts += [K.move(K.revolve('stool', [(0, 0), (.26, 0), (.29, .03), (.29, .38), (.26, .41), (0, .41)], dk, 36),
                     (x, y, F+.0002)) for x, y in ((2.15, 1.45), (2.05, 2.15), (2.25, 2.85))]
    # an orange stool behind the arm, shelves and wall at the right end, the dark room behind
    orange = M('maple_kitchen_stool_orange', (.72, .13, .04), .5)
    parts += [K.move(K.box(f'orange_{i}', (-.018, -.018, 0), (.018, .018, .72), orange),
                     (x, y, F+.0002)) for i, (x, y) in enumerate(((.02, 1.72), (.34, 1.72), (.02, 2.04), (.34, 2.04)))]
    parts.append(K.move(K.revolve('orange_seat', [(0, .7202), (.19, .7202), (.19, .75), (0, .75)], M('maple_kitchen_seat', (.55, .30, .12), .5), 32),
                        (.18, 1.88, F+.0002)))
    parts += [K.box('wall_end', (-3.0, -5.28, F), (wall+.08, -5.2002, 2.10), white),
              K.box('shelf', (-1.2, -4.60, F+.0002), (1.55, -4.10, .95), dark),
              K.box('door_frame', (1.95, -5.2, F+.0002), (2.55, -5.16, 1.25), M('maple_kitchen_door', (.62, .66, .68), .3))]
    parts += [K.box('wall_dark', (-3.0, 5.2002, F), (wall+.08, 5.28, 2.10), dark), K.box('wall_behind', (-3.08, -5.28, F), (-3.0002, 5.28, 2.10), dark)]
    fl = K.box('floor', (-3.08, -5.28, F-.05), (wall+.08, 5.28, F-.0002), floor_m)
    parts += [K.box_uv(fl, 1.2), K.box('ceiling', (-3.08, -5.28, 2.1002), (wall+.08, 5.28, 2.15), M('maple_kitchen_ceiling', (.34, .34, .33), .9))]
    lamp = M('maple_kitchen_lamp', (.95, .98, 1.), .5, emit=12.)
    parts += [K.box(f'lamp_{i}', (x-.12, y-.6, 2.06), (x+.12, y+.6, 2.0998),
                    lamp) for i, (x, y) in enumerate(((.9, -.3), (.9, -2.6), (.2, 2.0), (2.2, .4), (2.2, -2.4)))]
    return K.cut_up(parts)


@K.model
def maple_block(kind='bar', L=.060, W=.0285, H=.0145, step=.005):
    """Plain wooden building block standing at z = 0, long side along x. bar: a flat box; arch: a box with a round gate through its foot along y; ell: a low box with a post at its +x end, all H high but the post;
    plus: an upright cross with round arms; cube."""
    from models.rail import _pale_wood
    m = K.material('maple_kitchen_beech', rough=.5, image=_pale_wood(K.TEX/'toybox_wood.jpg'))
    a, b = L/2, W/2
    if kind == 'plus':
        w = L*.145
        side = [(w, -w), *[(a-w+w*cos(t), w*sin(t)) for t in np.linspace(-pi/2, pi/2, 9)], (w, w)]
        ring = [(x*c-y*s, x*s+y*c) for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1)) for x, y in side[1:]]
        ob = K.extrude('block', ring, 0, H, m)
    elif kind == 'arch':
        r = L*.265
        line = [(-a, 0), (-r, 0), *[(-r*cos(t), r*sin(t)) for t in np.linspace(0, pi, 19)[1:-1]], (r, 0), (a, 0), (a, H), (-a, H)]
        ob = K.extrude('block', line, -b, b, m, axes='xzy')
    elif kind == 'ell':
        ob = K.extrude('block', [(-a, 0), (a, 0), (a, .029), (a-.0148, .029), (a-.0148, H), (-a, H)], -b, b, m, axes='xzy')
    else:
        ob = K.box('block', (-a, -b, 0), (a, b, H), m, .0008, 1)
    K.bisect(ob, (-a, -b, 0), (a, b, .029 if kind == 'ell' else H), step)
    return [K.box_uv(ob, .3)]


@K.model
def maple_shelf(size=(.26, .46), thick=.022):
    """Low wooden shelf between a table's legs. z = 0 is its top, the origin its corner."""
    from models.rail_box import _cherry
    ob = K.box('shelf', (0, 0, -thick), (*size, 0), K.material('cherry', rough=.38, image=_cherry(K.TEX/'cherry.jpg')), .003, 1)
    return [K.box_uv(ob, .62)]
