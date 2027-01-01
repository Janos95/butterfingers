"""Things of drawers and doors in several steps (DROID): the PennPAL kitchen with its drawer as it stood on 24 October 2023, tumblers, paper plates."""
from math import cos, pi, sin

import numpy as np

from models import kit as K
from models.kitchen_robot_stand import _strips
from models.sink_basket import _sink_basket_oak, _pull, sink_basket_kitchen


def _slab(name, lo, hi, mat, near, step=.0048, r=.0015):
    a, b = near
    ys = [lo[1], *np.linspace(a, b, round((b-a)/step)+1), hi[1]]
    line = K.subdivide([(x, z) for x, z in K.rounded_rect((lo[0], lo[2]), (hi[0], hi[2]), r, 2)], step)
    return K.loft(name, [[(x, y, z) for x, z in line] for y in ys], mat)


@K.model
def plates_kitchen(low=.009, floor=-.162, thick=.018, plates=None):
    """sink_basket_kitchen with the drawer (`drawer`, 0 shut) as measured on 24 October 2023: it hangs `low` lower under the counter, which stands out only 3 mm, its bottom inside lies at `floor`, the handle stands 26 mm off the front.
    The walls of the drawer are 13 mm thick, as in the pictures, its front is `thick`. x points to the wall, z = 0 is the counter's top.
    plates=(x, y): the two paper plates of paper_plate_pair lie there on the drawer's bottom and are one piece with it."""
    parts, joints = sink_basket_kitchen()
    parts[-1].name = 'drawer_old'
    parts = parts[:-1]
    # The counter ends 3 mm before the drawer's front, not 24 as in sink_basket_kitchen: fitted to its edge in both room cameras, and the wrist camera sees the whole upper side of the front from above.
    old, front, back, left, right = next(p for p in parts if p.name == 'counter'), .641, 1.262, 1.50, -1.985
    stone = old.data.materials[0]
    top = K.extrude('counter_',
                    [(front, right), (back, right), (back, left), (front, left), *((front, y) for y in np.linspace(-.06, -.52, 116))],
                    -.028, 0, stone, .003, 2)
    K.cut(top, K.extrude('hole_', K.rounded_rect((.770, .74), (1.060, 1.12), .045, 8), -.1, .1, stone))
    K.box_uv(top, .35)
    parts[parts.index(old)] = top
    old.name, top.name = 'counter_old', 'counter'
    for p in parts:
        if p.name in ('door_a', 'door_a_pull', 'shelf_a'):
            K.move(p, (0, 0, -low))
    oak = K.material('sink_basket_oak', rough=.5, image=_sink_basket_oak(K.TEX/'sink_basket_oak.jpg'))
    white, chrome = K.material('sink_basket_white', (.88, .88, .86), .45), K.material('sink_basket_chrome', (.72, .72, .72), .25, .9)
    face, y0, y1 = .644, -.516, -.068
    d = [K.box_uv(_slab('drawer', (face, y0, -.187-low), (face+thick, y1, -.034-low), oak, (-.42, -.18)), .7)]
    bx0, bx1, by0, by1, bz0, bz1 = face+thick-.001, face+.500, y0+.018, y1-.018, -.179-low, -.060-low
    ring = lambda q, z: [(bx0+q, by0+q, z), (bx1-q, by0+q, z), (bx1-q, by1-q, z), (bx0+q, by1-q, z)]
    d.append(K.loft('drawer_box', [ring(0, bz0), ring(0, bz1), ring(.013, bz1), ring(.013, floor)], white))
    d += [K.box(f'runner_{i}', (bx0+.01, y, -.171-low), (bx1-.01, y+.0085, -.143-low), chrome) for i, y in enumerate((by0-.0080, by1-.0005))]
    d.append(_pull('drawer_pull', ((face+.004, -.3415, -.108-low), (face+.004, -.2415, -.108-low)), (-.030, 0, 0), chrome))
    drawer = d[0]
    for o in d[1:]:
        drawer = K.join(drawer, o)
    if plates:
        drawer = K.join(drawer, K.move(paper_plate_pair()[0], (*plates, floor+.0003)))
    drawer.name = 'drawer'
    return parts+[drawer], joints


@K.model
def paper_plate_pair(r=.0915):
    """Two white paper plates, one on the other, the upper one a little to one side. One piece."""
    m = K.material('plates_plate', (.88, .88, .85), .6)
    prof = lambda s: [(0, 0), (.062*s, 0), (r*s*.90, .0125), (r*s, .0140), (r*s, .0156), (r*s*.90, .0145), (.062*s, .0030), (0, .0030)]
    a = K.revolve('paper_plate_pair', prof(1.), m, 64)
    b = K.move(K.revolve('plates_plate_2', prof(1.), m, 64), (.005, .006, .0060))
    return [K.join(a, b)]


@K.model
def plates_bench(floor=-.90):
    """The workbench of AUTOLab+9aed6d7a, November 2023: wooden top on dark steel drawers, its second drawer (`drawer`, 0 shut) full of black prints and paper, which are one piece with it.
    x points into the cabinet, y to the left, z = 0 is the top; the origin is the front edge over the seam on the right of that drawer. Fronts, handles, walls and what lies in the drawer
    are measured in both room cameras. Its walls are 12 mm thick."""
    wood = K.material('plates_beech', rough=.4, image=_strips(K.TEX/'sink_unit_wood.jpg', [.86, .66, .38], [.78, .57, .29], 6, 1, 31, 1.0))
    steel, strip = K.material('plates_steel', (.17, .17, .15), .32, .6), K.material('plates_strip', (.63, .65, .63), .45, .2)
    chrome, grey = K.material('plates_chrome', (.72, .72, .69), .25, .8), K.material('plates_grey', (.55, .57, .54), .5)
    black, white = K.material('plates_print', (.075, .072, .068), .55), K.material('plates_sheet', (.88, .88, .85), .7)
    blue = K.material('plates_blue', (.12, .27, .60), .5)
    left, right, back, w = 1.05, -.78, .74, .5776
    rows = [(-.071, -.1635), (-.1655, -.2485), (-.2505, -.45), (-.452, floor+.02)]        # upper and lower edge of the fronts
    parts = [K.slab('bench_top', (0, right, -.034), (back, left, 0.), wood, .8, .003, 1),
             K.box('bench_strip', (.002, right, -.070), (back, left, -.0345), strip),
             K.box('bench_back', (back-.02, right, floor), (back, left, -.0705), steel),
             K.box('bench_right', (.018, right, floor), (back-.021, -.010, -.0705), steel),
             K.box('bench_left', (.018, w+.010, floor), (back-.021, left, -.0705), steel),
             K.box('bench_over', (.018, -.009, -.160), (back-.021, w+.009, -.0705), steel),
             K.box('bench_under', (.018, -.009, floor), (back-.021, w+.009, -.2535), steel)]

    def front(name, y0, y1, z0, z1, x=0., thick=.016, mat=steel):
        return K.box(name, (x, y0, z0), (x+thick, y1, z1), mat, .0015, 1)

    def handle(name, y0, y1, top, x=0.):
        a = K.box(name, (x-.0025, y0, top-.053), (x+.001, y1, top), chrome, .001, 1)
        return K.join(a, K.box(name+'_grip', (x-.0095, y0+.025, top-.036), (x-.002, y1-.025, top-.022), chrome, .003, 2))
    for i, (z1, z0) in enumerate(rows):
        for tag, y0, y1 in (('r', right+.001, -.0012), ('m', .0012, w-.0012), ('l', w+.0012, left-.001)):
            if (i, tag) != (1, 'm'):
                parts.append(front(f'front_{tag}{i}', y0, y1, z0, z1))
                if i < 3 and tag != 'l':
                    parts.append(handle(f'handle_{tag}{i}', *((.188, .390) if tag == 'm' else (-.40, -.20)), z1-.018))
    parts.append(K.box('bench_label', (-.0006, .085, -.103), (.0005, .165, -.094), white))
    # the open drawer: front, walls, floor, and the things in it, at q = 0
    z1, z0 = rows[1]
    y0, y1, deep, low = .025, .552, .52, -.236
    ring = lambda q, z: [(.0165+q, y0+q, z), (deep-q, y0+q, z), (deep-q, y1-q, z), (.0165+q, y1-q, z)]
    d = [_slab('drawer', (0, .0012, z0), (.0165, w-.0012, z1), steel, (.1, .35)),
         K.loft('drawer_box', [ring(0, z0+.004), ring(0, -.181), ring(.012, -.181), ring(.012, low)], grey),
         handle('drawer_handle', .188, .390, -.178)]
    foot = iter(low-.0010-.00017*i for i in range(40))   # no two undersides in one plane: the union of the pieces fails there

    def bed(name, x0, x1, ya, yb, top, mat=black, turn=0.):
        return K.move(K.box(name, (-(x1-x0)/2, -(yb-ya)/2, next(foot)), ((x1-x0)/2, (yb-ya)/2, top), mat, .001, 1), ((x0+x1)/2, (ya+yb)/2, 0), (0, 0, turn))
    q, paper = .263, -.2325                              # places as seen with the drawer open: x+q

    def flat(name, points, mat, top):
        return K.extrude(name, [(x+q, y) for x, y in points], next(foot), top, mat)
    d += [flat('sheet_right', [(-.018, .235), (-.018, .165), (-.060, .062), (-.105, .062), (-.125, .150)], white, paper-.001),
          bed('plate_dark', .080, .245, .165, .360, paper-.0005),
          flat('sheet_a', [(-.030, .255), (-.045, .195), (-.070, .200), (-.055, .262)], white, paper+.0001),
          flat('sheet_b', [(-.075, .255), (-.090, .205), (-.115, .215), (-.108, .262)], white, paper+.0002),
          flat('sheet_c', [(-.112, .295), (-.114, .250), (-.150, .262), (-.150, .330), (-.120, .325)], white, paper+.0003),
          flat('sheet_d', [(-.140, .420), (-.131, .334), (-.215, .334), (-.225, .400)], white, paper-.0003)]
    for name, x, y, top in (('bracket_a', -.172, .094, -.194), ('bracket_b', -.178, .160, -.191)):
        d += [bed(name, x+q-.030, x+q+.024, y-.020, y+.020,
                  top), K.move(K.extrude(name+'_ears', K.rounded_rect((-.020, next(foot)), (.020, top+.0121), .010, 6), -.0051, .0050, black, axes='xzy'),
                  (x+q+.0390, y-.0120, 0)),
              K.move(K.extrude(name+'_ear2', K.rounded_rect((-.020, next(foot)), (.020, top+.0117), .010, 6), -.0050, .0052, black, axes='xzy'),
                     (x+q+.0393, y+.0121, 0))]
    # piece_1 and piece_2 are the two that were put in before
    d += [bed('piece_1', -.161+q-.018, -.161+q+.018, .227-.036, .227+.036, -.1965, black, 18),
          bed('piece_2', -.070+q-.036, -.070+q+.036, .262-.019, .262+.019, -.1960, black, -25),
          bed('window_block', -.039+q-.030, -.039+q+.030, .317-.024, .317+.024, -.189, black, 10),
          bed('print_left', -.190+q, -.060+q, .385, .470, -.205), bed('print_far', -.100+q, -.030+q, .400, .450, -.196),
          bed('bag', -.100+q, -.030+q, .492, .538, -.200, blue), bed('strip_dark', -.012+q, .018+q, .060, .470, -.2255)]
    drawer = d[0]
    for o in d[1:]:
        drawer = K.join(drawer, o)
    drawer.name = 'drawer'
    return K.cut_up(parts)+[drawer], dict(drawer=dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .40], q0=0.))


@K.model
def bracket(ears=(-.0050, .0155), r=.0138):
    """Small black print: a square foot with two round ears in line that lean to one side (+y), each with a hole. Lies on its foot. Fitted to its picture in the wrist camera before the grip (foot 32 x 35 mm, ears 27.6 mm wide, their holes 24.5 mm up)."""
    black = K.material('plates_print', (.075, .072, .068), .55)
    foot = K.box('bracket', (-.016, -.016, 0), (.019, .016, .0055), black, .0012, 2)
    cy, cz, h = .017, .0245, .0045                        # the middle of the ears; the arm of an ear begins on the foot from y = -.013 to .012
    turn = [(cy+r*cos(a), cz+r*sin(a)) for a in np.linspace(-.35*pi, .80*pi, 26)]
    arm = [(-.013, h), (.012, h)]+turn
    for i, x in enumerate(ears):
        ear = K.extrude(f'ear_{i}', [(y, z) for y, z in arm], x-.0030, x+.0030, black, axes='yzx')
        K.cut(ear, K.move(K.extrude('hole', K.circle(.0021, 16), -.01, .01, black, axes='yzx'), (x, cy, cz)))
        foot = K.join(foot, ear)
    foot.name = 'bracket'
    return [foot]


@K.model
def bench_things():
    """What stands on the bench (same frame) in AUTOLab+9aed6d7a+2023-11-11-16h-41m-43s and stays there: books, the rack of hex keys, toy bricks, a spoon, the cup of pens, a carton, the wall with its screen."""
    col = lambda n, rgb, rough=.5: K.material('plates_'+n, rgb, rough)
    white, orange, navy = col('book', (.86, .85, .80)), col('orange', (.90, .32, .06)), col('navy', (.13, .15, .42))
    green, red, yellow = col('lime', (.55, .78, .30)), col('bred', (.85, .28, .08)), col('yellow', (.95, .82, .10))
    card, screen, wall = col('card', (.66, .48, .29), .8), col('screen', (.03, .03, .035), .2), col('wall', (.62, .62, .58), .9)
    sky = col('sky', (.28, .48, .78), .8)
    up = .0003
    parts = [K.box(f'books_{i}', (.36, .28+.01*i, up+.034*i), (.60-.01*i, .52, .0335+.034*i), white, .002, 1) for i in range(4)]
    parts += [K.box(f'pile_{i}', (.16, .72+.012*i, up+.030*i), (.36, .96, .0295+.030*i), white, .002, 1) for i in range(3)]
    parts += [K.box('rack_foot', (.20, .53, up), (.32, .67, .060), navy, .003, 1),
              K.box('rack_1', (.235, .56, .0603), (.250, .64, .150), navy),
              K.box('rack_2', (.270, .555, .0603), (.285, .645, .175), navy)]
    parts += [K.box(f'key_{i}', (.21+.012*i, .545+.03*i, .155+.022*(i % 2)), (.31, .565+.03*i, .170+.022*(i % 2)), orange, .003, 1) for i in range(1, 4)]
    parts += [K.box(f'brick_{i}', (.176, -.060, up+.0192*i), (.208, .004, .0191+.0192*i), m, .001, 1) for i, m in enumerate((green, red, yellow))]
    parts += [K.box('spoon', (.035, -.088, up), (.150, -.076, .003), col('spoon', (.7, .7, .7), .2), .001, 1),
              K.revolve('pens', [(0, up), (.034, up), (.042, .100), (.039, .100), (.032, .006), (0, .006)], white, 32)]
    K.move(parts[-1], (.20, -.24, 0))
    parts += [K.box('carton', (.42, -.52, up), (.66, -.16, .27), card, .002, 1),
              K.box('panel_grey', (.755, .10, -.02), (.775, 1.9, 1.3), wall),
              K.box('panel_blue', (.755, -1.2, -.02), (.775, .099, .95), sky),
              K.box('screen', (.69, .30, .34), (.74, 1.55, 1.05), screen, .004, 1)]
    return parts
