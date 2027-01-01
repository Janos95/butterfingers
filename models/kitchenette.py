"""Things of DROID's TRI recordings 938130c4 of August 2023: the white kitchenette with grey tiles (21 August) and what lies on it."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K
from models.motions import _bookcover, _ply, _toy, _zigzag
from models.tableware import _walnut
from models import textures as T


def _tiles(path, w=.387, h=.142, grout=.0045):
    """Grey wall tiles in half bond, 1.548 x 1.136 m."""
    if not path.exists():
        from PIL import Image
        g = np.random.default_rng(36)
        W, H = 4*w, 8*h
        X, Y = np.meshgrid((np.arange(1536)+.5)/1536*W, (np.arange(1128)+.5)/1128*H)
        row = (Y//h).astype(int)
        U = (X+(row % 2)*w/2) % W
        col = (U//w).astype(int)
        shade = g.normal(0, 2.5, (8, 4))[row, col]
        im = np.array([112, 112, 109])+shade[..., None]+g.normal(0, 1.5, X.shape)[..., None]
        line = (Y % h < grout) | (U % w < grout)
        im[line] = (150, 150, 146)
        Image.fromarray(im.clip(0, 255).astype('uint8')).save(path, quality=93)
    return path


def _cups(n, top, r=.0445):
    """A stack of paper cups standing upright one in the other, seen as a pillar of rims."""
    paper = K.material('kitchenette_paper', rough=.6, image=_zigzag(K.TEX/'zigzag.png'), rgb=(.8, .8, .8))
    white = K.material('kitchenette_cup', (.80, .80, .78), .6)
    z, prof = .085, [(0, .0003), (.031, .0003), (.0405, .078)]
    while z < top-.012:
        prof += [(.0410, z-.0045), (r, z-.0040), (r, z), (.0412, z+.0005)]
        z += .0125
    prof += [(r, top-.003), (r, top), (.042, top), (.034, top-.05), (0, top-.05)]
    return K.revolve(n, prof, white, 40)


def _front(path, w, h, flap=None, label=None):
    """A walnut door front of w x h m seen from the room, grain upright; flap: (from its left edge, to, from its top, to) of a panel sawn into it; label: what stands under the panel."""
    if not path.exists():
        from PIL import Image, ImageDraw, ImageFont
        W, H = 1024, round(1024*h/w)
        k, n = W/w, 1024
        fine, wide = T._noise(n, n, (3, 170), 4+len(path.stem)), T._noise(n, n, (2, 14), 3+len(path.stem))
        im = Image.fromarray((255*T._mix([.47, .335, .25], [.25, .165, .125], np.clip(.55*fine+.6*(wide-.2), 0, 1))).clip(0,
                255).astype('uint8')).resize((W, H))
        d = ImageDraw.Draw(im)
        if flap:
            a, b, c, e = (q*k for q in flap)
            d.rectangle((a-4, c-4, b+4, e+4), outline=(26, 18, 14), width=4)
            d.rectangle((a, c, b, e), outline=(172, 138, 88), width=4)
        if label:
            ink = (30, 25, 24)
            x, y, r = a+.052*k, e+.053*k, .036*k                 # three bent arrows round a triangle
            for q in (90, 210, 330):
                at = lambda deg, s: (x+s*r*cos(radians(q+deg)), y-s*r*sin(radians(q+deg)))
                d.line([at(-42, .86), at(-22, .84), at(14, .84)], fill=ink, width=round(.018*k), joint='curve')
                d.polygon([at(12, 1.22), at(12, .42), at(46, .86)], fill=ink)
            f = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
            d.text((x+.050*k, e+.043*k), label[0], font=ImageFont.truetype(f, round(.0285*k)), fill=ink)
            d.text((x+.051*k, e+.075*k), label[1], font=ImageFont.truetype(f, round(.0130*k)), fill=ink)
        im.save(path, quality=93)
    return path


# doors under the counter: from, to (y), bar, panel, label; measured in both room cameras of 17h-21m-43s
FRONTS = (('recycle', -.349, .113, .068, (.095, .423), ('RECYCLING', 'PAPER, BOTTLES & CANS')),
          ('trash', .116, .594, .161, (.095, .423), ('TRASH', 'ALL OTHER WASTE')),
          ('right', -.789, -.352, -.744, None, None), ('end', -1.125, -.792, -.837, None, None))
FACE, THICK, UPPER = .030, .019, -.060                        # the doors' front, how thick they are, their top edge


def _door(name, a, b, bar, panel, label, low, black, dark):
    """One door with its upright bar (12 mm square, 21.8 cm), one piece. Mesh points every 4 mm where the jaws take the bar."""
    flap = None if panel is None else (panel[0], panel[1], -.115-UPPER, -.312-UPPER) if name != 'recycle' else (b-.018, b+.310, -.115-UPPER, -.312-UPPER)
    flap = flap and (flap[0], flap[1], -flap[2], -flap[3])
    if name == 'trash':
        flap = (b-a-.423, b-a-.095, *flap[2:])
    skin = K.material(f'kitchenette_front_{name}', rough=.42, image=_front(K.TEX/f'kitchenette_front_{name}.jpg', b-a, UPPER-low, flap, label))
    slab = K.fit_uv(K.box(f'slab_{name}', (FACE, a, low), (FACE+THICK, b, UPPER), skin, .0008, 1), (b, low), (a, UPPER), axes=(1, 2))
    z0, z1, q = -.333, -.115, .006
    rows = np.r_[np.linspace(z0, -.165, 8), np.arange(-.161, z1, .004), z1]
    K.join(slab, K.loft(f'bar_{name}',
                        [[(x, bar+y, z) for x, y in ((-q, -q), (0, -q), (q, -q), (q, 0), (q, q), (0, q), (-q, q), (-q, 0))] for z in rows],
                        black))
    for z in (z0, z1-.012):
        K.join(slab, K.box('leg', (q-.0004, bar-q+.0002, z+.0002), (FACE+.0006, bar+q-.0002, z+.0118), black))
    return slab


def _upper(name, a, b, bar, low, top, x, black):
    """A door of the wall cupboard with its upright bar, one piece; x: its front. Mesh points every 4 mm where a finger hooks behind the bar."""
    skin = K.material(f'kitchenette_front_{name}', rough=.42, image=_front(K.TEX/f'kitchenette_front_{name}.jpg', b-a, top-low))
    slab = K.fit_uv(K.box(f'slab_{name}', (x, a, low), (x+THICK, b, top), skin, .0008, 1), (b, low), (a, top), axes=(1, 2))
    z0, z1, q, m = low+.049, low+.234, .0055, x-.0265
    rows = np.r_[z0, np.arange(z0+.004, z1-.002, .004), z1]
    K.join(slab, K.loft(f'bar_{name}',
                        [[(m+u*.004/q, bar+y, z) for u, y in ((-q, -q), (0, -q), (q, -q), (q, 0), (q, q), (0, q), (-q, q), (-q, 0))] for z in rows],
                        black))
    for z in (z0, z1-.033):                              # broad flat feet
        K.join(slab, K.box('leg', (m+.0036, bar-q+.0002, z+.0002), (x+.0006, bar+q-.0002, z+.0328), black))
    return slab


# the wall cupboard as measured in the recordings of the morning of 2023-08-21 (11h-38m, 11h-39m, 11h-50m): front, lower edge, gap between the doors, left and right end
WALL = dict(x=.244, low=.579, gap=-.590, left=.010, right=-1.191, top=1.42)


def _wall_cupboard(d, front, black, h):
    """Carcass (cream inside, an empty shelf, a black bottle) and its two doors, the left one last. Its hinge is at the left edge."""
    w, cream = WALL, K.material('kitchenette_cream', (.66, .65, .55), .6)
    x0, t, g, a, c = w['x']+THICK+.0015, .018, w['gap'], w['right'], w['left']
    box = lambda n, lo, hi, m: K.box(n, lo, hi, m, .0008, 1)
    parts = [box('up_low', (x0, a, w['low']+.0002), (d, c, w['low']+t), front), box('up_top', (x0, a, w['top']), (d, c, h-.0002), front),
             box('up_l', (x0, c-t, w['low']+t+.0002), (d, c, w['top']-.0002), front), box('up_r', (x0, a, w['low']+t+.0002), (d, a+t, w['top']-.0002), front),
             box('up_back', (d-.010, a+t+.0002, w['low']+t+.0002), (d, c-t-.0002, w['top']-.0002), cream),
             box('up_mid', (x0, g-.009, w['low']+t+.0002), (d-.0102, g+.009, w['top']-.0002), cream)]
    for n, y0, y1 in (('l', g+.0092, c-t-.0002), ('r', a+t+.0002, g-.0092)):
        parts += [box(f'up_floor_{n}', (x0+.001, y0, w['low']+t+.0002), (d-.0102, y1, w['low']+t+.0022), cream),
                  box(f'up_shelf_{n}', (x0+.02, y0+.0002, w['low']+.36), (d-.0102, y1-.0002, w['low']+.378), cream)]
    parts.append(K.box('up_lining', (x0+.001, c-t-.0022, w['low']+t+.0024), (d-.0102, c-t-.0002, w['low']+.3598), cream))
    parts.append(K.move(K.revolve('up_bottle',
                                  [(0, .0003), (.030, .0003), (.032, .003), (.032, .075), (.026, .088), (.016, .092), (.016, .112), (0, .112)],
                                  black, 32), (.42, -.520, w['low']+t+.0022)))
    parts.append(_upper('up_right', a+.0015, g-.0015, g-.052, w['low'], w['top'], w['x'], black))
    return parts+[_upper('up_left', g+.0015, c-.0015, g+.052, w['low'], w['top'], w['x'], black)]


@K.model
def kitchenette(ground=-.905, h=1.50, door=False, things=True):
    """White kitchen counter against a wall with grey tiles, walnut fronts below, a steel appliance at its right end. Origin: the counter's front edge beside the robot, z = 0 its top; x points to the wall,
    y to the robot's left along the counter. What stands there and is not touched: two stacks of cups, a black tumbler, a book with a carton on it, a laptop, a paper roll (things=False: none of these), a plug with its white cable. door: the front with RECYCLING on it opens (hinge at its right edge);
    'upper': the left door of the wall cupboard does (hinge at its left edge)."""
    upper, door = door == 'upper', door is True
    white = K.material('kitchenette_quartz', (.86, .86, .85), .28)
    front = K.material('nook_walnut', rough=.5, image=_walnut(K.TEX/'nook_walnut.jpg'))
    dark, black = K.material('kitchenette_dark', (.045, .035, .030), .5), K.material('kitchenette_black', (.030, .031, .036), .3)
    steel, wall = K.material('kitchenette_steel', (.40, .40, .39), .35, .6), K.material('kitchenette_white', (.70, .70, .69), .85)
    plug = K.material('kitchenette_plug', (.90, .90, .89), .4)
    tile = K.material('kitchenette_tiles', rough=.35, image=_tiles(K.TEX/'kitchenette_tiles.jpg'))
    floor = K.material('nook_floor', rough=.45, image=T.concrete(K.TEX/'nook_floor.jpg'))
    d, y0, y1, up = .585, -.780, 2.30, .100
    yr, low = -1.130, ground+.105
    b = lambda n, lo, hi, m, *r: K.box(n, lo, hi, m, *r)
    parts = [b('counter', (0, yr, -.040), (d-.0002, y1, 0), white, .002, 2),
             b('upstand', (d, yr, .0), (d+.0128, y1, up), white, .001, 1),
             b('toe', (.10, yr+.01, ground+.0002), (d-.002, y1-.01, ground+.0998), dark)]
    if door:                                                                      # an empty cupboard behind the door that opens
        (_, a, c, *_), back = FRONTS[0], (.0505, ground+.10)
        parts += [b('carcass_r', (back[0], yr+.01, back[1]), (d-.002, a+.016, -.0405), dark),
                  b('carcass_l', (back[0], c-.0165, back[1]), (d-.002, y1-.01, -.0405), dark),
                  b('carcass_b', (d-.020, a+.0162, back[1]), (d-.002, c-.0167, -.0405), dark),
                  b('carcass_low', (back[0], a+.0162, back[1]), (d-.0202, c-.0167, back[1]+.018), dark),
                  b('carcass_up', (back[0], a+.0162, -.0585), (d-.0202, c-.0167, -.0405), dark)]
    else:
        parts.append(b('carcass', (.0505, yr+.01, ground+.10), (d-.002, y1-.01, -.0405), dark))
    doors = [_door(*f, low, black, dark) for f in FRONTS]
    parts += doors[1:] if door else doors
    parts.append(b('dishwasher', (.030, .600, ground+.105), (.0502, 1.20, -.046), steel, .002, 1))
    # wall: the tiles seen from the front, u along y
    face = K.fit_uv(b('tiles', (d+.0130, y0-.5, up+.0002), (d+.0180, y1, h), tile), (0, 0), (1.548, 1.136), axes=(1, 2))
    parts += [face, b('wall_back', (d+.0182, y0-.5, ground+.0002), (d+.12, y1, h), wall),
              b('wall_low', (d+.0004, y0-.5, ground+.0002), (d+.0180, y1, -.0002), wall)]
    # above: a walnut cupboard and the black hood beside it
    if upper:
        *more, leaf = _wall_cupboard(d+.0126, front, black, h)
        parts += more
    else:
        parts.append(K.box_uv(b('cupboard', (.27, -.90, .605), (d+.0126, .02, h-.0002), front, .002, 1), .6))
    parts += [b('hood', (.24, .028 if upper else .024, .560), (d+.0126, .92, .640), black, .003, 1)]
    # right end: the appliance
    parts += [b('appliance', (.085, yr+.004, .0002), (d-.004, y0-.0002+.01, .470), steel, .003, 2),
              b('appliance_side', (.002, yr+.004, .0002), (.0848, y0+.0098, .470), black, .004, 2)]
    parts += [b(f'vent_{i}', (.33+.0, y0+.0100, .20+.014*i), (.47, y0+.0112, .208+.014*i), black) for i in range(12)]
    # what stands there
    if things:
        parts += [K.move(_cups('cups_a', .350), (.345, -.640, 0)), K.move(_cups('cups_b', .322), (.245, -.685, 0))]
        parts.append(K.move(K.revolve('tumbler', [(0, .0003), (.032, .0003), (.034, .003), (.040, .070), (.040, .118), (.036, .127), (0, .127)], black, 40),
                            (.532, -.560, 0)))
        parts.append(K.move(K.extrude('straw', K.circle(.0035, 10), .1272, .235, plug), (.530, -.560, 0)))
        pages, cover = K.material('book_pages', (.72, .67, .54), .8), K.material('ai_cover', rough=.3, image=_bookcover(K.TEX/'ai_cover.png'))
        brown = K.material('carton_brown', (.40, .27, .15), .75)
        low = [b('book', (-.100, -.125, .0003), (.100, .125, .042), pages, .001, 1),
               K.fit_uv(b('book_top', (-.1025, -.1275, .0422), (.1025, .1275, .0436), cover), (-.1025, -.1275), (.1025, .1275)),
               b('carton', (-.066, -.118, .0440), (.066, .118, .092), brown, .003, 1)]
        parts += [K.move(p, (.455, .565, 0), (0, 0, -52)) for p in low]
        parts += [K.move(b('laptop', (-.11, -.16, .0003), (.11, .16, .018), K.material('kitchenette_grey', (.55, .56, .57), .4, .3), .004, 2),
                         (.24, .84, 0),
                         (0, 0, 6)), K.move(K.revolve('paper_roll', [(0, .0003), (.058, .0003), (.058, .27), (.020, .27), (.020, .262), (0, .262)], plug, 40),
                         (.455, 1.08, 0))]
    for i, (y, z, a) in enumerate(((-.312, .260, .058), (.292, .257, .036))):
        parts.append(b(f'socket_{i}', (d+.0070, y-a, z-.058), (d+.0128, y+a, z+.058), plug, .002, 1))
    parts.append(b('plug', (d-.030, .278, .222), (d+.0068, .306, .250), plug, .004, 2))
    way = K.smooth([(d-.020, .292, .2215), (d-.045, .290, .12), (d-.10, .290, .012), (.40, .300, .0058), (.25, .315, .0058),
                    (.10, .300, .0058), (.012, .300, .0062), (-.010, .300, -.010), (-.012, .300, -.30)], 6)
    parts.append(K.sweep('cable', way, K.circle(.0040, 10), plug, up=(0, 1, 0)))
    # room
    X = -2.2
    parts += [K.box_uv(b('floor', (X, y0-1.6, ground-.08), (d+.12, y1+.1, ground), floor), 1.2),
              b('wall_left', (X, y1+.0002, ground+.0002), (d+.12, y1+.1, h), wall),
              b('wall_right', (X, y0-1.7, ground), (d+.12, y0-1.6002, h), K.material('kitchenette_lobby', (.10, .10, .12), .8)),
              b('wall_front', (X-.1, y0-1.7, ground-.08), (X-.0002, y1+.1, h), wall),
              b('ceiling', (X-.1, y0-1.7, h+.0002), (d+.12, y1+.1, h+.08), wall),
              b('wall_side', (d-.05, y0-1.6, ground+.0002), (d+.12, y0-.5202, h), K.material('kitchenette_blue', (.38, .43, .52), .8))]
    lamp = K.material('lab_lamp', (1., .99, .97), .5, emit=15.)
    parts += [b(f'lamp_{i}', (-.95, y, h-.03), (-.45, y+.35, h-.0005), lamp) for i, y in enumerate((-.9, .2, 1.3))]
    if upper:
        pivot = (WALL['x']+.006, WALL['left']-.0045, WALL['low'])
        leaf = K.move(leaf, tuple(-c for c in pivot))
        leaf.name, leaf.location = 'door', pivot
        return parts+[leaf], {'door': dict(joint='hinge', axis=[0., 0., -1.], limits=[0., 1.75], q0=0.)}
    if door:
        pivot = (FACE+.006, FRONTS[0][1]+.003, 0.)
        leaf = K.move(doors[0], tuple(-c for c in pivot))
        leaf.name, leaf.location = 'door', pivot
        return parts+[leaf], {'door': dict(joint='hinge', axis=[0., 0., 1.], limits=[0., 1.75], q0=0.)}
    return parts


@K.model
def birch_box(size=.1235, height=.062, wall=.0055, toys=True):
    """Open birch box; toys: a black and a red one in it, one piece with it."""
    a = size/2
    ring = lambda q, z: [(u, v, z) for u, v in ((-a+q, -a+q), (a-q, -a+q), (a-q, a-q), (-a+q, a-q))]
    t = K.box_uv(K.loft('tray', [ring(0, .0003), ring(0, height), ring(wall, height), ring(wall, .0058)], _ply()), .2)
    if not toys:
        return [t]
    if toys == 'cup':                                    # as on 22 August: red apple, red block, yellow wedge, white coffee capsule
        K.join(t, K.move(K.revolve('red', [(0, 0), (.026, .001), (.031, .013), (.027, .030), (.014, .040), (0, .038)], _toy('red'), 40),
                         (-.006, .025, .0054)))
        K.join(t, K.move(K.box('block', (-.014, -.017, 0), (.014, .017, .030), _toy('red'), .001, 1), (.040, -.036, .0054), (0, 0, 8)))
        K.join(t, K.move(K.extrude('wedge', [(-.034, -.012), (.032, -.012), (-.030, .012)], 0, .024, _toy('yellow'), .0008, 1),
                         (.0445, .019, .0054), (0, 0, 90)))
        K.join(t, K.move(K.revolve('capsule',
                                   [(0, 0), (.0175, 0), (.0215, .040), (.0245, .0405), (.0245, .0425), (0, .0425)],
                                   K.material('cup_plain', (.80, .79, .77), .5), 40), (-.026, -.027, .0054)))
        return [t]
    K.join(t, K.move(K.revolve('black', [(0, 0), (.016, 0), (.024, .012), (.027, .024), (.024, .036), (.015, .046), (0, .048)], _toy('black'), 12),
                     (.020, .026, .0054)))
    K.join(t, K.move(K.revolve('red', [(0, 0), (.026, .001), (.030, .012), (.026, .024), (.013, .033), (0, .035)], _toy('red'), 40), (-.024, -.004, .0054)))
    return [t]


@K.model
def white_soup_bowl(r=.0762, height=.0465, foot=.051, wall=.0014, fill=.0185, seed=6, spoon=False):
    """White paper bowl with a small lip and coffee beans in it, one piece with them. Mesh points every 5 mm on its wall, where the jaws pinch it.
    spoon: a steel soup spoon (195 mm) sticks in the beans, its handle rising by 22 degrees towards +y, clear of the rim."""
    white, bean = K.material('kitchenette_bowl', (.84, .84, .83), .5), K.material('kitchenette_bean', (.115, .030, .018), .4)
    up = [(foot+(r-.0050-foot)*k, h) for k, h in ((.27, .0060), (.45, .0135), (.62, .0212), (.77, .0288), (.89, .0362), (1, height-.0030))]
    prof = [(0, .0003), (foot, .0003)]+up+[(r-.0004, height-.0022), (r, height-.0010), (r-.0006, height),
            (r-.0052, height-.0002)]+[(x-wall, z) for x, z in up[-2::-1]]+[(foot-wall, .0020), (0, .0020)]
    b = K.revolve('bowl', prof, white, 90)
    heap = K.revolve('heap', [(0, .0023), (foot-.006, .0023), (foot+.0060, .0125), (foot+.0065, fill-.0015), (.040, fill), (0, fill)], bean, 40)
    g = np.random.default_rng(seed)
    for i in range(44):
        q, s = 2*pi*g.random(), (foot-.003)*g.random()**.5
        K.join(heap, K.move(K.revolve(f'bean_{i}', [(0, -.0055), (.0030, -.0040), (.0040, 0), (.0030, .0040), (0, .0055)], bean, 8),
                            (s*cos(q), s*sin(q), fill-.0008), (90, 0, 360*g.random())))
    if not spoon:
        return [b, heap]
    from models.kitchen_island import bar, bowl
    steel, neck = K.material('kitchenette_spoon', (.55, .55, .55), .2, .9), .0036    # the end of its handle at 0, its bowl along +x; nearly straight
    line = [(0, 0, .0017), (.0012, 0, .0018), (.005, 0, .0019), (.014, 0, .0020), (.040, 0, .0024), (.074, 0, .0034),
            (.108, 0, .0062), (.131, 0, .0117), (.141, 0, .0105), (.147, 0, .0062)]
    half = [(.0038, .0012), (.0059, .0017), (.0086, .0017), (.0095, .0017), (.0082, .0017), (.0046, .0022), (neck, .0030),
            (neck, .0028), (neck*1.5, .0018), (neck*1.2, .0014)]
    s = K.join(bowl('spoon', .165, .030, .0205, .0095, .0014, steel, .0107), bar('handle', line, half, steel))
    return [b, heap, K.move(K.move(s, rot=(0, 22.3, 0)), (-.0446, .1323, .0815), (0, 0, -70.8))]


@K.model
def kitchenette_counter():
    """What stood on the kitchenette's counter on 22 August 2023 and is not touched, in the arm's x, y; z = 0 the counter: two stacks of cups, a black tumbler, a white towel, a cake server, a laptop with a dark bag on it,
    a yellow bottle, a paper roll."""
    black, white = K.material('kitchenette_black', (.030, .030, .033), .45), K.material('kitchenette_towel', (.82, .82, .81), .9)
    grey, clear = K.material('kitchenette_grey', (.55, .56, .57), .4, .3), K.material('kitchenette_lid', (.50, .50, .55), .15)
    bag, yellow = K.material('kitchenette_bag', (.022, .024, .040), .85), K.material('kitchenette_bottle', (.80, .58, .28), .5)
    P = [K.move(_cups('cups_a', .305), (.565, -.400, 0)), K.move(_cups('cups_b', .335), (.472, -.425, 0))]
    P.append(K.move(K.revolve('tumbler',
                              [(0, .0003), (.024, .0003), (.029, .004), (.038, .030), (.040, .055), (.037, .088), (.0355, .092), (0, .092)],
                              black, 40), (.367, -.202, 0)))
    P.append(K.move(K.revolve('tumbler_lid', [(0, .0922), (.0365, .0922), (.0370, .102), (.0330, .104), (0, .104)], clear, 40), (.367, -.202, 0)))
    P.append(K.extrude('towel', [(.268, .335), (.420, .285), (.490, .470), (.330, .500)], .0003, .009, white, .002, 2))
    P.append(K.move(K.extrude('towel_fold', [(-.075, -.05), (.070, -.045), (.060, .045), (-.055, .05)], .0092, .020, white, .004, 2),
                    (.395, .400, 0), (0, 0, 20)))
    P += [K.box('server', (.260, .612, .0003), (.400, .628, .010), black, .002, 1),
          K.extrude('server_blade', [(.4002, .613), (.51, .618), (.47, .645), (.4002, .635)], .004, .0055, grey)]
    P += [K.box('pad', (.165, .640, .0003), (.200, .800, .006), grey, .001, 1),
          K.move(K.box('laptop', (-.12, -.17, .0003), (.12, .17, .017), grey, .004, 2), (.335, 1.02, 0), (0, 0, 5))]
    P.append(K.move(K.loft('bag', [[(a*u, b*v, z) for u, v in K.rounded_rect((-1, -1), (1, 1), .35, 5)] for z, a, b in ((.0175, .105, .150),
            (.06, .115, .160), (.20, .085, .120), (.30, .050, .060), (.33, .030, .035))], bag), (.33, 1.14, 0), (0, 0, 5)))
    P.append(K.move(K.revolve('bottle', [(0, .0003), (.034, .0003), (.036, .003), (.036, .130), (.028, .150), (.028, .152),
            (.030, .154), (.030, .185), (.026, .190), (0, .190)], yellow, 40), (.507, .807, 0)))
    P += [K.move(K.revolve('roll_foot', [(0, .0003), (.066, .0003), (.066, .022), (0, .022)], black, 48), (.530, 1.15, 0)),
          K.move(K.revolve('roll', [(0, .0224), (.058, .0224), (.058, .30), (0, .30)], white, 48), (.530, 1.15, 0))]
    return P
