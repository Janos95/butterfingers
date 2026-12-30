"""Living room from HomER v2 730, 510–660 s. Floor is 60 cm below the worktop.

The rolled back of the sectional runs directly behind the table. Its unseen side,
the ends of the room and the ceiling lights are estimates. All textures original.
"""
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw

from models import kit as K
from models.filter_textures import _paper, nap, terrazzo


def _rail(tag, segments, velvet, trim):
    """Buttoned roll, along x. The channels draw the cloth in around the buttons."""
    pitch = .108
    section = K.smooth([(-.086, .40), (-.106, .50), (-.104, .60), (-.077, .657),
                        (-.036, .681), (0, .685), (.034, .682), (.074, .662),
                        (.099, .61), (.096, .525), (.079, .40), (0, .389)], 2, closed=True)
    loops = []
    for k in range(segments+1):
        end = k == 0 or k == segments
        for dx, depth in [(-.054, 0), (-.019, .003), (-.005, .010), (0, .014),
                          (.005, .010), (.019, .003)]:
            if (k == 0 and dx < 0) or (k == segments and dx > 0):
                continue
            x = k*pitch+dx
            ring = []
            for y, z in section:
                tuft = depth*(1.+1.45*np.exp(-(y/.035)**2)) if z > .51 else depth
                if end:
                    tuft = depth*2.3
                ring.append((x, y*(1.-tuft*6), z-(z-.53)*tuft*6.5))
            loops.append(ring)
    ob = K.box_uv(K.loft(tag, loops, velvet), .33)
    buttons = [K.move(K.revolve(f'{tag}_button{i}', [(.0, 0), (.008, 0), (.007, .005), (0, .007)],
                                trim, 8), (i*pitch, 0, .652)) for i in range(1, segments)]
    return [ob, *buttons]


def _pillow(name, mat, xyz, tilt):
    """A stuffed cushion with pinched corners and a narrow sewn edge."""
    loops = []
    for s, y in ((.19, -.075), (.53, -.068), (.79, -.049), (.96, -.015),
                 (1, -.002), (1, .002), (.96, .016), (.75, .054), (.45, .071), (.16, .077)):
        loop = []
        for j in range(32):
            a = 2*pi*j/32
            x, z = (np.sign(v)*abs(v)**.46 for v in (cos(a), sin(a)))
            edge = 1+.16*abs(x*z)**4
            ripple = s**4*(.004*sin(9*a)+.002*cos(17*a))
            loop.append((.151*x*s*edge, y+ripple, .145*z*s*edge+ripple))
        loops.append(loop)
    return K.move(K.box_uv(K.loft(name, loops, mat), .28), xyz, tilt)


def _sofa():
    plum = nap('velvet', (72, 46, 57))
    welt = K.material('wf_piping', (.231, .143, .175), .85)
    button = K.material('wf_buttons', (.73, .70, .64), .19, .5)
    parts = []
    for name, start, n, angle in [('roll', (-.883, .466, 0), 15, 0),
                                  ('left', (-.88, .457, 0), 5, 90),
                                  ('return', (.741, .46, 0), 12, 90)]:
        parts += [K.move(o, start, (0, 0, angle)) for o in _rail(name, n, plum, button)]
    for tag, x0, y0, x1, y1 in [('main', -.958, .379, .82, 1.004), ('chaise', .146, 1.008, .825, 1.795)]:
        parts.append(K.box(tag, (x0, y0, .056), (x1, y1, .326), plum, .046, 3))
        for i, x in enumerate((x0+.07, x1-.07)):
            for j, y in enumerate((y0+.07, y1-.07)):
                parts.append(K.box(f'{tag}_leg{i}{j}', (x-.023, y-.023, 0), (x+.023, y+.023, .063), welt))
    for i, (x0, x1, y0, y1) in enumerate([(-.777, -.221, .547, 1.), (-.22, .221, .547, 1.),
                                            (.222, .649, .547, 1.), (.146, .649, 1.001, 1.728)]):
        parts.append(K.box_uv(K.box(f'seat{i}', (x0, y0, .325), (x1, y1, .44), plum, .044, 3), .43))
        parts.append(K.box(f'welt{i}', (x0-.001, y1-.018, .391), (x1+.001, y1+.002, .396), welt, .002, 1))
    parts += [_pillow('blue', nap('peacock', (27, 104, 147)), (-.575, .709, .552), (-28, -14, -29)),
              _pillow('yellow', nap('saffron', (226, 160, 46)), (-.106, .68, .563), (-32, 15, 17)),
              _pillow('navy', nap('indigo', (31, 42, 66)), (.539, .748, .549), (-20, 12, 65)),
              _pillow('wine', nap('berry', (119, 41, 69)), (.537, 1.39, .564), (-20, 16, 76))]
    return parts


def _notebook():
    """The open silver computer inside the corner of the sectional."""
    im = Image.new('RGB', (512, 336), '#bfc1cc')
    d = ImageDraw.Draw(im)
    for j in range(6):
        for i in range(14):
            if j == 5 and 4 <= i <= 9:
                continue
            x = 40+31*i
            y = 22+29*j
            d.rounded_rectangle((x, y, x+(214 if i == 3 and j == 5 else 27), y+25), 3, '#222336')
            d.line((x+6, y+7, x+11, y+7), '#bfc1c6', 2)
    d.rounded_rectangle((153, 205, 359, 327), 6, outline='#8a8890', width=2)
    alloy = K.material('wf_silver', (.735, .731, .795), .31, .4)
    black = K.material('wf_screen', (.052, .061, .082), .18)
    base = K.box('laptop', (-.135, -.091, 0), (.135, .091, .009), alloy, .004, 2)
    K.paint(base, _paper('keys', im, .39), lambda p, n: n.z > .98)
    K.fit_uv(base, (-.135, -.091), (.135, .091))
    screen = K.box('display', (-.135, -.003, 0), (.135, .003, .184), alloy, .0024, 2)
    K.paint(screen, black, lambda p, n: n.y < -.95)
    K.move(screen, (0, .086, .008), (-26, 0, 0))
    return [K.move(o, (.277, .819, .44), (0, 0, 137)) for o in (base, screen)]


def _end_table():
    oak = K.material('wf_stained_oak', (.295, .17, .126), .32)
    brass = K.material('wf_inlay', (.69, .52, .29), .29, .55)
    parts = [K.box('end_top', (-.24, 1.24, .421), (.111, 1.63, .453), oak, .009, 2),
             K.box('shelf', (-.22, 1.25, .084), (.10, 1.62, .105), oak, .004, 1)]
    for i, x in enumerate((-.21, .083)):
        for j, y in enumerate((1.27, 1.60)):
            parts.append(K.box(f'leg{i}{j}', (x-.016, y-.016, 0), (x+.016, y+.016, .423), oak, .004, 1))
        parts.append(K.box(f'trim{i}', (x, 1.268, .4529), (x+.002, 1.604, .4533), brass))
    rose = K.material('wf_rose', (.84, .42, .49), .27)
    parts.append(K.move(K.revolve('cup', [(0, 0), (.042, 0), (.049, .102), (.045, .104),
                                          (.04, .009), (0, .009)], rose, 24), (.003, 1.34, .105)))
    for i, c in enumerate(((.19, .27, .32), (.63, .35, .27), (.74, .65, .50))):
        parts.append(K.box(f'book{i}', (-.182, 1.299+i*.005, .105+i*.027),
                           (-.069, 1.516, .132+i*.027), K.material(f'wf_book{i}', c), .002, 1))
    return parts


@K.model
def filter_room():
    wall = K.material('wf_plaster', (.93, .927, .91), .86)
    skirting = K.material('wf_trim', (.77, .74, .70), .4)
    parts = [K.box_uv(K.box('floor', (-2, -2, -.05), (.97, 2.2, 0), terrazzo()), .446),
             K.box('back', (-2.04, 2.2, 0), (1.02, 2.27, 2.52), wall),
             K.box('front', (-2.04, -2.05, 0), (1.02, -2., 2.52), wall),
             K.box('left_wall', (-2.05, -2., 0), (-2, 2.2, 2.52), wall),
             K.box_uv(K.box('right_wall', (.97, -2., 0), (1.02, 2.2, 2.52),
                            nap('stucco', (239, 239, 235))), .56),
             K.box('skirting', (.954, -2., 0), (.971, 2.2, .078), skirting, .005, 1),
             K.box('ceiling', (-2., -2., 2.52), (.97, 2.2, 2.58), wall)]
    for i, (x, y, w, h, rgb, power) in enumerate([
            (.60, -.31, .40, 1.04, (.98, .985, 1.), 19.),
            (-.86, .49, .34, .80, (1., .915, .833), 14.)]):
        lamp = K.material(f'wf_light{i}', rgb, emit=power)
        parts.append(K.box(f'diffuser{i}', (x-w/2, y-h/2, 2.48), (x+w/2, y+h/2, 2.517), lamp))
    cord = K.material('wf_flex', (.07, .06, .07), .43)
    xyz = [(.31, -.178, .006), (.485, -.254, .006), (.52, -.456, .005), (.43, -.494, .006),
           (.39, -.38, .015), (.53, -.35, .005), (.65, -.31, .005), (.94, .23, .005)]
    parts.append(K.sweep('flex', K.smooth(xyz, 6), K.circle(.004, 6), cord, (0, 0, 1)))
    return parts+_sofa()+_notebook()+_end_table()
