"""Things on the white table of whiteboard_office.py as it was on 2 November 2023 (DROID TRI+52ca9b6a+2023-11-02-13h-46m-47s): a game controller in a shallow dish, a second dish with a steel cup, a big yellow sponge, a glass, two grey bowls, a cable, a red chair.

z = 0 is what a thing stands on. The controller is measured by its eight screws in the wrist picture at 25 moments and in one room camera; dishes, cup and bowls by their rims in two or three cameras."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T
from models.whiteboard_office import GREY, HIGH, OUT, THICK, _camera


def _label(path):
    """The black type plate on the back: white print, a white mark."""
    r = np.random.default_rng(2)
    a = np.full((180, 320, 3), .035)
    for k, y in enumerate((18, 40, 58, 76, 94, 112)):
        x = 24
        while x < (150 if k == 0 else 285):
            w = int(r.integers(8, 34))
            a[y:y+(11 if k == 0 else 7), x:x+w:2 if k else 1] = .55
            x += w+7
    a[132:162, 150:182] = .75
    a[134:158, 60:100:3] = .45
    a[134:158, 215:240:3] = .45
    return T._save(path, a)


FACE = -.0325                                               # the sticks' ends, on which it lies when it lies on its face


@K.model
def grey_game_pad():
    """Grey game controller, 145 mm wide, lying on its face: back up, handles towards -y, shoulders towards +y. z = 0: the ends of its two sticks. Between the handles two flat, upright sides, 49 mm apart, with points every 4 mm; the one towards the shoulders ends in a round edge."""
    grey, black = K.material('pad_grey', (.300, .292, .330), .55), K.material('pad_black', (.03, .03, .035), .4)
    dark = K.material('pad_screw', (.012, .012, .012), .8)
    zs = [-.0030, -.0065, -.0100, -.0135, -.0170]
    sec = [(-.0200, .0028), (-.0217, .0014)]+[(-.0225, z) for z in zs]+[(-.0205, -.0215), (-.0170, -.0240), (0, -.0240),
           (.0180, -.0240), (.0245, -.0210), (.0265, -.0170), (.0265, -.0130), (.0265, -.0090), (.0263, -.0055),
           (.0240, -.0012), (.0190, .0015), (.0140, .0030), (.0040, .0030), (-.0060, .0030), (-.0140, .0030)]
    body = K.loft('pad', [[(x, y-.0010*(abs(x)/.03)**2*(y > .015), z) for y, z in sec] for x in np.linspace(-.032, .032, 17)], grey)
    #            y,  middle x, half width, lower, upper side
    rows = [(-.0570, .0580, .0050, .0020, .0120), (-.0540, .0580, .0095, -.0030, .0170),
            (-.0460, .0565, .0150, -.0080, .0210), (-.0360, .0530, .0175, -.0140, .0175),
            (-.0240, .0485, .0180, -.0190, .0115),
            (-.0120, .0430, .0195, -.0230, .0068), (0., .0410, .0195, -.0240, .0052), (.0120, .0420, .0160, -.0240, .0055),
            (.0220, .0430, .0120, -.0220, .0040), (.0250, .0430, .0100, -.0190, .0010)]
    for s in (1, -1):
        loops = []
        for y, m, a, lo, hi in rows:
            t = [2*pi*k/22 for k in range(22)]
            loops.append([(s*(m+a*np.sign(cos(q))*abs(cos(q))**.72), y, (lo+hi)/2+(hi-lo)/2*np.sign(sin(q))*abs(sin(q))**.72) for q in t])
        body = K.join(body, K.loft(f'wing_{s}', loops, grey))
    parts = [body]
    for s in (1, -1):
        parts += [K.move(K.box(f'trigger_{s}', (-.0080, 0, -.0175), (.0080, .0062, -.0010), black, .0022, 2), (s*.042, .0252, 0)),
                  K.move(K.revolve(f'stick_{s}',
                                   [(0, FACE), (.0075, FACE), (.0090, FACE+.0010), (.0090, FACE+.0025), (.0062, FACE+.0040), (.0062, -.0242), (0, -.0242)],
                                   black, 16), (s*.0210, -.0130, 0)),
                  K.move(K.revolve(f'keys_{s}', [(0, -.0310), (.0100, -.0310), (.0110, -.0300), (.0110, -.0236), (0, -.0236)], grey, 16),
                         (s*.0450, .0080, 0))]
    for x, y, z in ((.0555, .0091, .0052), (.0238, .0129, .0037), (.0208, -.0129, .0037), (.0591, -.0458, .0211)):
        for s in (1, -1):
            parts.append(K.move(K.revolve(f'screw_{s}_{round(1e4*x)}', [(0, 0), (.0021, 0), (.0021, .0003), (0, .0003)], dark, 12), (s*x, y, z)))
    # Battery and circuit board: hidden, they only bring the centre of mass forward, as the handles are nearly empty in a real one.
    parts.append(K.box('works', (-.030, -.002, -.0225), (.030, .023, -.0060), dark))
    plate = K.box('plate', (-.0155, -.0090, .0032), (.0155, .0090, .0036), K.material('pad_label', rough=.5, image=_label(K.TEX/'pad_label.png')))
    parts.append(K.fit_uv(plate, (.0155, .0090), (-.0155, -.0090)))
    return [K.move(p, (0, 0, -FACE)) for p in parts]


def _dish(name, n):
    """Shallow dish of sand-coloured plastic, 212 mm wide, 54 mm high, with a flat floor."""
    out = [(0, .0012), (.0600, .0012), (.0620, 0), (.0740, 0), (.0800, .0030), (.0870, .0085), (.0930, .0155),
           (.0975, .0230), (.1015, .0330), (.1045, .0440), (.1058, .0520), (.1055, .0540)]
    inside = [(.1036, .0540), (.1028, .0525), (.1010, .0440), (.0982, .0340), (.0940, .0240), (.0890, .0160),
              (.0830, .0100), (.0770, .0070), (.0720, .0062), (0, .0062)]
    return K.revolve(name, out+inside, K.material('sand_plastic', (.60, .555, .490), .55), n)


@K.model
def sand_dish(n=72):
    return [_dish('dish', n)]


@K.model
def dish_and_cup(x=-.030, y=-.040, n=64):
    """The same dish with a steel cup standing in it at (x, y), in one piece: nobody touches it."""
    cup = K.revolve('cup', [(0, 0), (.0225, 0), (.0240, .0015), (.0290, .0850), (.0280, .0850), (.0230, .0030), (0, .0030)],
                    K.material('cup_steel', (.62, .60, .57), .28, .9), 40)
    return [_dish('dish', n), K.move(cup, (x, y, .0063))]


@K.model
def peanut_sponge(length=.225, width=.125, high=.058):
    """Big yellow sponge with a waist, its length along x."""
    a, w = length/2, width/2
    line = [(a, 0), (.93*a, .62*w), (.62*a, w), (.28*a, .88*w), (0, .76*w), (-.28*a, .88*w), (-.62*a, w), (-.93*a, .62*w),
            (-a, 0), (-.93*a, -.62*w), (-.62*a, -w), (-.28*a, -.88*w), (0, -.76*w), (.28*a, -.88*w), (.62*a, -w),
            (.93*a, -.62*w)]
    return [K.extrude('sponge', [tuple(p)[:2] for p in K.smooth([(*p, 0) for p in line], 3, closed=True)], 0, high,
                      K.material('sponge_yellow', (.86, .80, .20), .9), .010, 3)]


@K.model
def tall_glass(high=.148, r=.048, foot=.036):
    """Tall glass with facets at the foot and a blue sticker. Clear glass is drawn pale and solid."""
    pale = K.material('glass_pale_counter', (.66, .67, .66), .12)
    wall = [(0, .0004), (foot-.002, 0), (foot, .002), (foot+.62*(r-foot), .092), (r, high-.001), (r-.0008, high),
            (r-.0022, high-.0002), (foot+.62*(r-foot)-.0035, .092), (foot-.004, .012), (0, .012)]
    sticker = K.revolve('sticker', [(0, 0), (.0085, 0), (.0085, .0006), (0, .0006)], K.material('sticker_blue', (.20, .46, .56), .6), 20)
    return [K.revolve('glass', wall, pale, 36), K.move(sticker, (0, -.0462, .118), (87, 0, 0))]


@K.model
def bowls_askew(n=56):
    """Two of the grey bowls of whiteboard_office.py, the upper one lying askew (25 degrees) in the lower, in one piece: nobody touches them."""
    mat = K.material('nest_grey', GREY, .55)
    k = (0, 2, 3, 4, 6, 9, 13, 17)
    out = [OUT[i] for i in k]+[(.0843, .0720), (.0837, HIGH), (.0845-THICK+.0008, HIGH), (.0845-THICK, .0718)]
    inner = [(r-THICK*(1+.5*max(0., (.035-z)/.035)), z+max(0., (.030-z)/.030)*.0018) for r, z in (OUT[i] for i in (13, 9, 6))]
    low, up = (K.revolve(q, out+inner+[(.0560, .0135), (.0360, .0058), (0, .0045)], mat, n) for q in ('low', 'up'))
    from mathutils import Matrix, Vector
    v = Vector((-.3679, .2378, 0))
    up.data.transform(Matrix.Translation((.0022, .0018, .0984)) @ Matrix.Rotation(v.length, 4, v.normalized()) @ Matrix.Translation((0, 0, -HIGH)))
    return [low, up]


@K.model
def blue_on_sand(r=.068, high=.096):
    """A blue bowl in a sand-coloured one."""
    s = r/.0845
    a = [(0, 0), (.028, 0), (.030, .001), (.048, .012), (.060, .030), (.0655, .050), (.0675, .068), (.0655, .068), (.0450, .0350), (0, .0220)]
    b = [(0, .0240), (.0430, .0370), (.0645, .0690), (.0672, .0800), (r, high-.001), (r-.0008, high), (r-.0028, high-.0005),
         (r-.0060, .0800), (.0520, .0560), (.0360, .0400), (0, .0300)]
    return [K.revolve('sand', a, K.material('sand_bowl', (.56, .54, .46), .5), 48), K.revolve('blue', b, K.material('blue_bowl', (.265, .290, .56), .35), 48)]


@K.model
def coiled_cable(r=.0024):
    """Black cable tied into a bundle, its small plug lying before it towards -y; the bundle's length along y."""
    black, tin = K.material('cable_black', (.025, .025, .028), .5), K.material('cable_plug', (.55, .55, .55), .35, .8)
    rng, line = np.random.default_rng(7), []
    for i in range(7):
        a, b, z = rng.uniform(.036, .052), rng.uniform(.012, .024), .0030+.0052*(i % 4)
        off = rng.uniform(-.006, .006, 2)
        line += [(off[0]+b*sin(q), off[1]+a*cos(q), z+.0012*sin(3*q)) for q in np.linspace(.2, 2*pi-.4, 12)]
    line += [(-.004, -.050, .006), (-.010, -.064, .0032), (-.022, -.078, .0032)]
    parts = [K.sweep('cable', K.smooth(line, 2), K.circle(r, 6), black, up=(.3, .2, 1))]
    parts += [K.sweep('tie',
                      K.smooth([(.026*cos(q), .004*sin(2*q), .0125+.0118*sin(q)) for q in np.linspace(0, 2*pi*.97, 14)], 2),
                      K.circle(.0016, 6), black, up=(0, 1, 0))]
    return parts+[K.move(K.box('plug', (-.0040, -.024, 0), (.0040, 0, .0070), black, .0012, 1), (-.0225, -.0785, .0002), (0, 0, -25)),
                  K.move(K.box('pin', (-.0030, -.031, .0020), (.0030, -.0242, .0050), tin), (-.0225, -.0785, .0002), (0, 0, -25))]


@K.model
def red_mug_and_tape(dx=.050, dy=-.125):
    """White mug, red inside, with a red handle (towards -x), and a small roll of tape beside it."""
    white, red = K.material('mug_white_counter', (.82, .81, .79), .4), K.material('mug_red_counter', (.62, .05, .06), .4)
    clear, yellow = K.material('tape_clear', (.70, .70, .64), .3), K.material('tape_yellow', (.66, .54, .12), .5)
    mug = K.revolve('mug', [(0, 0), (.037, 0), (.039, .002), (.0405, .094), (.0400, .0950), (.0375, .0945), (.036, .006), (0, .006)], white, 40)
    K.paint(mug, red, lambda c, n: np.hypot(c.x, c.y) < .0385 and c.z > .005)
    grip = K.sweep('handle',
                   K.smooth([(-.0390, 0, .078), (-.058, 0, .074), (-.064, 0, .050), (-.056, 0, .026), (-.0385, 0, .020)], 4),
                   [(.006, .004), (-.006, .004), (-.006, -.004), (.006, -.004)], red, up=(0, 1, 0))
    return [mug, grip,
            K.move(K.revolve('tape', [(.014, 0), (.030, 0), (.030, .012), (.014, .012)], yellow, 32), (dx, dy, .0002)),
            K.move(K.box('cutter', (.020, -.018, 0), (.046, .018, .013), clear, .002, 1), (dx, dy, .0002), (0, 0, 200))]


@K.model
def red_chair(ground=-.760, seat=-.268, top=.060):
    """Red shell chair with a black cushion, facing -x; the origin is the middle of the seat at the height of the arm's base."""
    red, black = K.material('chair_red', (.50, .055, .030), .45), K.material('chair_cushion', (.045, .045, .050), .9)
    steel = K.material('board_steel', (.62, .62, .62), .3, .8)
    shell = K.extrude('shell', K.rounded_rect((-.225, -.225), (.215, .225), .10, 6), seat-.030, seat-.0002, red, .010, 2)
    cushion = K.extrude('cushion', K.rounded_rect((-.205, -.200), (.170, .200), .09, 6), seat, seat+.028, black, .010, 2)
    loops = []
    for z, w, x in ((seat-.02, .20, .195), (seat+.06, .215, .215), (seat+.16, .210, .232), (top-.07, .180, .248), (top-.02, .130, .256), (top, .060, .259)):
        y = np.linspace(-1, 1, 9)
        f, b = [(x-.030*q*q, w*q, z) for q in y], [(x+.012-.030*q*q, w*q, z) for q in y[::-1]]
        loops.append(f+b)
    legs = [K.sweep(f'leg_{i}', [(sx*.13, sy*.13, seat-.0305), (sx*.21, sy*.21, ground+.0040)], K.circle(.010, 8), steel,
                    up=(1, 0, 0)) for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)))]
    return [shell, cushion, K.loft('back', loops, red), *legs]


@K.model
def office_cams(up=.0474):
    """DROID's two room cameras on their arms, as they stood on 2 November; everything else stood `up` lower that day, so place this with the room."""
    return _camera('camera_left', (.193, .503, .391+up), (.6439, -.7429, -.1828), (-.756, -.654, -.004),
                   ((-.10, .43), (-.12, .43)))+_camera('camera_right', (.157, -.487, .427+up), (.4457, .8934, -.0565),
                   (.895, -.446, .0), ((-.10, -.43), (-.12, -.43)))
