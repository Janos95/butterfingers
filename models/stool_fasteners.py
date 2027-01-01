"""Models for rough tasks from real videos. Sizes and where they come from stand with each model; nothing of the films is in here."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K


@K.model
def stool_plain_table(size=(1.2, .8), top=(.62, .63, .65), rough=.45, ground=-.74):
    """A plain table, top at z = 0, middle at the origin."""
    x, y = size
    m, leg = K.material('stool_table', top, rough), K.material('stool_leg', (.35, .36, .38), .5)
    parts = [K.box('top', (-x/2, -y/2, -.025), (x/2, y/2, 0), m, .002, 2)]
    parts += [K.box(f'leg_{i}', (a*(x/2-.06)-.025, b*(y/2-.06)-.025, ground), (a*(x/2-.06)+.025, b*(y/2-.06)+.025, -.0251),
                    leg) for i, (a, b) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))]
    return K.cut_up(parts, .2)


@K.model
def plain_room(wall=(.78, .78, .76), floor=(.45, .43, .41), ground=-.74, half=2.4, height=1.9):
    """Four plain walls, floor, ceiling, lamps."""
    from models.room import lamps
    w, f = K.material('stool_wall', wall, .85), K.material('stool_floor', floor, .6)
    h, t = half, .1
    parts = [K.box('floor', (-h-t, -h-t, ground-t), (h+t, h+t, ground), f), K.box('ceiling', (-h-t, -h-t, height), (h+t, h+t, height+t), w),
             K.box('wall_0', (-h-t, -h, ground), (-h, h, height), w), K.box('wall_1', (h, -h, ground), (h+t, h, height), w),
             K.box('wall_2', (-h-t, -h-t, ground), (h+t, -h, height), w), K.box('wall_3', (-h-t, h, ground), (h+t, h+t, height), w)]
    return K.cut_up(parts)+lamps([(-1.1, 0.), (0., -1.), (0., 1.), (1.1, 0.)], height)


# --- t15: round metal stool upside down, its four small spacers (HoloAssist z082, 150 to 166 s). Sizes from one picture each, seat 320 mm as the maker says, so .87 mm a pixel (+-5 %):
# tube 19 wide, hole 5 (+-.7) at 114 from the middle, spacer 19 across, 17 high at its horns, 14 in the saddle, cup 13 wide, screw 22 long with a head of 8.3.
TUBE, TALL = .0098, .0090                                 # half width and half height of the bar's oval
BAR, HOLE_AT, HOLE = .0310, .114, .0050                   # height of the bar's axis above the table, holes from the middle, their width


def _oval(a, b, n=32, turn=0.):
    return [(a*cos(2*pi*(k+turn)/n), b*sin(2*pi*(k+turn)/n)) for k in range(n)]


def _leg_path(end=.450):
    """Half a frame: from the middle along x, a bend beyond the seat, up and a little outwards."""
    p = [(x, 0, BAR) for x in (0., .03, .06, .085, .095, .1045, .1095, .114, .1185, .1235, .133, .150, .164)]
    lean, r = radians(84), .032
    p += [(.164+r*sin(lean*i/8), 0, BAR+r*(1-cos(lean*i/8))) for i in range(1, 9)]
    x, z = p[-1][0], p[-1][2]
    n = 9
    return p+[(x+(end-z)*i/n*cos(lean)/sin(lean), 0, z+(end-z)*i/n) for i in range(1, n+1)]


@K.model
def stool_stool():
    """The stool, seat down on the table, legs up. Bars hollow under the four holes."""
    white, seat, steel = K.material('stool_white', (.90, .90, .89), .30), K.material('stool_seat', (.90, .88, .83),
                                    .35), K.material('stool_bolt', (.62, .63, .65), .3, .8)
    disc = K.revolve('seat',
                     [(0, 0), (.150, 0), (.157, .003), (.160, .009), (.160, .0205), (.158, .0215), (.156, .0205), (.1535, .010), (.148, .006), (0, .006)],
                     seat, 96)
    for k in range(8):
        a = radians(22.5+45*k+(4 if k % 2 else -4))
        c = K.move(K.revolve('collar', [(0, .001), (.0185, .001), (.0185, .0085), (.0175, .0095), (0, .0095)], seat, 32), (.087*cos(a), .087*sin(a), 0))
        disc = K.join(disc, c)
        K.cut(disc, K.move(K.revolve('hole', [(0, -.01), (.0150, -.01), (.0150, .02), (0, .02)], seat, 32), (.087*cos(a), .087*sin(a), 0)))
    frame = None
    for k in range(4):
        leg = K.sweep('leg', _leg_path(), _oval(TUBE, TALL, 32), white, up=(0, 1, 0))
        K.cut(leg, K.sweep('inside', [(HOLE_AT-.022, 0, BAR), (HOLE_AT, 0, BAR), (HOLE_AT+.022, 0, BAR)],
                           _oval(TUBE-.0015, TALL-.0015, 32), white, up=(0, 1, 0)))
        K.cut(leg, K.move(K.revolve('bore', [(0, BAR), (HOLE/2, BAR), (HOLE/2, BAR+.02), (0, BAR+.02)], white, 32), (HOLE_AT, 0, 0)))
        K.move(leg, rot=(0, 0, 90*k))
        frame = leg if frame is None else K.join(frame, leg)
    frame.name = 'frame'
    bolt = K.revolve('bolt', [(0, .0055), (.0050, .0055), (.0050, BAR+TALL-.001), (.0085, BAR+TALL-.001),
                              (.0085, BAR+TALL+.0018), (.0070, BAR+TALL+.0030), (0, BAR+TALL+.0030)], steel, 32)
    return [disc, frame, bolt]


SPACER = dict(r=.0095, cup=.0066, floor=.0040, saddle=.0140, bore=.0025)


@K.model
def stool_spacer():
    """White plastic spacer: a cup with a hole of 5 in its bottom, underneath a saddle for the bar. z = 0 is the top of the bar it stands on."""
    m = K.material('stool_plastic', (.93, .93, .91), .4)
    s = SPACER
    low = -.0052
    rings = [low+(s['saddle']-.0012-low)*i/5 for i in range(6)]
    b = K.revolve('spacer', [(s['bore'], low), *[(s['r'], z) for z in rings], (s['r']-.0010, s['saddle']),
                             (s['cup']+.0006, s['saddle']), (s['cup'], s['saddle']-.0008), (s['cup'], s['floor']),
                             (s['bore'], s['floor'])], m, 48)
    K.cut(b, K.sweep('bar', [(-.02, 0, -TALL), (0, 0, -TALL), (.02, 0, -TALL)], _oval(TUBE+.0002, TALL, 64), m, up=(0, 1, 0)))
    return [b]


@K.model
def stool_screw(r=.0019, long=.0190):
    """Pan head 8.3, shaft 3.8, 22 long, pointed. z = 0 under the head."""
    m = K.material('stool_screw', (.60, .60, .62), .3, .85)
    b = K.revolve('screw', [(0, -long), (.0006, -long+.0004), (.0013, -long+.0025), (r, -long+.0050), (r, -long+.0080),
                            (r, -long+.0110), (r, -long+.0140), (r, -.0010), (r, 0), (.00415, 0), (.00415, .0010),
                            (.0034, .0021), (.0020, .0026), (0, .0026)], m, 24)
    K.cut(b, K.box('slot_x', (-.0022, -.0005, .0012), (.0022, .0005, .004), m))
    K.cut(b, K.box('slot_y', (-.0005, -.0022, .0012), (.0005, .0022, .004), m))
    return [b]


# --- t50: blue notebook, yellow tray and its black sleeve (HiFi-UMI pick_up_the_office_supplies..., 0080_510). One fit of three head and three wrist pictures (.6 pixels) and ratios to the notebook, which is an A5 one
# (width 141 to 145 +-15 at the table's height; ratio of its sides 1.4; 12 thick by the jaws' gap): tray 182 wide, sleeve 194 wide and about 240 long, the tray stands out of it by 186.
@K.model
def blue_notebook(size=(.148, .213), thick=.013):
    """Hard cover of blue imitation leather, pages 3 back from its edges, spine on the left; middle at the origin, z = 0 its underside."""
    x, y = size
    blue, page, ink = K.material('stool_blue', (.33, .53, .66), .6), K.material('stool_page', (.90, .88, .80),
            .8), K.material('stool_ink', (.16, .32, .44), .6)
    c = .0018
    parts = [K.box('pages', (-x/2+.002, -y/2+.003, c-.0002), (x/2-.003, y/2-.003, thick-c+.0002), page)]
    for n, z0 in (('under', 0), ('upper', thick-c)):
        parts.append(K.extrude(n, K.subdivide(K.rounded_rect((-x/2, -y/2), (x/2, y/2), .004, 4), .012), z0, z0+c, blue))
    parts.append(K.box('spine', (-x/2, -y/2+.0005, .0012), (-x/2+.003, y/2-.0005, thick-.0012), blue))
    b = parts[0]
    for q in parts[1:]: b = K.join(b, q)
    b.name = 'notebook'
    title = [K.box(f'letter_{i}', (-.022+.0056*i, .045, thick),
                   (-.022+.0056*i+.0036, .045+(.0075 if i in (2, 4, 5, 7) else .0052), thick+.00015),
                   ink) for i in range(8)]
    return [b, *title]


@K.model
def notebook_tray(wide=.182, long=.245, high=.052, front=.048, t=.0025):
    """Yellow drawer of stiff card, open on top; its front at y = 0, a thumb hole in the front wall."""
    yellow, brown = K.material('stool_yellow', (.90, .74, .10), .5), K.material('stool_brown', (.32, .22, .15), .7)
    w = wide/2
    b = K.box('tray', (-w, 0, 0), (w, long, high), yellow)
    K.cut(b, K.box('room', (-w+t, t, t), (w-t, long-t, .2), yellow))
    K.cut(b, K.box('low', (-w-.01, -.01, front), (w+.01, t+.0001, .2), brown))
    K.cut(b, K.move(K.extrude('thumb', K.circle(.011, 24), -.01, .01, brown), (0, 0, front), (90, 0, 0)))
    b = K.paint(b, brown, lambda c, n: c.y < .0002)
    K.bisect(b, np.array([-w, 0, 0]), np.array([w, long, high]), .04)
    return [b]


@K.model
def notebook_sleeve(wide=.194, long=.240, high=.062, t=.0025):
    """Black sleeve that slides over the drawer, open in front (y = 0) and below; grey cloth on its roof."""
    black, grey, dark = K.material('stool_black', (.045, .05, .065), .5), K.material('stool_cloth', (.33, .36, .37),
                                   .9), K.material('stool_edge', (.02, .02, .03), .6)
    w = wide/2
    b = K.box('sleeve', (-w, 0, 0), (w, long, high), black)
    K.cut(b, K.box('room', (-w+t, -.01, -.01), (w-t, long-t, high-t), black))
    K.bisect(b, np.array([-w, 0, 0]), np.array([w, long, high]), .04)
    return [b, K.box('cloth', (-w+.006, .002, high), (w-.006, .150, high+.0006), grey),
            K.box('band', (-w+.006, .154, high), (w-.006, .157, high+.0008), dark)]


# --- ceramic cartridge of a kitchen tap (Delta RP73000; YouTube chnBmWqY2VM, 102 to 150 s, CC BY). Only small pictures of the film were to be had: thumb and body give 10 px a mm, body 35 across and 30 long,
# three pins 2 long and 2.7 to 3 thick at -11, 0 and +11 mm across it; shops list 57 to 60 for the whole length. Tap: tube 46, its side housing 43, axis 62 above the counter, rim 27 before the tube.
CART = dict(r=.0175, long=.030, whole=.057, pin=.0015, out=.0020, ring=.0140, pins=(0, 58, -58), stem=12)
BORE = dict(r=.0178, pin=.00175, bottom=-.012, step=-.042, rim=-.050, z=.062)
PORTS = ((-.0035, .0080, .0150, .0066), (-.0045, -.0005, .0150, .0066), (-.0020, -.0088, .0090, .0060))     # middle x, y, length, width


def _slot(p, more=0.):
    x, y, a, b = p
    return K.rounded_rect((x-a/2-more, y-b/2-more), (x+a/2+more, y+b/2+more), b/2+more-1e-5, 8)


@K.model
def tap_cartridge():
    """Black cartridge, z = 0 its rear face, pins below it, metal stem on top (10 by 9, turned 12 degrees against the body, stiff)."""
    c = CART
    black, blue, steel, dark = K.material('stool_black_plastic', (.035, .035, .04), .45), K.material('stool_seal',
            (.10, .10, .62), .5), K.material('stool_stem', (.70, .70, .71), .3, .8), K.material('stool_port',
            (.01, .01, .012), .8)
    r, h = c['r'], c['long']
    b = K.revolve('cartridge',
                  [(0, 0), (r-.0006, 0), (r, .0006), *[(r, .0006+(h-.0012)*i/5) for i in range(1, 5)], (r, h-.0006), (r-.0006, h), (0, h)],
                  black, 96)
    for p in PORTS: K.cut(b, K.extrude('port', _slot(p), -.01, .006, dark))
    for a in c['pins']:
        x, y = c['ring']*cos(radians(a)), c['ring']*sin(radians(a))
        b = K.join(b, K.move(K.revolve('pin',
                                       [(0, -c['out']), (c['pin']-.0003, -c['out']), (c['pin'], -c['out']+.0003), (c['pin'], .001), (0, .001)],
                                       black, 32), (x, y, 0)))
    s = K.box('stem', (-.005, -.0045, h-.001), (.005, .0045, c['whole']), steel, .0006, 2)
    b = K.join(b, K.move(s, rot=(0, 0, c['stem'])))
    b.name = 'cartridge'
    ring = [K.move(K.extrude(f'seal_{i}', _slot(p, .0012), 0, .0003, blue), (0, 0, -.00002)) for i, p in enumerate(PORTS)]
    for q, p in zip(ring, PORTS): K.cut(q, K.extrude('port', _slot(p), -.01, .01, blue))
    return [b, *ring]


@K.model
def tap():
    """Brushed tap on its foot at the origin, bore open towards -y; the neck goes up and is cut off at 420."""
    g = BORE
    steel, dark = K.material('stool_brushed', (.60, .57, .53), .35, .85), K.material('stool_brass', (.16, .12, .10), .6, .3)
    z = g['z']
    R = .023
    b = K.revolve('tap', [(0, 0), (.0290, 0), (.0290, .004), (.0275, .006), (.0275, .012), (.0255, .014), (.0255, .018),
                          (R, .020), (R, .045), (R, .080), (R, .125), (.0215, .128), (.0160, .131), (.0160, .20),
                          (.0160, .28), (.0160, .35), (.0160, .42), (0, .42)], steel, 96)
    turn = lambda q: K.move(K.move(q, rot=(90, 0, 0)), (0, 0, z))          # model z -> world -y, model y -> world z
    b = K.join(b, turn(K.revolve('housing',
                                 [(0, .002), (.0215, .002), (.0215, .030), (.0215, -g['rim']-.0006), (.0209, -g['rim']), (0, -g['rim'])],
                                 steel, 96)))
    lo, st, hi = -g['bottom'], -g['step'], -g['rim']
    r = g['r']
    K.cut(b, turn(K.revolve('bore',
                            [(0, lo), (r, lo), *[(r, lo+(st-lo)*i/5) for i in range(1, 5)], (r, st), (.0188, st+.001), (.0188, hi+.01), (0, hi+.01)],
                            dark, 96)))
    for a in CART['pins']:
        x, y = CART['ring']*cos(radians(a)), CART['ring']*sin(radians(a))
        K.cut(b, turn(K.move(K.revolve('hole', [(0, lo-.003), (g['pin'], lo-.003), (g['pin'], lo+.005), (0, lo+.005)], dark, 32), (x, y, 0))))
    for p in PORTS: K.cut(b, turn(K.extrude('port', _slot(p, -.0003), lo-.007, lo+.005, dark)))
    return [b]


# --- clear sorting box with loose cross pieces (TacVerse XTac-UMI-G1 insert-divider, episode 230). Stereo pair of the head camera, the distance of its eyes (93.5) from the recorded places of the hands:
# rim 222 x 149, three columns of 74 to 76, cross pieces at half depth, label under the floor 37 to 54 below the rim. Wrist picture (1.2 to 1.3 pixels a mm): beads at the ends of a piece 4 wide, hubs 8 to 9.
SORT = dict(wide=.222, deep=.149, high=.048, floor=.002, column=.0752, web=.0016, top=.045, hub=.0044, hub_y=.0044,
            pocket=.0020, pocket_y=.0023, neck_y=.00105)
CROSS = dict(half=.0365, bead=.0013, bead_y=.0020, thick=.0015, high=.042)


def _cross(half=None, shrink=0.):
    """Outline of a cross piece seen from above, counter-clockwise: a thin web with a T at both ends."""
    c = CROSS
    h, b, w, t = (half or c['half'])-shrink, c['bead']-2*shrink*0, c['bead_y']-shrink, c['thick']/2-shrink
    i = h-b+shrink
    xs = [i*(-1+2*k/8) for k in range(9)]
    return [(x, -t) for x in xs]+[(i, -w), (h, -w), (h, w), (i, w)]+[(x, t) for x in xs[::-1]]+[(-i, w), (-h, w), (-h, -w), (-i, -w)]


@K.model
def clear_cross():
    """Clear cross piece, 73 long, web 1.5, beads 4 wide, 42 high; z = 0 its lower edge, which is rounded off by .3."""
    m = K.material('stool_clear', (.90, .93, .92), .25, clear=.80)
    c = CROSS
    zs = [.0005]+[.0005+(c['high']-.0008)*k/5 for k in range(1, 6)]
    loops = [[(x, y, 0.) for x, y in _cross(shrink=.0003)]]+[[(x, y, z) for x, y in _cross()] for z in zs]+[[(x, y,
               c['high']) for x, y in _cross(shrink=.0003)]]
    return [K.loft('cross', loops, m)]


@K.model
def shape_sorter_box():
    """Smoky clear box, lid open behind it, two long dividers with hubs at half depth, a cross piece in the left column, none in the middle and right one. Origin: middle of the bottom, front at -y."""
    s = SORT
    smoke, clear, dark = K.material('stool_smoke', (.66, .72, .66), .2, clear=.88), K.material('stool_clear',
            (.90, .93, .92), .25, clear=.80), K.material('stool_latch', (.10, .12, .11), .4)
    x, y, h, t = s['wide']/2, s['deep']/2, s['high'], .0018
    b = K.extrude('tray', K.subdivide(K.rounded_rect((-x, -y), (x, y), .010, 6), .02), 0, h, smoke)
    K.cut(b, K.extrude('room', K.subdivide(K.rounded_rect((-x+t, -y+t), (x-t, y-t), .0085, 6), .02), s['floor'], .2, smoke))
    parts = [b]
    e = y-t-.0003
    w, H, V, p, q, n = s['web']/2, s['hub'], s['hub_y'], s['pocket'], s['pocket_y'], s['neck_y']
    side = [(w, -V), (H, -V), (H, -n), (w+p, -n), (w+p, -q), (w, -q), (w, q), (w+p, q), (w+p, n), (H, n), (H, V), (w, V)]
    line = [(w, -e+(e-V)*k/4) for k in range(4)]+side+[(w, V+(e-V)*k/4) for k in range(1, 5)]
    outline = line+[(-a, -c) for a, c in line]
    for k in (-1, 1): parts.append(K.move(K.extrude(f'long_{k}', outline, s['floor']+.0001, s['top'], clear), (k*s['column']/2, 0, 0)))
    c = CROSS
    left, right = -x+t+.0004, -s['column']/2-w-.0003
    mid, half = (left+right)/2, (right-left)/2
    parts.append(K.move(K.extrude('piece', _cross(half), s['floor']+.0001, s['floor']+c['high'], clear), (mid, 0, 0)))
    parts.append(K.box('latch', (-.020, -y-.012, h-.018), (.020, -y-.0002, h-.004), dark, .002, 2))
    lid = K.extrude('lid', K.subdivide(K.rounded_rect((-x, .0), (x, .146), .010, 6), .02), -.007, 0, smoke)
    K.cut(lid, K.extrude('hollow', K.subdivide(K.rounded_rect((-x+t, t), (x-t, .146-t), .0085, 6), .02), -.0052, .1, smoke))
    parts.append(K.move(lid, (0, y+.0010, h-.001), (-14, 0, 0)))
    return parts


# --- white hand mixer standing on its heel, two wire beaters (HD-EPIC P05-20240425-201444, 263 to 274 s). Scale from the housing, 75 wide and 211 long as shops state for this maker's mixers (+-6 %):
# holes 32 to 35 apart, 31 below the top, 12 to 13 wide at the mouth, round and six-sided marks around them; shank 70 (+-8) long, 11 thick, narrower towards its tip with small fins; collar 27 to 31 across;
# bare rod 65 to 77, hub 18, cage some 80 long and 52 across, four wires. Not seen: the inside of the holes (depth of the drive, number of its slots, bevels, play).
BEAT = dict(shank=.070, r=.0054, neck=.034, neck_r=.0038, tip=.012, tip_r=.0028, fin=(.012, .022), fin_r=.0052, fin_w=.0008,
            collar=.003, rod=.0021, hub=(.143, .161), cage=.026, wire=.0011, end=.236)
MIX = dict(wide=.0375, tall=.211, hole_x=.016, hole_z=.180, r=.0058, drive=.048, deep=.060, sleeve=.0042, slot_r=.0056, slot_w=.0013, bottom=.0725)


@K.model
def mixer_beater(six=False):
    """A wire beater along z, tip of the shank at z = 0, cage up; fins and wires at 0, 90, 180, 270 degrees. Collar round or six-sided."""
    c = BEAT
    white, steel = K.material('stool_shank', (.88, .89, .90), .35), K.material('stool_wire', (.62, .63, .65), .25, .85)
    b = K.revolve('beater', [(0, 0), (c['tip_r']-.0006, 0), (c['tip_r'], .0006), (c['tip_r'], c['tip']-.001),
                             (c['neck_r'], c['tip']), (c['neck_r'], .022), (c['neck_r'], c['neck']-.0016),
                             (c['r'], c['neck']), (c['r'], .046), (c['r'], .058), (c['r'], c['shank']+.001),
                             (0, c['shank']+.001)], white, 40)
    lo, hi = c['fin']
    w = c['fin_w']
    for a in (0, 90):                                                                   # fins with a slanted front edge, as in the film: they turn themselves into the slots
        b = K.join(b, K.move(K.loft('fin', [[(-x, -y, z), (x, -y, z), (x, y, z),
                (-x, y, z)] for x, y, z in ((c['fin_r']-.0010, .00015, lo), (c['fin_r'], w, lo+.0030),
                (c['fin_r'], w, hi))], white), rot=(0, 0, a)))
    s = c['shank']
    e = s+c['collar']
    b = K.join(b, K.move(K.extrude('collar', K.circle(.0112, 6), s, e, white, .0005, 2),
                         rot=(0, 0, 30)) if six else K.revolve('collar',
                         [(0, s), (.0136, s), (.0140, s+.0004), (.0140, e-.0004), (.0136, e), (0, e)], white, 48))
    h0, h1 = c['hub']
    n = 6
    b = K.join(b, K.revolve('rod', [(0, e-.001), *[(c['rod'], e-.001+(h0-e+.002)*i/n) for i in range(n+1)], (0, h0+.001)], steel, 20))
    b = K.join(b, K.revolve('hub',
                            [(0, h0), (.0045, h0), (.0050, h0+.0005), (.0050, h0+.008), (.0066, h0+.009), (.0070, h0+.013), (.0050, h1), (0, h1)],
                            white, 32))
    R = c['cage']
    path = K.smooth([(.004, h0+.0115), (.012, h0+.0125), (.0205, h0+.020), (R, h0+.032), (R, h0+.050),
                                    (R, h0+.068), (.018, h0+.084), (.008, h0+.091), (.0005, h0+.092)], 3)
    for k in range(4):
        q = K.sweep('wire', [(p[0], .00001*k, p[1]+.0002*(k % 2)) for p in path], K.circle(c['wire'], 8), steel, up=(0, 1, 0))
        b = K.join(b, K.move(q, rot=(0, 0, 90*k)))
    b = K.join(b, K.revolve('end', [(0, h0+.0885), (.0022, h0+.0895), (.0026, h0+.092), (.0022, h0+.0945), (0, h0+.0955)], steel, 16))
    b.name = 'beater'
    return [b]


@K.model
def white_mixer():
    """White hand mixer on its heel, face with the holes at y = 0 towards -y, handle behind. Left hole (-x) with a round mark, right hole with a six-sided one; a grey lid between and below them."""
    m = MIX
    white, grey, dark, mark = K.material('stool_housing', (.86, .87, .88), .35), K.material('stool_lid',
            (.36, .38, .41), .5), K.material('stool_bore', (.05, .05, .055), .7), K.material('stool_mark', (.66, .68, .70),
            .45)
    W, T = m['wide'], m['tall']
    front = [(-W+.004, 0), (-.017, 0), (0, 0), (.017, 0), (W-.004, 0)]+[(W,
              .004+(T-W-.004)*i/6) for i in range(7)]+[(W*cos(pi*k/24), T-W+W*sin(pi*k/24)) for k in range(1, 24)]+[(-W,
              T-W-(T-W-.004)*i/6) for i in range(7)]
    side = [(0, 0), (.110, 0), (.146, .030), (.150, .060), (.146, .100), (.150, .135), (.152, .165), (.146, .195), (.128, T+.01), (0, T+.01)]
    hole = [(.050, .034), (.098, .034), (.112, .046), (.114, .080), (.110, .118), (.098, .130), (.052, .130), (.044, .120), (.044, .044)]
    lines = lambda name, o, a, b, mat: K.loft(name, [[(x, y, z) for y, z in o] for x in np.linspace(a, b, 6)], mat)
    b = lines('mixer', K.subdivide(side, .025), -W-.01, W+.01, white)
    K.cut(b, lines('window', K.subdivide(hole, .025), -W-.02, W+.02, white))
    o = K.extrude('around', front, -.05, .2, white, axes='xzy')
    b = _within(b, o)
    turn = lambda q, x, z: K.move(K.move(q, rot=(90, 0, 0)), (x, 0, z))                # model z -> -y, model y -> z
    r, d, e, f = m['r'], -m['drive'], -m['deep'], -m['bottom']
    for x, six, at in ((-m['hole_x'], False, 45), (m['hole_x'], True, 0)):
        K.cut(b, turn(K.move(K.extrude('mark', K.circle(.0098, 6), -.0008, .01, mark),
                             rot=(0, 0, 30)) if six else K.revolve('mark',
                             [(0, -.0008), (.0088, -.0008), (.0088, .01), (0, .01)], mark, 48), x, m['hole_z']))
        K.cut(b, turn(K.revolve('bore', [(0, d), (r, d), (r, d*.75), (r, d*.5), (r, d*.25), (r, .01), (0, .01)], dark, 48), x, m['hole_z']))
        K.cut(b, turn(K.revolve('sleeve', [(0, f), (.0034, f), (.0034, e), (m['sleeve'], e), (m['sleeve'], d-.0010),
                (m['sleeve']+.0011, d+.0001), (m['sleeve']+.0011, d+.001), (0, d+.001)], dark, 40), x, m['hole_z']))
        for p, q in ((m['slot_r'], m['slot_w']), (m['slot_w'], m['slot_r'])):
            K.cut(b, turn(K.move(K.extrude('slot', [(-p, -q), (p, -q), (p, q), (-p, q)], e, d+.0011, dark), rot=(0, 0, at)), x, m['hole_z']))
    lid = turn(K.revolve('lid', [(0, -.001), (.0098, -.001), (.0098, .0002), (.0094, .0006), (0, .0006)], grey, 40), 0, .1545)
    b.name = 'mixer'
    return [b, lid]


def _within(a, b):
    """a inside b"""
    import bpy
    b.data.materials.clear()
    for m in a.data.materials: b.data.materials.append(m)
    K._apply(a, 'BOOLEAN', object=b, operation='INTERSECT', solver='EXACT')
    bpy.data.objects.remove(b)
    assert K._tight(a) and K.volume(a) > 1e-4
    return a


# --- foam slippers with one wide strap (RoboMIND 2.0 Agilex, insert_blue_slippers_together_front_up). Sizes from the outside camera with its depth and the wrist cameras, +-6 %.
# Every row along the length, from the heel: place, half width, underside, rim. mm.
SOLE = np.array([[0, 11, 12, 27], [2, 19, 9, 30], [6, 26.5, 7, 31], [13, 32.5, 5.5, 30.5], [24, 35.3, 4, 29.5],
                 [40, 37.3, 2.2, 28], [60, 37.8, .8, 26.8], [85, 39.3, 0, 26], [110, 42.6, 0, 25.5], [135, 47, .2, 25.5],
                 [158, 50, .8, 26.2], [180, 50.8, 3.8, 28.6], [200, 49.6, 9, 32], [218, 46, 14.5, 35.5],
                 [234, 40, 21, 39.5], [247, 32, 27, 43.5], [257, 23.5, 32, 47], [264, 14.5, 36.5, 49.5],
                 [268, 7, 41, 49.5]])*1e-3
LONG, RIM, DEEP = .268, .009, .005                         # length, width of the rim, depth of the footbed under it
STRAP = dict(rear=(.106, .133), front=(.222, .205), top=(.073, .058), wall=.0042, bulge=.0032)   # rear and front edge (at the sole, at the crest), height of the crest above the table at both, thickness, how far it stands out beyond the sole


def _sole(s):
    w, a, b = (float(np.interp(s, SOLE[:, 0], SOLE[:, k])) for k in (1, 2, 3))
    if s < .045: w = .0375*(1-((.045-s)/.0452)**2.3)**(1/2.3)                           # round heel
    if s > .210: w = .0478*(1-((s-.210)/.0582)**2.1)**(1/2.1)                           # round toe
    return [w, a, b]


@K.model
def slipper(left=1):
    """One slipper: underside at z = 0, heel at x = 0, toe towards +x (curled up), strap over the front half with a window on each side."""
    foam = K.material('stool_foam', (.86, .69, .65), .55)
    def bend(s): return .0035*left*sin(pi*min(1, max(0, (s-.06)/.208)))                # the front bows a little to the inside
    S = [0, .0008, .002, .004, .0065, .0095, .013, .018, .024, .031, *np.linspace(.040, .220, 19), .228, .236, .243, .249,
         .2545, .259, .2625, .265, .2668, .2678, LONG]
    loops = []
    for s in S:
        w, a, b = _sole(s)
        h = b-a
        c = bend(s)
        k = min(1, w/.02)
        half = [(w-.0075*k, a), (w-.0030*k, a+.0025*k), (w-.0008*k, a+.007*k), (w, a+.45*h), (w-.0015*k, a+.62*h),
                (w-.0010*k, b-.003*k), (w-.0030*k, b-.0005*k), (w-.0050*k, b)]
        n = 6
        q = half[-1][0]
        p = half[0][0]
        ring = half+[(q-2*q*i/n, b) for i in range(1, n)]+[(-y, z) for y, z in half[::-1]]+[(-p+2*p*i/n, a) for i in range(1, n)]
        loops.append([(s, c+y, z) for y, z in ring])
    b = K.loft('slipper', loops, foam)
    bed = []                                                                            # the footbed: rim left all around
    for s in np.r_[np.array([.0092, .0105, .0135, .018, .025]), np.linspace(.035, .235, 21), .243, .249, .2535, .2565, .2585]:
        w = _sole(s)[0]-RIM
        if s < .045: w = .0285*(1-((.045-s)/.0362)**2.2)**(1/2.2)
        if s > .210: w = .0388*(1-((s-.210)/.0490)**2.1)**(1/2.1)
        z, c = _sole(s)[2], bend(s)
        n = 6
        bed.append([(s, c-w+2*w*i/n, z-DEEP+(.0015 if i in (0, n) else 0)) for i in range(n+1)]+[(s, c+w*1.03-2.06*w*i/n, z+.01) for i in range(n+1)])
    b = K.cut(b, K.loft('bed', bed, foam))
    def arch(u, inner, m=26):
        """points of the strap across the foot at u = 0 (rear edge) to 1 (front edge)"""
        p = []
        for i in range(m+1):
            t = pi*(i-m/2)/m*1.0                                                        # -90 to 90 degrees from the crest
            e = 2/2.35
            y0, z0 = np.sign(t)*abs(sin(t))**e, abs(cos(t))**e if abs(abs(t)-pi/2) > 1e-6 else 0
            r0, r1, f0, f1 = *STRAP['rear'], *STRAP['front']
            q = z0
            s = (r0+(r1-r0)*q)*(1-u)+(f0+(f1-f0)*q)*u
            w, _, rim = _sole(s)
            low = rim-.0043
            top = STRAP['top'][0]*(1-u)+STRAP['top'][1]*u-.0018*4*u*(1-u)*-1
            d = STRAP['wall'] if inner else 0
            w = w-.0007-d+STRAP['bulge']*min(1, 2.2*abs(z0))
            top = top-d
            p.append((s, bend(s)+w*y0, low+(top-low)*z0))
        return p
    U = np.linspace(0, 1, 11)
    rings = []
    for u in U:
        rings.append(arch(u, False)+arch(u, True)[::-1])
    strap = K.loft('strap', rings, foam)
    for side in (1, -1):                                                                # the triangular windows
        o = [(.146, .0375), (.190, .0385), (.1895, .0405), (.176, .0520), (.1735, .0535), (.1700, .0535), (.1465, .0400)]
        K.cut(strap, K.extrude('window', o, side*.030 if side > 0 else -.08, .08 if side > 0 else -.030, foam, axes='xzy'))
    b = K.join(b, strap)
    b.name = 'slipper'
    return [b]
