"""Kitchen of the small IRIS flat: black electric stove with coil burners between two granite counters, the pot with the copper inside, its glass lid.
Measured in DROID IRIS+226b9f35+2023-07-10-19h-43m-13s with both room cameras and the wrist's.
The other end of that kitchen, sink and drawers: IRIS+226b9f35+2023-07-11-12h-12m-28s."""
from math import cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K
from models.birch_table_objects import _black_toaster, _oak_dark, _steel_toaster
from models.room import lamps

BURNERS = dict(front_left=(.1695, .2155, .0940, -.0094), front_right=(.143, -.231, .0733, -.0130),
               back_right=(.375, -.210, .0957, -.0130), back_left=(.405, .239, .0728, -.0130))


@K.model
def copper_pot(r=.1110, foot=.1070, height=.1239, wall=.0026):
    """Dark blue pot, 22 cm, copper inside, two spouts at the rim (+y and -y) and two black ears with orange inlays along x."""
    blue, copper = K.material('pot_blue', (.155, .165, .215), .45), K.material('pot_copper', (.72, .42, .12), .28, .35)
    black, orange = K.material('pot_ear', (.02, .02, .022), .5), K.material('pot_inlay', (.93, .45, .34), .5)
    n = 96

    def ring(q, z, out=0.):
        return [(((q+out*max(np.exp(-((a-t+pi) % (2*pi)-pi)**2/.045) for t in (1.39, -1.81)))*cos(a)),
                 ((q+out*max(np.exp(-((a-t+pi) % (2*pi)-pi)**2/.045) for t in (1.39, -1.81)))*sin(a)),
                 z) for a in 2*pi*np.arange(n)/n]
    h, i = height, wall
    loops = [ring(.060, 0), ring(foot-.012, 0), ring(foot-.003, .003), ring(foot, .011), ring(foot+.6*(r-foot), .055),
             ring(r-.0006, h-.032), ring(r-.0004, h-.018, .002), ring(r, h-.006, .0065), ring(r+.0006, h-.0008, .0085),
             ring(r, h, .0085)]
    loops += [ring(r-i, h, .0085), ring(r-i-.0006, h-.0012, .0080), ring(r-i-.0002, h-.007, .0062),
              ring(r-i-.0004, h-.018, .002), ring(r-i-.0006, h-.032), ring(foot+.6*(r-foot)-i, .055), ring(foot-i, .014),
              ring(foot-i-.005, .0055), ring(foot-i-.014, .0036), ring(.060, .0036)]
    pot = K.loft('pot', loops, blue)
    K.paint(pot, copper, lambda c, m: c.z > .003 and (c.x*m.x+c.y*m.y < -.02 or m.z > .5 and c.z < h-.02))
    for k, s in enumerate((1, -1)):
        ear = K.revolve('ear',
                        [(0, .098), (.018, .098), (.030, .1035), (.0340, .112), (.0350, .1235), (.0335, .1265), (.0290, .1268), (.0282, .1250), (0, .1250)],
                        black, 48)
        ear = K.join(ear, K.box('arm', (-.052, -.020, .096), (.006, .020, .1085), black, .004, 2))
        ear = K.move(ear, (.1450, 0, 0))
        K.cut(ear, K.revolve('inside', [(0, .05), (r-.0006, .05), (r-.0006, .2), (0, .2)], black, n))
        disc = K.revolve('inlay', [(0, .1245), (.0280, .1245), (.0280, .1335), (.0255, .1365), (.012, .1378), (0, .1380)], orange, 48)
        K.cut(disc, K.move(K.box('swirl', (-.0205, -.0030, .1335), (.0205, .0030, .15), orange, .002, 2), rot=(0, 0, 62)))
        ear = K.join(ear, K.move(disc, (.1450, 0, 0)))
        K.cut(ear, K.revolve('lid_room', [(0, .1195), (.1170, .1195), (.1170, .2), (0, .2)], black, n))
        pot = K.join(pot, K.move(ear, rot=(0, 0, 0 if s > 0 else 180)))
    pot.name = 'pot'
    return [pot]


@K.model
def strap_lid(r=.1148, dome=.0125, top=.0560, foot=.0600, wide=.0142):
    """Glass lid of the pot, 23 cm, a steel band round its edge and a bow of flat steel along y. z = 0 is the lower face of the band; a ring below it goes 13 mm into the pot.
    Our pictures know no glass: a pale, shiny, solid dome."""
    glass, steel = K.material('lid_glass_warm', (.55, .47, .36), .07), K.material('lid_band', (.70, .69, .67), .2, .95)
    bright = K.material('lid_handle', (.76, .755, .74), .13, .95)
    a, t = r-.0086, .0042

    def h(q):
        return .0068+dome*(1-(q/a)**2)
    line = [(0, h(0)-t), *((q, h(q)-t) for q in np.linspace(.012, r-.022, 9)), (r-.0183, -.0130), (r-.0150, -.0130), (r-.0146, -.0004), (r-.0138, 0)]
    line += [(q, 0) for q in (r-.0093, r-.0043)]+[(r-.0014, .0003), (r, .0020), (r, .0062), (r-.0016, .0080),
            (a+.0006, .0084), (a-.0002, h(a-.0002)), *((q, h(q)) for q in np.linspace(r-.0138, .012, 11)), (0, h(0))]
    lid = K.revolve('lid', line, glass, 112)
    K.paint(lid, steel, lambda c, n: (c.x**2+c.y**2)**.5 > r-.009 or c.z < .0002)
    z = h(foot)
    u = [(foot+.0085, z+.0012), (foot, z+.0030), (foot-.0085, z+.0062), (foot-.0150, z+.0170), (foot-.0230, top-.0125), (foot-.0370, top-.0040)]
    path = K.smooth([(0, -y, v) for y, v in u]+[(0, 0, top-.0021)]+[(0, y, v) for y, v in u[::-1]], 5)
    strap = [(.5*wide*(1 if c > 0 else -1)*abs(c)**.35, .0021*(1 if s > 0 else -1)*abs(s)**.7) for c, s in K.circle(1., 20)]
    lid = K.join(lid, K.sweep('handle', path, strap, bright))
    for s in (1, -1):
        lid = K.join(lid, K.move(K.revolve('foot', [(0, -.006), (.0052, -.006), (.0052, .0052), (.0040, .0066), (0, .0070)], bright, 24), (0, s*foot, z)))
    lid.name = 'lid'
    return [lid]


def _panel(path):
    """Print of the stove's panel, 760 x 165 mm at 3 px/mm."""
    k = 3
    im = Image.new('RGB', (760*k, 165*k), (17, 17, 19))
    d = ImageDraw.Draw(im)

    def text(x, y, s, n, fill=(190, 192, 195)):
        d.text((x*k, y*k), s, fill=fill, font=ImageFont.load_default(n*k), anchor='mm')
    d.rounded_rectangle([250*k, 24*k, 500*k, 112*k], 4*k, outline=(60, 60, 64), width=2)
    text(395, 50, '2:05', 17, (60, 220, 130))
    for i, x in enumerate((285, 315, 440, 465, 488)):
        for y in (50, 82):
            text(x, y, ('Bake', 'Broil', 'Clean', 'Timer', 'Clock')[i], 6)
    text(380, 124, 'FRIGIDAIRE', 13)
    for x in (62, 140, 610, 687):
        for a in range(0, 330, 33):
            d.ellipse([(x+35*cos(radians(a+105))-1)*k, (62+35*sin(radians(a+105))-1)*k, (x+35*cos(radians(a+105))+1)*k, (62+35*sin(radians(a+105))+1)*k],
                      fill=(170, 172, 175))
        text(x, 22, 'OFF', 7)
        d.rectangle([(x-6)*k, 112*k, (x+6)*k, 121*k], outline=(190, 192, 195), width=3)
    im.save(path, quality=94)
    return path


def _lump(name, at, size, mat, wob=.12, n=36, slim=.45):
    loops = []
    for t in np.linspace(0, 1, 7):
        w = 1-slim*t**3
        loops.append([(at[0]+size[0]*w*x*(1+wob*sin(5*a+7*t)*sin(3*t+1)), at[1]+size[1]*w*y*(1+wob*sin(5*a+7*t)*sin(3*t+1)),
                       at[2]+size[2]*t) for a, (x, y) in ((2*pi*k/n, q) for k, q in enumerate(K.oval(0, 0, 1, 1, 1, 3, n)))])
    return K.loft(name, loops, mat)


def _bottle(name, at, r, h, neck, mat, cap):
    line = [(0, 0), (r-.002, 0), (r, .003), (r, .55*h), (.6*r+.4*neck, .68*h), (neck, .76*h), (neck, .94*h), (0, .94*h)]
    return [K.move(K.revolve(name, line, mat, 32), at),
            K.move(K.revolve(name+'_cap', [(0, .9402*h), (neck+.001, .9402*h), (neck+.001, h), (0, h)], cap, 24), at)]


@K.model
def copper_stove(ground=-.838, h=1.55):
    """Stove, both counters and the room. Origin at the middle of the stove's front edge at the height of the arm's base, x to the wall behind it, y to the left; the stove's top is at -.019."""
    top, stone_z, half = -.0190, -.0170, .3790
    black, gloss, coil, pan, hub = (K.material(*a) for a in (('stove_enamel', (.020, .020, .022), .16),
            ('stove_glass', (.012, .012, .014), .08), ('stove_coil', (.13, .13, .135), .6),
            ('stove_pan', (.03, .03, .032), .25), ('stove_hub', (.30, .25, .17), .4, .6)))
    stone, wood = K.material('granite_grey', rough=.35, image=_grey_granite(K.TEX/'granite_grey.jpg')), K.material('cabinet_maple', (.72, .56, .38), .5)
    steel, white = K.material('steel_brushed', (.62, .61, .58), .32, .85), K.material('kitchen_white', (.84, .85, .85), .4)
    dark, wall = K.material('kitchen_black', (.022, .022, .025), .35), K.material('flat_wall', (.72, .71, .68), .8)
    parts = []
    # Stove: top with a raised edge, burners in round pans, slanted back with the panel.
    body = K.box('stove_top', (.0, -half, top-.045), (.600, half, top+.0060), black, .006, 3)
    K.cut(body, K.box('sunk', (.030, -half+.022, top), (.560, half-.022, .1), black, .006, 3))
    for x, y, r, z in BURNERS.values():
        K.cut(body, K.move(K.revolve('pan_cut', [(0, .05), (r+.016, .05), (r+.016, .0005), (r+.004, -.008), (.030, -.020), (0, -.020)], pan, 64),
                           (x, y, top)))
    parts.append(body)
    for name, (x, y, r, z) in BURNERS.items():
        parts.append(K.move(K.revolve(f'trim_{name}',
                                      [(r+.0100, .0008), (r+.0150, .0008), (r+.0190, .0002), (r+.0190, .0022), (r+.0150, .0036), (r+.0105, .0030)],
                                      pan, 64), (x, y, top)))
        turns = 5 if r > .085 else 4
        inner, w = .034 if r > .085 else .026, .0040
        for i, q in enumerate(np.linspace(inner, r-w, turns)):
            parts.append(K.move(K.revolve(f'coil_{name}_{i}',
                                          [(q-w, -.0080), (q+w, -.0080), (q+w, -.0012), (q+w-.0012, 0), (q-w+.0012, 0), (q-w, -.0012)],
                                          coil, 56), (x, y, z)))
        parts.append(K.move(K.revolve(f'hub_{name}', [(0, -.0192), (inner-.006, -.0192), (inner-.006, z-top-.0100+.0), (0, z-top-.0085)], hub, 40),
                            (x, y, top)))
        for i in range(3):
            c, s = cos(2*pi*i/3+.5), sin(2*pi*i/3+.5)
            bar = K.box(f'rest_{name}_{i}', (inner-.0065, -.0012, 0), (r-.001, .0012, .0050), steel)
            parts.append(K.move(K.move(bar, rot=(0, 0, np.degrees(2*pi*i/3+.5))), (x, y, z-.0132)))
    parts.append(K.extrude('stove_back', [(.5602, top+.0062), (.660, top+.0062), (.660, .2660), (.600, .2660),
            (.5470, .1010), (.5900, .0850), (.5900, .0400), (.5602, .0300)], -half, half, black, .003, 2, axes='xzy'))
    lean = float(np.degrees(np.arctan2(.600-.5470, .2660-.1010)))
    face = K.box('panel', (-.379, -.0012, 0), (.379, .0003, .1730), gloss)
    K.paint(face, K.material('stove_print', rough=.12, image=_panel(K.TEX/'birch_stove_panel.jpg')), lambda c, n: n.y < -.9)
    K.fit_uv(face, (-.379, 0), (.379, .1730), (0, 2))
    parts.append(K.move(K.move(face, rot=(-lean, 0, 0)), (.5462, 0, .1015), (0, 0, -90)))
    for i, y in enumerate((.317, .239, -.231, -.308)):
        k = K.join(K.revolve(f'knob_{i}', [(0, 0), (.0235, 0), (.0230, .010), (.0200, .013), (0, .013)], dark, 32),
                   K.box('grip', (-.0215, -.0055, .008), (.0215, .0055, .027), dark, .003, 2))
        parts.append(K.move(K.move(k, rot=(0, -90+lean, 0)), (.5462+.105*(.6-.547)/.165-.0020, y, .1015+.105)))
    parts += [K.box('stove_front', (.004, -half+.002, ground+.06), (.560, half-.002, top-.0452), dark, .004, 2),
              K.box('oven_door', (-.034, -half+.006, -.640), (.0038, half-.006, -.085), gloss, .006, 2)]
    parts.append(K.sweep('oven_handle', K.smooth([(-.0342, -.335, -.118), (-.066, -.333, -.112), (-.078, -.300, -.108),
            (-.084, 0, -.106), (-.078, .300, -.108), (-.066, .333, -.112),
            (-.0342, .335, -.118)], 6), K.circle(.0125, 14), dark, up=(0, 0, 1)))
    # Counters: left of the stove; right of it an L that comes back towards the arm. Granite up the walls.
    parts.append(K.box_uv(K.extrude('counter_left', [(.0, half+.006), (.6602, half+.006), (.6602, 1.02), (.0, 1.02)],
                                    stone_z-.040, stone_z, stone, .003, 2), .62))
    L = [(.008, -half-.006), (.008, -.884), (-.95, -.884), (-.95, -1.52), (.6602, -1.52), (.6602, -half-.006)]
    parts.append(K.box_uv(K.extrude('counter_right', L[::-1] if False else [(.6602, -half-.006), (.008, -half-.006),
            (.008, -.884), (-.95, -.884), (-.95, -1.52), (.6602, -1.52)], stone_z-.040, stone_z, stone, .003, 2), .62))
    parts.append(K.box_uv(K.box('splash_back', (.6604, -1.52, stone_z+.0002), (.680, 1.02, .62), stone), .62))
    parts.append(K.box_uv(K.box('splash_side', (-.95, -1.540, stone_z+.0002), (.6602, -1.5204, .62), stone), .62))
    parts += [K.box('base_left', (.026, half+.008, ground+.10), (.655, 1.015, stone_z-.0404), wood),
              K.box('base_right', (.026, -.900, ground+.10), (.655, -half-.008, stone_z-.0404), wood),
              K.box('base_side', (-.945, -1.515, ground+.10), (.655, -.9004, stone_z-.0404), wood)]
    for i, (lo, hi) in enumerate((((.010, -.870, -.215), (.0258, -.400, -.068)),
                                  ((.010, -.870, ground+.11), (.0258, -.400, -.222)),
                                  ((-.50, -.8999, ground+.11), (-.02, -.886, -.068)),
                                  ((-.94, -.8999, ground+.11), (-.51, -.886, -.068)))):
        parts.append(K.box(f'front_{i}', lo, hi, wood, .0015, 1))
    for i, p in enumerate(([(.0098, -.69, -.140), (-.018, -.69, -.140), (-.018, -.58, -.140), (.0098, -.58, -.140)],
                           [(.0098, -.45, -.27), (-.018, -.45, -.27), (-.018, -.45, -.40), (.0098, -.45, -.40)])):
        parts.append(K.sweep(f'pull_{i}', K.smooth(p, 5), K.circle(.005, 10), steel, up=(0, 0, 1) if i == 0 else (0, 1, 0)))
    parts += [K.box('upper_back', (.35, -1.519, .6204), (.680, -.42, 1.30), wood, .002, 1),
              K.box('upper_side', (-.95, -1.539, .6204), (.3498, -1.20, 1.30), wood, .002, 1)]
    # Room.
    floor = K.material('floor_plank', rough=.5, image=_oak_dark(K.TEX/'walnut.jpg'))
    x0, x1, y0, y1 = -2.4, .6804, -1.5404, 1.90
    parts += [K.box_uv(K.box('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), floor), .9),
              K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), wall),
              K.box('wall_back', (x1, y0, ground), (x1+.1, y1, h), wall),
              K.box('wall_side', (x0, y0-.1, ground), (x1+.1, y0, h), wall),
              K.box('wall_far', (x0-.1, y0, ground), (x0, y1, h), wall),
              K.box('wall_left', (x0, y1, ground), (x1+.1, y1+.1, h), wall),
              K.box('fridge', (.02, 1.0402, ground+.01), (.66, 1.76, h-.05), white, .012, 3)]
    # On the left counter: the other lid, toaster oven, coffee mill, two toasters with the blender behind.
    z = stone_z+.0002
    parts.append(K.move(K.revolve('other_lid',
                                  [(0, .0), (.118, .0), (.125, .003), (.125, .007), (.116, .010), (.06, .026), (0, .031)],
                                  K.material('lid_glass_pale', (.60, .63, .58), .08), 72), (.215, .575, z)))
    parts.append(K.move(K.sweep('other_grip',
                                K.smooth([(0, -.040, .0285), (0, -.036, .050), (0, 0, .058), (0, .036, .050), (0, .040, .0285)], 6),
                                K.circle(.0055, 12), dark, up=(1, 0, 0)), (.215, .575, z)))
    grey = K.material('oven_grey', (.36, .39, .43), .4)
    parts += [K.box('toaster_oven', (.40, .72, z), (.655, 1.015, z+.205), grey, .008, 2),
              K.box('toaster_window', (.394, .800, z+.045), (.3998, 1.000, z+.175), gloss)]
    parts += [K.move(K.revolve('mill', [(0, 0), (.045, 0), (.045, .050), (.036, .070), (.036, .19), (.042, .20), (.042, .28), (0, .28)], dark, 32),
                     (.44, .640, z)), K.move(K.revolve('mill_band', [(.0364, .100), (.038, .100), (.038, .165), (.0364, .165)], steel, 32),
                     (.44, .640, z))]
    parts += [K.box('toaster', (.42, .398, z), (.585, .580, z+.185), dark, .020, 4),
              K.box('toaster_front', (.4165, .410, z+.018), (.4198, .570, z+.075), steel, .001, 1),
              K.box('toaster_front_b', (.4165, .410, z+.120), (.4198, .570, z+.165), steel, .001, 1)]
    parts += [K.move(K.revolve('blender',
                               [(0, .1855), (.045, .1855), (.045, .245), (.040, .250), (.058, .40), (.058, .43), (0, .43)],
                               K.material('blender_glass', (.30, .32, .32), .08), 40), (.515, .490, z))]
    # On the right counter: steel holder full of tools (one piece), bottles, towel, water filter, rice cooker, drying rack.
    r = np.random.default_rng(5)
    hx, hy = .185, -.440
    holder = K.move(K.revolve('holder', [(0, 0), (.0590, 0), (.0600, .002), (.0600, .150), (.0585, .150), (.0585, .003), (0, .003)], steel, 48), (hx, hy, z))
    parts.append(holder)
    birch, teak = K.material('spoon_birch', (.80, .60, .34), .55), K.material('spoon_teak', (.50, .25, .10), .5)
    mint, clear = K.material('whisk_mint', (.55, .80, .74), .5), K.material('ladle_grey', (.60, .60, .61), .25, .3)

    def tool(name, foot, tip, r0, mat, head=None):
        a, b = np.array([hx+foot[0], hy+foot[1], z+.0034]), np.array([hx+tip[0], hy+tip[1], z+tip[2]])
        out = [K.sweep(name, [tuple(a+(b-a)*t) for t in np.linspace(0, 1, 5)], K.circle(r0, 10), mat, up=(0, 1, 0))]
        if head:
            d = (b-a)/np.linalg.norm(b-a)
            yaw, tilt = np.degrees(np.arctan2(d[1], d[0])), np.degrees(np.arccos(d[2]))
            blade = K.extrude(name+'_head', K.oval(0, 0, head[0], head[1], head[1], 2.4, 32), -.003, .003, mat, .0015, 2, axes='yzx')
            out = [K.join(out[0], K.move(K.move(K.move(blade, (0, 0, head[1]*.8)), rot=(0, tilt, 0)), tuple(b), (0, 0, yaw)))]
        return out
    parts += tool('spoon', (-.010, .030), (.045, .040, .235), .0055, birch, (.027, .042)) + tool('turner', (.015, -.030),
                  (.030, -.040, .230), .0060, teak, (.031, .050))
    parts += tool('ladle', (-.030, -.005), (-.050, .006, .185), .0040, clear, (.036, .030)) + tool('whisk', (-.010, -.032),
                  (-.040, -.030, .190), .0050, mint, (.026, .045)) + tool('slice', (.030, .008), (.052, -.010, .180), .0040,
                  white, (.030, .036))
    green, amber = K.material('bottle_green', (.05, .07, .05), .1), K.material('bottle_dark', (.04, .025, .02), .1)
    oil = K.material('bottle_oil', (.42, .40, .10), .1)
    parts += _bottle('bottle_a', (.58, -.480, z), .034, .30, .013, green, dark)+_bottle('bottle_b', (.59, -.580, z), .036,
                     .31, .013, amber, dark)+_bottle('bottle_c', (.60, -.680, z), .033, .27, .012, oil, dark)
    parts += [_lump('towel', (.40, -.475, z), (.085, .070, .055), white, .15)]
    parts += [K.box('filter', (.12, -1.055, z), (.235, -.925, z+.23), K.material('filter_grey', (.62, .64, .72), .25), .018, 3),
              K.box('filter_lid', (.115, -1.060, z+.2304), (.240, -.920, z+.258), white, .008, 3)]
    parts += [K.move(K.revolve('cooker', [(0, 0), (.115, 0), (.128, .012), (.130, .150), (.124, .170), (.060, .190), (0, .194)], white, 56),
                     (-.02, -1.200, z)), K.box('rack', (-.36, -1.505, z), (.15, -1.345, z+.32), dark, .006,
                     2), K.move(K.revolve('bowl', [(0, 0), (.06, 0), (.12, .09), (0, .09)], white, 40),
                     (-.10, -1.42, z+.3204))]
    parts += [K.box('blue_box', (-.44, -1.33, z), (-.33, -1.22, z+.13), K.material('blue_plastic', (.05, .16, .52), .3), .01, 3)]
    return parts+lamps([(-.35, .15), (-1.4, .5)], h)


@K.model
def black_low_stand(ground=-.7593):
    """The arm's black table of lab_stand, let down: it stood 8 cm lower at the sink than at the stove."""
    from models.lab_tableware import lab_stand
    parts = [p for p in lab_stand() if not p.name.startswith('stand_leg')]
    top = K.material('stand_black', (.030, .032, .036), .38)
    return parts+[K.box(f'stand_leg_{i}', (x, y, ground+.0002), (x+.05, y+.05, -.0452), top, .003,
                        1) for i, (x, y) in enumerate(((-.60, -.44), (.11, -.42), (-.60, .24), (.11, .23)))]


def _pull(name, a, b, out, steel, r=.0060, apart=.128, every=.05):
    """Bar handle from a to b in front of a front that looks along +x or +y (out: the unit vector), on two feet. every: a ring of corners each so many metres;
    the engine finds contacts at corners, and a bar that lies slanted between the jaws touches the edges of their pads."""
    a, b, n = (np.asarray(v, float) for v in (a, b, out))
    m, d = (a+b)/2, (b-a)/np.linalg.norm(b-a)
    up = tuple(n)
    parts = [K.sweep(name, [tuple(a+(b-a)*t) for t in np.linspace(0, 1, 1+round(float(np.linalg.norm(b-a))/every))], K.circle(r, 20), steel, up=up)]
    for i, s in enumerate((-1, 1)):
        c = m+d*s*apart/2
        parts.append(K.sweep(f'{name}_foot_{i}', [tuple(c-n*.0315), tuple(c-n*.015), tuple(c)], K.circle(.0042, 14), steel, up=tuple(d)))
    whole = parts[0]
    for p in parts[1:]:
        whole = K.join(whole, p)
    return whole


@K.model
def copper_sink_corner(ground=-.755, h=1.65):
    """The same kitchen at its other end: sink, a column of three drawers and the refrigerator behind a wooden panel. The top drawer is a body of its own.
    Origin in the plane of the fronts at the height of the top drawer's bar, x out of the cupboard, y along it towards the refrigerator."""
    top, under, wall = .080, .053, -.573
    stone, maple = K.material('granite_grey', rough=.35, image=_grey_granite(K.TEX/'granite_grey.jpg')), K.material('cabinet_maple', (.72, .56, .38), .5)
    steel, white = K.material('steel_brushed', (.62, .61, .58), .32, .85), K.material('kitchen_white', (.84, .85, .85), .4)
    dark = K.material('kitchen_black', (.022, .022, .025), .35)
    fridge, paint = K.material('fridge_steel', (.46, .44, .41), .36, .8), K.material('flat_wall', (.70, .68, .64), .85)
    rail, box = K.material('drawer_rail', (.45, .45, .44), .35, .8), K.material('drawer_white', (.86, .86, .88), .45)
    # The top drawer, shut: front, bar, white box on two steel rails, what lies in it.
    front = K.box('drawer_front', (-.0167, -.142, -.0744), (0, .163, .0415), maple, .0012, 2)
    drawer = K.join(front, _pull('drawer_bar', (.0307, -.0964, 0), (.0307, .1164, 0), (1, 0, 0), steel, every=.003))
    tub = K.box('drawer_box', (-.480, -.1245, -.055), (-.0160, .1415, .0170), box, .001, 1)
    K.cut(tub, K.box('hollow', (-.466, -.1105, -.045), (-.0300, .1275, .1), box))
    drawer = K.join(drawer, tub)
    for i, y in enumerate((-.1345, .1410)):
        drawer = K.join(drawer, K.box(f'runner_{i}', (-.470, y, -.040), (-.0160, y+.0105, -.010), rail, .001, 1))
    blue, brown = K.material('bags_blue', (.030, .045, .30), .4), K.material('paper_brown', (.50, .38, .25), .8)
    bag, violet = K.material('bag_white', (.80, .81, .83), .4), K.material('bag_violet', (.16, .13, .55), .35)
    orange = K.material('bags_orange', (.80, .30, .10), .4)
    goods = K.box('bags_box', (-.340, -.106, -.0455), (-.070, -.040, .0100), blue, .001, 1)
    K.paint(goods, orange, lambda c, n: n.z > .9)
    drawer = K.join(drawer, goods)
    for name, at, size, mat in (('bag_a', (-.225, .008, -.0465), (.110, .034, .055), brown),
                                ('bag_b', (-.240, .090, -.0475), (.120, .029, .050), bag),
                                ('bag_c', (-.061, .048, -.0485), (.024, .055, .038), violet)):
        drawer = K.join(drawer, _lump(name, at, size, mat, .10, 28))
    drawer.name = 'drawer'
    # Cupboards: sides and shelves round the drawer's bay, the other fronts, a skirting set back.
    parts = [K.box('side_left', (wall+.002, -.1580, ground+.09), (-.0180, -.1390, under-.0002), maple),
             K.box('side_right', (wall+.002, .1540, ground+.09), (-.0180, .1655, under-.0002), maple),
             K.box('bay_floor', (wall+.002, -.1388, -.0950), (-.0180, .1538, -.0790), maple),
             K.box('bay_back', (wall+.002, -.1388, -.0788), (wall+.020, .1538, under-.0002), maple),
             K.box('bay_rail', (-.050, -.1388, .0425), (-.0180, .1538, under-.0002), maple)]
    parts += [K.box('body_low', (wall+.002, -.1388, ground+.09), (-.0180, .1538, -.0952), maple),
              K.box('body_sink_low', (wall+.002, -1.175, ground+.09), (-.0180, -.1582, -.150), maple),
              K.box('body_sink_face', (-.060, -1.175, -.1498), (-.0180, -.1582, under-.0002), maple),
              K.box('skirting', (-.080, -1.175, ground), (-.060, .1655, ground+.0898), dark)]
    fronts = dict(middle=((-.142, -.3745), (.163, -.0780)), low=((-.142, -.6550), (.163, -.3785)),
                  strip=((-.960, -.0215), (-.1455, .0415)), door_right=((-.5490, -.6550), (-.1455, -.0255)),
                  door_left=((-.960, -.6550), (-.5525, -.0255)), filler=((-1.172, -.6550), (-.9635, .0415)))
    parts += [K.box(f'front_{n}', (-.0167, a[0], a[1]), (0, b[0], b[1]), maple, .0012, 2) for n, (a, b) in fronts.items()]
    parts += [_pull('bar_low', (.0305, -.095, -.420), (.0305, .116, -.420), (1, 0, 0), steel),
              _pull('bar_right', (.0305, -.507, -.276), (.0305, -.507, -.074), (1, 0, 0), steel),
              _pull('bar_left', (.0305, -.595, -.276), (.0305, -.595, -.074), (1, 0, 0), steel)]
    # The side towards the arm's back: a run of cupboards along x.
    parts += [K.box('side_body', (wall+.002, -1.80, ground+.09), (1.25, -1.2170, under-.0002), maple),
              K.box('side_skirting', (-.060, -1.30, ground), (1.25, -1.270, ground+.0898), dark)]
    for i, (a, b) in enumerate(((.022, .4695), (.4725, .860), (.863, 1.248))):
        parts += [K.box(f'side_drawer_{i}', (a, -1.2168, -.0650), (b, -1.2000, .0415), maple, .0012, 2),
                  K.box(f'side_door_{i}', (a, -1.2168, -.6550), (b, -1.2000, -.0685), maple, .0012, 2),
                  _pull(f'side_bar_{i}', (.5*(a+b)-.105, -1.1695, .012), (.5*(a+b)+.105, -1.1695, .012), (0, 1, 0), steel),
                  _pull(f'side_grip_{i}', (b-.055, -1.1695, -.330), (b-.055, -1.1695, -.120), (0, 1, 0), steel)]
    # Granite: an L with the sink cut into it, up the walls, and a strip on the wooden panel.
    slab = K.extrude('counter',
                     [(wall+.0004, -1.80), (1.25, -1.80), (1.25, -1.186), (.012, -1.186), (.012, .1655), (wall+.0004, .1655)],
                     under, top, stone, .006, 3)
    K.cut(slab, K.extrude('sink_cut', K.rounded_rect((-.470, -.835), (-.095, -.290), .02, 5), .0, .2, stone))
    parts.append(K.box_uv(slab, .62))
    sink = K.extrude('sink', K.rounded_rect((-.478, -.843), (-.087, -.282), .028, 5), -.120, under-.0004, K.material('sink_steel', (.30, .30, .30), .35, .7))
    K.cut(sink, K.extrude('sink_hole', K.rounded_rect((-.470, -.835), (-.095, -.290), .02, 5), -.112, .2, sink.data.materials[0], .012, 3))
    parts.append(sink)
    parts += [K.box_uv(K.box('splash_back', (wall-.020, -1.80, top+.0002), (wall, .1655, .62), stone), .62),
              K.box_uv(K.box('splash_side', (wall+.0002, -1.820, top+.0002), (1.25, -1.8002, .62), stone), .62),
              K.box_uv(K.box('splash_panel', (wall+.0004, .1500, top+.0002), (.004, .1655, .187), stone, .001, 1), .62)]
    # Refrigerator behind its panel; two doors and their long handles.
    parts += [K.box('panel', (wall, .1660, ground), (.107, .1840, h-.02), maple, .001, 1),
              K.box('fridge_body', (wall+.03, .1960, ground+.02), (.0880, .990, .930), dark, .006, 2),
              K.box('fridge_low', (.0900, .1960, ground+.045), (.155, .990, .405), fridge, .012, 3),
              K.box('fridge_high', (.0900, .1960, .418), (.155, .990, .930), fridge, .012, 3)]
    for i, (a, b) in enumerate(((-.010, .392), (.432, .840))):
        parts.append(K.sweep(f'fridge_handle_{i}', K.smooth([(.1545, .262, a), (.188, .262, a+.012), (.198, .262, a+.05),
                (.198, .262, b-.05), (.188, .262, b-.012),
                (.1545, .262, b)], 5), K.oval(0, 0, .011, .013, .013, 2.6, 20), fridge, up=(0, 1, 0)))
    # On the stone.
    z = top+.0002
    green, clear = K.material('bottle_print', (.02, .42, .16), .35), K.material('bottle_clear', (.42, .47, .43), .12)
    blue2 = K.material('soap_blue', (.05, .16, .45), .15)
    bottle = K.revolve('soda', [(0, 0), (.040, 0), (.046, .006), (.0465, .060), (.0440, .075), (.0455, .150), (.0430, .195),
                                (.0200, .240), (.0135, .250), (.0135, .2525), (0, .2525)], clear, 48)
    K.paint(bottle, green, lambda c, n: c.z < .062 or .105 < c.z < .165 and cos(7*np.arctan2(c.y, c.x)) > -.35)
    parts += [K.move(bottle, (-.180, -.105, z)),
              K.move(K.revolve('soda_cap', [(0, .2527), (.0150, .2527), (.0150, .272), (0, .272)], green, 28), (-.180, -.105, z))]
    cup = K.revolve('cooker_black', [(0, 0), (.044, 0), (.045, .004), (.045, .180), (.047, .184), (.047, .200), (0, .203)], dark, 48)
    K.paint(cup, K.material('print_white', (.75, .76, .78), .5), lambda c,
            n: abs(((np.arctan2(c.y, c.x)+.7+9*(c.z-.1)) % 6.283)-.4) < .16 and .06 < c.z < .15)
    parts.append(K.move(cup, (-.262, -.190, z)))
    parts += [K.move(p, (0, 0, 0)) for p in _black_toaster((-.360, -.070, z), dark, steel)]
    parts += [K.move(K.revolve('soap', [(0, 0), (.036, 0), (.040, .01), (.040, .11), (.024, .155), (.016, .165), (.016, .205), (0, .205)], blue2, 32),
                     (-.525, -.720, z))]
    parts += [K.move(K.join(K.revolve('tap', [(0, 0), (.026, 0), (.026, .010), (.019, .014), (.019, .10), (0, .10)], steel,
            32), K.sweep('spout',
            K.smooth([(0, 0, .098), (0, 0, .28), (.045, 0, .345), (.115, 0, .345), (.150, 0, .290), (.150, 0, .235)], 7),
            K.circle(.0115, 18), steel, up=(0, 1, 0))), (-.525, -.575, z))]
    parts += [K.move(K.revolve('cooker', [(0, 0), (.115, 0), (.128, .012), (.130, .190), (.124, .215), (.060, .236), (0, .240)], white, 56),
                     (-.300, -1.420, z)), K.box('dish_rack', (-.560, -1.180, z), (-.420, -.880, z+.20), dark, .006, 2),
              K.box('water_filter', (.02, -1.62, z), (.14, -1.48, z+.23), K.material('filter_grey', (.62, .64, .72), .25), .018, 3)]
    # Room: plank floor, walls, a table with a laptop, a brown bench, a carton at the wall.
    floor = K.material('floor_oak', rough=.45, image=_plank(K.TEX/'floor_oak.jpg'))
    x0, x1, y0, y1 = wall-.0204, 2.90, -1.8204, 2.25
    parts += [K.box_uv(K.box('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), floor), .8),
              K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), paint),
              K.box('wall_back', (x0-.1, y0, ground), (x0, y1, h), paint),
              K.box('wall_side', (x0-.1, y0-.1, ground), (x1+.1, y0, h), paint),
              K.box('wall_far', (x0-.1, y1, ground), (x1+.1, y1+.1, h), paint),
              K.box('wall_front', (x1, y0, ground), (x1+.1, y1, h), paint),
              K.box('wall_skirting', (.20, y1-.012, ground+.0002), (x1-.0005, y1-.0002, ground+.10), dark)]
    parts += [K.box('table', (.790, 1.560, -.045), (1.900, 2.215, -.020), maple, .003, 2)]+[K.box(f'table_leg_{i}',
                    (x, y, ground+.0002), (x+.045, y+.045, -.0452), K.material('leg_grey', (.55, .56, .57), .5), .003,
                    1) for i, (x, y) in enumerate(((.81, 1.58), (1.83, 1.58), (.81, 2.15), (1.83, 2.15)))]
    parts += [K.box('laptop', (.95, 1.68, -.0198), (1.30, 1.93, .012), dark, .006, 2), K.move(K.revolve('jug',
                               [(0, 0), (.05, 0), (.055, .01), (.055, .17), (.02, .21), (.02, .25), (0, .25)],
                               K.material('jug_blue', (.08, .35, .75), .3), 32), (1.38, 2.10, -.0198)),
              K.move(K.revolve('jug_red', [(0, 0), (.045, 0), (.048, .01), (.048, .18), (.02, .22), (.02, .26), (0, .26)],
                               K.material('jug_red', (.85, .16, .04), .3), 32), (1.22, 2.10, -.0198))]
    tan = K.material('bench_brown', (.30, .19, .08), .85)
    parts += [K.box('bench', (2.02, 1.30, ground+.0002), (2.85, 2.20, ground+.42), tan, .05, 4),
              K.box('bench_back', (2.62, 1.30, ground+.4202), (2.85, 2.20, ground+.80), tan, .05, 4),
              K.box('carton', (.23, 1.99, ground+.0002), (.50, 2.21, ground+.20), brown, .002, 1)]
    seat = K.material('chair_oak', (.66, .47, .26), .5)
    for j, (cx, cy, yaw) in enumerate(((.62, 1.90, 0), (1.42, 1.42, 90))):
        chair = [K.box(f'chair{j}_seat', (-.20, -.20, .43), (.20, .20, .46), seat, .006, 2)]+[K.box(f'chair{j}_leg_{i}',
                       (x, y, 0), (x+.03, y+.03, .4298 if x > 0 else .86), seat, .003,
                       1) for i, (x, y) in enumerate(((.165, -.195), (.165, .165), (-.232, -.195), (-.232, .165)))]
        chair += [K.box(f'chair{j}_top', (-.228, -.1648, .78), (-.206, .1648, .85), seat, .003, 1), K.box(f'chair{j}_mid',
                        (-.228, -.1648, .52), (-.206, .1648, .55), seat, .003, 1)]+[K.box(f'chair{j}_slat_{i}',
                        (-.223, -.135+.055*i, .5502), (-.211, -.110+.055*i, .7798), seat) for i in range(5)]
        parts += [K.move(p, (cx, cy, ground+.0002), (0, 0, yaw)) for p in chair]
    return parts+lamps([(1.15, -.2), (1.6, 1.0)], h)+[drawer], dict(drawer=dict(joint='slide', axis=[1., 0., 0.], limits=[0., .400], q0=0.))


def _plank(path):
    """Light oak planks, 13 cm wide."""
    from models import textures as T
    n = 2048
    rng, im = np.random.default_rng(7), np.zeros((n, n, 3))
    w = n//6
    for i in range(6):
        t = np.clip(.5+.35*(T._noise(n, w, (5, 24), 4)-.5)*2+.25*(T._noise(n, w, (3, 90), 3)-.5), 0, 1)[..., None]
        plank = (np.array([.66, .45, .25])*(1-t)+np.array([.50, .32, .16])*t)*rng.uniform(.88, 1.08)
        plank[:, :3] *= .55
        cut = rng.integers(0, n)
        plank[cut:cut+3] *= .55
        im[:, i*w:(i+1)*w] = plank
    im[:, 6*w:] = im[:, 6*w-1:6*w]
    return T._save(path, im)


def _grey_granite(path):
    """Grey-green stone with dark and pale specks of 1 to 5 mm (62 cm a tile)."""
    from models import textures as T
    n = 2048
    cloud, fine, dark, pale = T._noise(n, n, (9, 9), 4), T._noise(n, n, (300, 300), 2), T._noise(n, n, (130, 130), 3), T._noise(n, n, (110, 110), 3)
    im = np.array([.47, .475, .43])*(.86+.16*cloud+.16*(fine-.5))[..., None]
    for t, c in ((np.clip((dark-.66)*9, 0, 1), (.13, .13, .125)), (np.clip((pale-.68)*8, 0, 1), (.68, .67, .61))):
        im = im*(1-t[..., None])+np.array(c)*t[..., None]
    return T._save(path, im)
