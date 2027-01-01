"""Things of the ILIAD office tables (DROID labs j807b3f8, 7ae1bcff, sbd7d2c6), build . Names start with office_oven_."""
from math import cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K, textures as T
from models.kitchen_robot_stand import _strips


def _bamboo(path):
    return _strips(path, [.86, .68, .41], [.76, .57, .31], 30, 3, 11, .6)


def _beech(path):
    return _strips(path, [.83, .70, .46], [.75, .61, .38], 5, 1, 12, .8)



@K.model
def wooden_office(table=(.285, 1.13, -.645, .60), wood='bamboo', back=1.18, left=1.55, right=-2.6, front=-2.0, ground=-.74,
                  h=1.75, board=True, wall_rgb=(.80, .82, .83), panel=None):
    """Light wooden office table (table: x0, x1, y0, y1; top at z = 0) on dark carpet, whiteboard wall behind it, plain walls around, lamps in the ceiling. x points away from the arm."""
    x0, x1, y0, y1 = table
    top = K.material(f'office_oven_{wood}', rough=.38, image=dict(bamboo=_bamboo, beech=_beech)[wood](K.TEX/f'office_oven_{wood}.jpg'))
    leg, carpet = K.material('office_oven_leg', (.30, .31, .32), .4, .6), K.material('office_oven_carpet', (.13, .135, .145), .9)
    wall, white = K.material('office_oven_wall', wall_rgb, .85), K.material('office_oven_board', (.86, .88, .90), .22)
    parts = [K.slab('top', (x0, y0, -.028), (x1, y1, 0.), top, .62, .004, 1)]
    parts += [K.box(f'leg_{i}', (x-.025, y-.025, ground), (x+.025, y+.025, -.0285), leg, .003,
                    1) for i, (x, y) in enumerate(((x0+.09, y0+.09), (x1-.09, y0+.09), (x0+.09, y1-.09), (x1-.09, y1-.09)))]
    parts += [K.box('floor', (front, right, ground-.05), (back, left, ground), carpet),
              K.box('wall_back', (back, right, ground), (back+.08, left, h), white if board else wall),
              K.box('wall_left', (front, left+.001, ground), (back, left+.08, h), wall),
              K.box('wall_right', (front, right-.08, ground), (back, right-.001, h), wall),
              K.box('wall_front', (front-.08, right, ground), (front-.001, left, h), wall),
              K.box('ceiling', (front, right, h+.001), (back, left, h+.06), wall)]
    if panel:                                            # a board or partition beside the table: x0, x1, y0, y1, height
        parts.append(K.box('panel', (panel[0], panel[2], ground), (panel[1], panel[3], panel[4]), white, .004, 1))
    lamp = K.material('office_oven_lamp', (1., .98, .95), .5, emit=16.)
    parts += [K.box(f'lamp_{i}', (x-.30, y-.12, h-.03), (x+.30, y+.12, h-.001), lamp, .002,
                    1) for i, (x, y) in enumerate(((.1, -.55), (.1, .55), (-1.1, -.55), (-1.1, .55), (.55, -1.7), (.75, 0.)))]
    return K.cut_up(parts)


@K.model
def black_oven(limit=1.72, tilt=8.2):
    """Black+Decker toaster oven on a slotted wooden crate. The front faces -x and leans back; glass door hinged at its lower edge, a grey bar handle hangs before its upper edge, two dials on the right.
    Origin on the table under the lower front edge, y to the left when seen from the arm (-y is the dials' side)."""
    grey, dark = K.material('office_oven_oven_grey', (.47, .49, .51), .32, .55), K.material('office_oven_oven_dark', (.10, .105, .11), .45)
    inside, steel = K.material('office_oven_oven_inside', (.36, .38, .40), .35, .6), K.material('office_oven_oven_steel', (.66, .68, .70), .25, .85)
    wood, slot = K.material('office_oven_crate', (.83, .67, .44), .5), K.material('office_oven_slot', (.16, .11, .07), .8)
    glass = K.material('office_oven_oven_glass', (.20, .215, .225), .10)
    t = radians(tilt)
    x = lambda z: (z-.072)*np.tan(t)                      # the leaning front
    side = [(.012, .072), (.200, .072), (.222, .100), (.222, .238), (.212, .252), (x(.252)+.010, .252), (x(.242), .242), (x(.080), .080)]
    shell = K.extrude('shell', side, -.181, .199, grey, .004, 2, axes='xzy')
    K.cut(shell, K.box('cavity', (-.05, -.100, .100), (.200, .168, .232), inside))
    parts = [shell, K.box('crate', (.004, -.143, .0), (.205, .148, .0695), wood, .002, 1)]
    for i, (z, a, b) in enumerate(((.044, -.100, .110), (.020, -.100, .110))):
        parts.append(K.box(f'slot_{i}', (.0030, a, z), (.0039, b, z+.008), slot))
    parts += [K.box(f'rack_{i}', (.022+.021*i, -.0995, .140), (.024+.021*i, .1675, .142), steel) for i in range(9)]
    out = np.array([-cos(t), sin(t)])                    # away from the front, (x, z)
    for i, z in enumerate((.118, .194)):                 # dials with a grip bar
        d = K.revolve(f'dial_{i}', [(0, .0005), (.0195, .0005), (.0195, .008), (.018, .010), (0, .010)], dark, 32)
        g = K.box(f'grip_{i}', (-.0045, -.017, .0102), (.0045, .017, .0225), steel, .002, 2)
        for ob in (d, g):
            parts.append(K.move(ob, (x(z), -.143, z), (0, -90+tilt, 0)))
    parts.append(K.move(K.box('lamp_field', (-.006, -.010, .0005), (.006, .010, .0015), K.material('office_oven_red', (.25, .03, .04), .3)),
                        (x(.226), -.143, .226), (0, -90+tilt, 0)))
    # the door, modelled upright around its hinge: z up along it, -x outwards
    y0, y1, top = -.105, .1735, .171
    door = K.box('door', (-.0060, y0, .010), (-.0025, y1, top), glass, .0008, 1)
    K.join(door, K.box('sill', (-.0100, y0, .004), (-.0020, y1, .019), grey, .002, 2))
    a, b, z0, z1 = -.030, .112, .1610, .1760
    K.join(door, K.dense(K.box('plate', (-.0085, a, .1550), (-.0055, b, .1715), grey, .0008, 1)))
    bar = K.dense(K.box('bar', (-.0465, a, z0), (-.0370, b, z1), grey, .0025, 2))
    for y in (a+.0065, b-.0065):
        K.join(bar, K.extrude('arm', [(-.0420, z0+.0006), (-.0070, .1575), (-.0070, .1705), (-.0420, z1-.0006)], y-.0065, y+.0065, grey, .001, 1, axes='xzy'))
    K.join(door, bar)
    K.move(door, rot=(0, tilt, 0))
    return parts+[door], {'door': K.hinged(door, (.0025, 0, .0820), (0., limit), 0., (0., -1., 0.))}


@K.model
def small_steel_pot(r=.0586, height=.061, wall=.0016):
    """Small straight steel pot with two wire ears towards +x and -x."""
    steel = K.material('office_oven_steel', (.62, .62, .61), .24, .9)
    prof = [(0, 0), (r-.006, 0), (r-.0035, .0015), (r-.0015, .006), (r-.0012, height-.003), (r, height-.002), (r, height),
            (r-wall-.0015, height), (r-wall-.0025, height-.003), (r-wall-.0028, .007), (r-.008, .0025), (0, .0025)]
    pot = K.revolve('pot', prof, steel, 56)
    for s in (-1, 1):
        line = [(s*(r-.0028), -.020, height-.012), (s*(r+.004), -.020, height-.011), (s*(r+.011), -.014, height-.009),
                (s*(r+.0135), 0, height-.008), (s*(r+.011), .014, height-.009), (s*(r+.004), .020, height-.011),
                (s*(r-.0028), .020, height-.012)]
        K.join(pot, K.sweep('ear', K.smooth(line, 3), K.circle(.0017, 8), steel, (0, 0, 1)))
    return [pot]


@K.model
def office_red_plate(r=.1293, height=.0264, well=.092, t=.0035):
    """Red enamel plate: flat well, short wall, broad sloping rim."""
    red = K.material('office_oven_plate_red', (.72, .075, .045), .16)
    prof = [(0, 0), (well-.006, 0), (well, .001), (well+.007, .012), (r-.002, height-t+.0005), (r, height-.0015),
            (r-.0008, height), (r-.003, height), (well+.005, .012+t), (well-.003, .001+t), (well-.009, t), (0, t)]
    rings = [(well*k/6, 0) for k in range(1, 6)]
    return [K.revolve('plate', [prof[0]]+rings[:5]+prof[1:-1]+[(q-.004, t) for q, _ in rings[::-1]]+[prof[-1]], red, 72)]


@K.model
def steel_jug(r=.036, height=.088):
    """Steel milk jug, its ear towards +x."""
    steel = K.material('office_oven_steel', (.62, .62, .61), .24, .9)
    jug = K.revolve('jug', [(0, 0), (r-.002, 0), (r, .003), (r*.99, height*.45), (r*.90, height*.8), (r*.95, height),
                            (r*.95-.0015, height), (r*.90-.0015, height*.8), (r*.99-.0015, height*.45), (r-.004, .004),
                            (0, .004)], steel, 40)
    ear = K.sweep('ear',
                  K.smooth([(r*.93, 0, height*.86), (r+.016, 0, height*.92), (r+.024, 0, height*.74), (r+.018, 0, height*.42), (r*.98, 0, height*.30)], 4),
                  [(-.006, -.0012), (.006, -.0012), (.006, .0012), (-.006, .0012)], steel, (0, 1, 0))
    return [K.join(jug, ear)]


@K.model
def steel_lid(r=.0613, ring=.0220, rise=.0180, arch=.0340, wire=.0013):
    """Small steel pot lid: rolled rim on a short skirt, a shallow cone up to a round dish, and a wire bow across the dish (along y) to lift it by. Origin on the table under its middle."""
    steel = K.material('office_oven_steel', (.62, .62, .61), .24, .9)
    t = .0014
    under = [(0, .0060), (ring*.55, .0066), (ring*.88, .0110), (ring+.0010, rise-t-.0002), (r-.0085, .0102),
             (r-.0075, .0098), (r-.0070, 0.), (r-.0056, 0.), (r-.0052, .0100), (r-.0012, .0100), (r, .0112), (r, .0124),
             (r-.0012, .0134)]
    over = [(r-.0040, .0130), (r-.0075, .0124), (ring+.0012, rise), (ring-.0004, rise+.0002), (ring*.88-.0012, .0124), (ring*.55, .0082), (0, .0075)]
    lid = K.revolve('lid', under+over, steel, 72)
    w = ring+.0025
    line = [(0, -w, rise-.0016), (0, -w+.0010, rise+.0035), (0, -w*.78, arch-.0075), (0, -w*.50, arch-.0022), (0, -w*.22, arch-.0002), (0, 0, arch)]
    line += [(0, -y, z) for _, y, z in line[-2::-1]]
    return [K.join(lid, K.sweep('bow', K.smooth(line, 5), K.circle(wire, 10), steel, (1, 0, 0)))]


@K.model
def flat_tumbler(r=.040, height=.137, foot=.030, step=.083, rgb=(.035, .035, .040), wall=.0022, sides=10):
    """Stacking bar tumbler: flat sides below, a round wider band above."""
    m, low = K.material('office_oven_cup_%02d%02d%02d' % tuple(round(99*v) for v in rgb), rgb, .22), r*.86
    n = 80
    def ring(q, z, flat):
        a = [2*pi*k/n for k in range(n)]
        f = [1-flat*.75*(1-cos(pi/sides)/cos((t+pi/sides) % (2*pi/sides)-pi/sides)) for t in a]
        return [(q*g*cos(t), q*g*sin(t), z) for t, g in zip(a, f)]
    rows = [(foot-.0015, 0, 1), (foot, .0015, 1), (low, step-.006, 1), (low+.0015, step-.002, 0), (r*.95, step+.004, 0),
            (r-.0006, height-.0012, 0), (r-.0010, height, 0), (r-wall, height, 0), (r*.95-wall, step+.005, 0),
            (low-wall, step-.001, 0), (foot-wall, .006, 0)]
    return [K.loft('cup', [ring(*q) for q in rows], m)]


@K.model
def office_bookend(w=.118, h=.165, foot=.075, t=.0022):
    """Bent black steel bookend with an arch cut out of its upright. The upright stands on y = 0 facing -y, its foot reaches to +y."""
    black = K.material('office_bookend', (.055, .055, .06), .4, .3)
    outline = [(-w/2, 0), (-w/2+.028, 0)]+[(-w/2+.028+.0005*k*0, 0) for k in range(0)]
    half = w/2-.030
    outline += [(-half*cos(pi*k/10), .070+half*sin(pi*k/10)) for k in range(11)]
    outline += [(w/2-.028, 0), (w/2, 0), (w/2, h*.55), (w/2-.012, h*.85), (w/2-.032, h), (-w/2+.032, h), (-w/2+.012, h*.85), (-w/2, h*.55)]
    wall = K.extrude('wall', outline, 0, t, black, axes='xzy')
    return [K.join(wall, K.box('foot', (-w/2, .0005, 0), (w/2, foot, t), black))]


@K.model
def steel_kettle(open_to=1.24):
    """Conical steel electric kettle, 192 mm high, on a black foot: pouring lip towards -x, black handle towards +x, flat black lid hinged at the handle; the joint's angle is 0 when it is shut."""
    steel, black = K.material('office_oven_kettle_steel', (.60, .61, .62), .26, .9), K.material('office_oven_kettle_black', (.035, .035, .038), .42)
    dark = K.material('office_oven_kettle_inside', (.10, .10, .105), .5, .4)
    at = lambda z: .0680+(.0380-.0680)*(z-.0330)/(.1875-.0330)
    foot = K.revolve('foot', [(0, 0), (.0640, 0), (.0660, .002), (.0672, .0318), (0, .0318)], black, 72)
    body = K.revolve('body', [(0, .0322), (.0672, .0322), (.0684, .0345), (.0676, .0368), (at(.1), .1), (.0380, .1875),
                              (.0355, .1875), (at(.1)-.0025, .1), (.0640, .0400), (0, .0400)], steel, 72)
    K.paint(body, dark, lambda c, n: (c.x**2+c.y**2)**.5 < at(c.z)-.0014 and c.z > .038)
    lip = K.extrude('lip', [(-.0365, -.0190), (-.0365, .0190), (-.0540, .0035), (-.0565, 0), (-.0540, -.0035)], .1810, .1874, steel, .001, 1)
    K.join(body, lip)
    wedge = K.loft('wedge', [[(x*s-.0365*(1-s)-dx, y*s, z) for x, y in [(-.0365, -.0180), (-.0365, .0180), (-.0545, .0030),
                               (-.0545, -.0030)]] for z, s, dx in ((.1400, .10, .0075), (.1600, .45, .0040), (.1815, 1.,
                               0.))], steel)
    K.join(body, wedge)
    out = [(.0375, .1890), (.0440, .1850), (.0850, .1910), (.0980, .1830), (.1080, .1660), (.1185, .1200), (.1235, .0880),
           (.1200, .0680), (.1080, .0600), (.0610, .0480), (.0600, .0700),
           (.0900, .0750), (.0990, .0830), (.1000, .1000), (.0965, .1280), (.0880, .1520), (.0730, .1590), (.0590, .1530), (.0520, .1200), (.0480, .1200)]
    grip = K.extrude('handle', out[1:-2]+[(.0560, .1400), (.0465, .1500)], -.0115, .0115, black, .004, 3, axes='xzy')
    parts = [foot, body, grip]
    lid = K.revolve('lid', [(0, -.0110), (.0300, -.0110), (.0310, -.0100), (.0310, .0002), (.0385, .0002), (.0392, .0015),
                            (.0385, .0045), (.0343, .0058), (.0300, .0068), (.0255, .0070), (.0210, .0072), (.0160, .0073),
                            (.0100, .0074), (.0050, .0074), (0, .0074)], black, 64)
    K.join(lid, K.box('tongue', (.0300, -.0140, .0003), (.0500, .0140, .0060), black, .0012, 2))
    K.join(lid, K.box('knob', (.0200, -.0100, -.0150), (.0270, .0100, -.0100), black, .0015, 2))
    K.move(lid, (-.0480, 0, 0))
    return parts+[lid], {'lid': K.hinged(lid, (.0480, 0, .1885), (0., open_to), 0., (0., 1., 0.))}


def _tin_label(path):
    w, h = 1024, 300
    im = Image.new('RGB', (w, h), (26, 26, 66))
    d = ImageDraw.Draw(im)
    for x in (330, 850):
        d.text((x, 85), 'LUNCH', fill=(236, 206, 40), font=ImageFont.load_default(96), anchor='mm')
        d.ellipse((x-150, 170, x+150, 290), fill=(176, 84, 52))
    for x in (60, 590):
        d.rectangle((x-35, 50, x+35, 250), fill=(150, 156, 176))
        for k in range(9):
            d.line((x-30, 62+20*k, x+30, 62+20*k), fill=(40, 40, 80), width=5)
    im.save(path)
    return path


@K.model
def meat_tin(size=(.097, .057, .082)):
    """Rectangular meat tin with rounded corners, dark blue label, green plastic cover. Long side along x."""
    a, b, h = size
    label = K.material('office_oven_tin_label', rough=.35, image=_tin_label(K.TEX/'office_oven_tin_label.png'))
    green = K.material('office_oven_tin_green', (.42, .50, .16), .35)
    ring = lambda q: K.rounded_rect((-a/2+q, -b/2+q), (a/2-q, b/2-q), .016-q*.5, 8)
    tin = K.extrude('tin', ring(.001), 0, h-.009, label, .001, 1)
    uv = tin.data.uv_layers.get('UVMap') or tin.data.uv_layers.new(name='UVMap')
    for f in tin.data.polygons:
        for i in f.loop_indices:
            p = tin.data.vertices[tin.data.loops[i].vertex_index].co
            s = p.x+a/2 if abs(f.normal.y) > .7 and f.normal.y < 0 else a-(p.x+a/2) if abs(f.normal.y) > .7 else None
            uv.data[i].uv = (.17+.31*s/a if s is not None else (.02+.08*(p.y+b/2)/b if abs(f.normal.z) < .5 else .5), p.z/h if abs(f.normal.z) < .5 else .99)
    return [tin, K.loft('cover', [[(x, y, z) for x, y in ring(q)] for z, q in ((h-.0088, 0.), (h-.001, 0.), (h, .001), (h, .004), (h-.0015, .005))], green)]


CABLES = dict(
    black=(.0036, (.03, .03, .033), [(.860, .500), (.726, .447), (.610, .395), (.502, .340), (.417, .290), (.352, .262)]),
    white=(.0019, (.86, .86, .86), [(.689, .294), (.607, .290), (.533, .285), (.469, .282), (.417, .310), (.390, .335), (.368, .370), (.352, .398)]),
    left=(.0022, (.86, .86, .86), [(.843, .565), (.703, .596), (.561, .596), (.490, .572), (.420, .540)]))


@K.model
def table_cables():
    """Three cables lying on a table, x and y those of the arm. z = 0 is the table."""
    parts = []
    for name, (r, rgb, line) in CABLES.items():
        parts.append(K.sweep(name, K.smooth([(x, y, r+.0010+(.0075 if name == 'white' and i == 4 else 0)) for i, (x, y) in enumerate(line)], 8), K.circle(r, 10), K.material(f'office_oven_cable_{name}', rgb, .45), (0, 0, 1)))
    return parts


def _grey_cloth(path):
    n = 768
    g = .55*T._noise(n, n, (260, 260), 5)+.45*T._noise(n, n, (18, 7), 6)
    return T._save(path, T._mix([.150, .155, .160], [.265, .270, .278], np.clip(g, 0, 1)))


@K.model
def cloth_room(table=(.185, 1.140, -.800, .735), ground=-.74, back=2.1, left=.86, right=-2.3, front=-2.0, h=1.75):
    """Table under a grey cloth that hangs over its edges (table: x0, x1, y0, y1; top at z = 0), a grey partition close to its left side, white wall behind with a black screen, dark carpet, lamps in the ceiling."""
    x0, x1, y0, y1 = table
    cloth = K.material('office_oven_cloth', rough=.95, image=_grey_cloth(K.TEX/'office_oven_cloth.jpg'))
    carpet = K.material('office_oven_carpet', (.13, .135, .145), .9)
    wall, grey = K.material('office_oven_wall_b', (.74, .74, .73), .85), K.material('office_oven_partition', (.60, .62, .62), .7)
    black = K.material('office_oven_screen', (.018, .018, .02), .25)
    parts = [K.slab('top', (x0, y0, -.030), (x1, y1, 0.), cloth, .55, .006, 1)]
    for i, (a, b) in enumerate((((x0-.004, y0+.02, -.42), (x0+.004, y1-.02, -.0305)),
                                ((x1-.004, y0+.02, -.36), (x1+.004, y1-.02, -.0305)),
                                ((x0+.02, y0-.004, -.40), (x1-.02, y0+.004, -.0305)),
                                ((x0+.02, y1-.004, -.34), (x1-.02, y1+.004, -.0305)))):
        parts.append(K.box_uv(K.box(f'fall_{i}', a, b, cloth, .002, 1), .55))
    leg = K.material('office_oven_leg', (.30, .31, .32), .4, .6)
    parts += [K.box(f'leg_{i}', (x-.025, y-.025, ground), (x+.025, y+.025, -.0305), leg, .003,
                    1) for i, (x, y) in enumerate(((x0+.09, y0+.09), (x1-.09, y0+.09), (x0+.09, y1-.09), (x1-.09, y1-.09)))]
    parts += [K.box('floor', (front, right, ground-.05), (back, left, ground), carpet), K.box('wall_back', (back, right, ground), (back+.08, left, h), wall),
              K.box('wall_left', (front, left+.001, ground), (back, left+.08, h), grey),
              K.box('wall_right', (front, right-.08, ground), (back, right-.001, h), wall),
              K.box('wall_front', (front-.08, right, ground), (front-.001, left, h), wall),
              K.box('ceiling', (front, right, h+.001), (back, left, h+.06), wall),
              K.box('screen', (back-.05, -.62, .36), (back-.0005, .30, .92), black, .004, 1)]
    lamp = K.material('office_oven_lamp', (1., .98, .95), .5, emit=16.)
    parts += [K.box(f'lamp_{i}', (x-.30, y-.12, h-.03), (x+.30, y+.12, h-.001), lamp, .002,
                    1) for i, (x, y) in enumerate(((.1, -.55), (.1, .45), (-1.1, -.55), (-1.1, .45), (.75, -1.7), (.85, 0.)))]
    return K.cut_up(parts)


@K.model
def office_black_mug(r=.0420, height=.0990, wall=.0042, reach=.0690, low=.0190, high=.0800):
    """Matt black stoneware mug with a round lower edge and a wide handle towards +x."""
    black = K.material('office_oven_mug_black', (.030, .030, .032), .38)
    side = [(r, .012+(height-.0145)*k/21) for k in range(1, 21)]
    inner = [(r-wall, height-.0025-(height-.0205)*k/20) for k in range(21)]
    prof = [(0, .0010), (.0330, .0010), (.0338, 0), (.0362, 0), (.0385, .0016), (.0406, .0050), (.0417, .0090), (r, .0120)]+side
    prof += [(r-.0004, height-.0012), (r-.0014, height), (r-wall+.0014, height),
             (r-wall+.0004, height-.0010)]+inner+[(r-wall-.0040, .0090), (r-wall-.0100, .0062), (.0140, .0060), (0, .0060)]
    mug = K.revolve('mug', prof, black, 64)
    line = [(r-.0016, 0, high-.0060), (r+.0100, 0, high-.0040), (reach-.0100, 0, high-.0045), (reach-.0040, 0, high-.0150),
            (reach-.0040, 0, low+.0230), (reach-.0110, 0, low+.0080), (r+.0070, 0, low+.0035), (r-.0016, 0, low+.0035)]
    return [K.join(mug, K.sweep('handle', K.smooth(line, 4), K.rounded_rect((-.0062, -.0035), (.0062, .0035), .0028, 3), black, (0, 1, 0)))]


@K.model
def flat_reel(r=.0350, height=.0230, hole=.0080, side=(.90, .90, .89), band=(.72, .66, .42)):
    """Ribbon on a flat card reel, lying."""
    name = '%02d%02d%02d' % tuple(round(99*v) for v in side)
    white = K.material(f'office_oven_reel_{name}', side, .5)
    ribbon = K.material('office_oven_ribbon_%02d%02d%02d' % tuple(round(99*v) for v in band), band, .4)
    reel = K.revolve('reel',
                     [(hole, 0), (r, 0), (r, .0018), (r-.004, .0020), (r-.004, height-.0020), (r, height-.0018), (r, height), (hole, height)],
                     white, 56)
    return [K.paint(reel, ribbon, lambda c, n: .0019 < c.z < height-.0019 and c.x**2+c.y**2 > (r-.01)**2) or reel]


@K.model
def flat_round_tin(r=.0350, height=.0180):
    """Flat round tin of thread: white rim, teal lid."""
    white, teal = K.material('office_oven_tin_white', (.86, .90, .90), .3), K.material('office_oven_tin_teal', (.05, .42, .47), .3)
    tin = K.revolve('tin', [(0, 0), (r-.002, 0), (r-.001, .001), (r-.001, height*.55), (r, height*.56), (r, height-.002),
                            (r-.002, height), (r*.80, height), (r*.78, height-.0012), (0, height-.0012)], white, 56)
    K.paint(tin, teal, lambda c, n: c.z < height*.5 and c.x**2+c.y**2 > (r*.9)**2 or c.x**2+c.y**2 < (r*.79)**2 and c.z > height*.5)
    return [tin]


@K.model
def gift_bow(rgb=(.70, .52, .10), r=.030, height=.026):
    """Star-shaped gift bow of shiny ribbon."""
    shiny = K.material('office_oven_bow_%02d%02d%02d' % tuple(round(99*v) for v in rgb), rgb, .22, .5)
    parts = []
    for ring, (n, q, z, lift) in enumerate(((8, r, .0010, 14), (7, r*.72, .0060, 34), (5, r*.45, .0110, 58))):
        for k in range(n):
            leaf = K.extrude('leaf', [(.001, -.0010), (q*.55, -.0050), (q, 0), (q*.55, .0050), (.001, .0010)], 0, .0014+.0020*(ring == 0), shiny)
            parts.append(K.move(K.move(leaf, (0, 0, 0), (0, -lift, 0)), (0, 0, z), (0, 0, 360*k/n+17*ring)))
    core = K.revolve('core', [(0, 0), (.006, 0), (.006, .013), (0, .015)], shiny, 12)
    for p in parts:
        K.join(core, p)
    return [core]


BRICK_U, BRICK_H = .0313, .0400
BRICKS = dict(blue=(.030, .085, .50), green=(.010, .36, .085), yellow=(.86, .78, .02), red=(.72, .035, .025))


def _brick(name, nx, ny, colour, at=(0, 0, 0), layers=1, hollow=True, step=None):
    m = K.material(f'office_oven_brick_{colour}', BRICKS[colour], .30)
    x, y, h = nx*BRICK_U/2-.0002, ny*BRICK_U/2-.0002, BRICK_H*layers
    b = K.box(name, (-x, -y, 0), (x, y, h), m, .0014, 2)
    if step:
        K.dense(b, step)
    if hollow:
        for i in range(nx):
            for j in range(ny):
                cx, cy, q = (i-(nx-1)/2)*BRICK_U, (j-(ny-1)/2)*BRICK_U, BRICK_U/2-.0016
                K.cut(b, K.box('cell', (cx-q, cy-q, -.01), (cx+q, cy+q, h-.004), m))
    for i in range(nx):
        for j in range(ny):
            s = K.revolve('stud',
                          [(0, -.002), (.0112, -.002), (.0112, .0060)]+[(.0112*cos(t), .0060+.0105*sin(t)) for t in (.4, .8, 1.2)]+[(0, .0165)],
                          m, 20)
            K.join(b, K.move(s, ((i-(nx-1)/2)*BRICK_U, (j-(ny-1)/2)*BRICK_U, h)))
    return K.move(b, at)


@K.model
def small_brick(nx=4, ny=1, colour='blue', layers=1):
    """Big plastic building brick for small children, open below: nx studs along x, ny along y, studs up, origin under its middle. 31.3 mm a stud, 40 mm high."""
    return [_brick('brick', nx, ny, colour, layers=layers)]


@K.model
def brick_tower():
    """Blue 2 x 2 brick with a green 2 x 1 brick clipped on its rear half (towards +x), one body, both 62 mm wide (along y)."""
    blue = _brick('tower', 2, 2, 'blue', hollow=False, step=.0045)
    return [K.join(blue, _brick('upper', 1, 2, 'green', (BRICK_U/2, 0, BRICK_H-.0004), hollow=False, step=.0045))]


@K.model
def office_bench(length=2.9, depth=.62, top=.16):
    """White laboratory bench with a black front, a black frame of a 3D printer, a white carton and a tub of orange cables on it. Origin at the height of the table before it, x to the back, long side along y."""
    white = K.material('office_oven_bench_white', (.84, .85, .86), .35)
    black, steel = K.material('office_oven_bench_black', (.045, .046, .05), .5), K.material('office_oven_clear', (.42, .44, .46), .12)
    y = length/2
    parts = [K.box('plate', (0, -y, top-.03), (depth, y, top), white, .003, 1), K.box('front', (.03, -y+.02, -.62), (depth, y-.02, top-.0305), black)]
    a, b, z0, z1, t = -.62, -.17, top+.0005, top+.50, .012
    frame = [((u, v, z0), (u+2*t, v+2*t, z1)) for u in (.10, .50) for v in (a, b)]
    parts += [K.box(f'post_{i}', *q, black, .001, 1) for i, q in enumerate(frame)]
    parts += [K.box('printer_top', (.10, a, z1+.0005), (.524, b+.024, z1+.045), black, .002, 1),
              K.box('printer_bed', (.14, a+.05, top+.07), (.49, b-.03, top+.085), black, .002, 1),
              K.box('printer_foot', (.13, a+.03, top+.0005), (.495, b-.01, top+.0695), black, .003, 1)]
    parts += [K.box('carton', (.10, .02, top+.0005), (.20, .15, top+.20), white, .002, 1)]
    tub = K.box('tub', (.10, .28, top+.0005), (.42, .72, top+.13), steel, .01, 2)
    K.cut(tub, K.box('hollow', (.108, .288, top+.01), (.412, .712, top+.2), steel))
    parts.append(tub)
    line = [(.26+.11*cos(.9*k)*(1+.2*sin(2.1*k)), .50+.17*sin(.9*k), top+.030+.0085*k+.006*sin(3*k)) for k in range(15)]
    parts.append(K.sweep('cable', K.smooth(line, 6), K.circle(.0065, 8), K.material('office_oven_cable_orange', (.80, .36, .05), .5), (0, 0, 1)))
    return parts


@K.model
def office_white_pan(r=.0845, height=.0830, wall=.0022, foot=.0745, reach=.225):
    """White enamel saucepan, black inside, a white sleeve and a pale wooden handle towards +x."""
    white, black = K.material('office_oven_enamel', (.84, .83, .79), .28), K.material('office_oven_pan_inside', (.035, .035, .038), .45)
    wood = K.material('office_oven_pan_wood', (.80, .60, .34), .5)
    prof = [(0, 0), (foot-.004, 0), (foot, .002), (r-.0025, .016), (r-.0008, .030), (r, height-.0012), (r-.0008, height),
            (r-wall+.0006, height), (r-wall, height-.0010), (r-wall-.0010, .031), (r-wall-.0035, .018), (foot-.003, .0055),
            (0, .0050)]
    prof = prof[:-1]+[(foot*k/4, .0052) for k in (3, 2, 1)]+prof[-1:]
    pan = K.revolve('pan', prof, white, 72)
    K.paint(pan, black, lambda c,
            n: c.z > .0045 and (c.x**2+c.y**2)**.5 < (r-wall-.0002 if c.z > .031 else r-wall-.0002-(.031-c.z)*.32) and (n.z > .3 or n.x*c.x+n.y*c.y < 0))
    a = height-.019
    sleeve = K.sweep('sleeve', [(r-.0030, 0, a), (r+.008, 0, a), (r+.0196, 0, a+.001)], K.oval(0, 0, .0095, .0070, .0070, 2.4, 24), white, (0, 1, 0))
    K.join(pan, sleeve)
    b = a+.001
    n = 24                                               # a ring every 4 to 5 mm, as jaws hold it
    rings = []
    for k in range(n+1):
        u = k/n
        w, t = .0125-.0014*u, .0090-.0008*u
        rings.append([(r+.0198+(reach-.024-r-.0198)*u, y*w, b+.011*u**1.2+z*t) for y, z in K.oval(0, 0, 1., 1., 1., 2.6, 28)])
    grip = K.loft('grip', rings, wood)
    b += .001
    end = K.box('end', (reach-.0242, -.0110, b+.002), (reach, .0110, b+.018), white, .003, 2)
    K.cut(end, K.extrude('eye', K.oval(reach-.0095, 0, .0055, .0055, .0055), 0, .2, white))
    return [K.join(K.join(pan, grip), end)]


@K.model
def office_glass_lid(r=.0875, skirt=.0790, deep=.0100, top=.0300, knob=.0180, height=.0660):
    """Domed glass lid with a steel rim and a round wooden knob. There is no glass: the dome is drawn as a solid grey. The skirt under the rim fits into the pan. Origin under its middle, at the lower edge of the skirt."""
    steel, glass = K.material('office_oven_steel', (.62, .62, .61), .24, .9), K.material('office_oven_lid_glass', (.34, .35, .36), .10)
    wood = K.material('office_oven_knob', (.58, .34, .16), .5)
    z0 = deep
    dome = [(q, z0+.0045+(top-z0-.0045)*(1-(q/skirt)**2)**.8) for q in (skirt*.97, skirt*.9, skirt*.78, skirt*.64, skirt*.48, skirt*.32, skirt*.18)]
    under = [(q, z-.0035) for q, z in dome[::-1]]
    prof = [(0, top-.0035)]+under+[(skirt-.0016, z0+.0005), (skirt-.0016, 0), (skirt-.0002, 0), (skirt, z0-.0004),
                                   (r-.0012, z0-.0004), (r, z0+.0008), (r, z0+.0034), (r-.0012, z0+.0050),
                                   (skirt, z0+.0054)]+dome+[(0, top)]
    lid = K.revolve('lid', prof, glass, 80)
    K.paint(lid, steel, lambda c, n: (c.x**2+c.y**2)**.5 > skirt-.0025)
    K.join(lid, K.revolve('neck', [(0, top-.002), (.008, top-.002), (.008, .0345), (0, .0345)], steel, 24))
    n = 9
    side = [(knob, .0350+(height-.0370)*k/n) for k in range(n+1)]
    return [K.join(lid, K.revolve('knob', [(0, .0338), (knob-.0015, .0338)]+side+[(knob-.0020, height), (knob*.5, height), (0, height)], wood, 40))]


@K.model
def toy_toolbox(length=.262, plank=.060, top=.1040, nut=.0190, proud=.0150):
    """Wooden toy tool box, one body: a pale plank with holes on top, a hexagon nut in its middle, two blue ends, a red handle bar before it and a red rail below. The open side faces -x, long side along y."""
    pale, back = K.material('office_oven_plank', (.83, .72, .52), .55), K.material('office_oven_box_back', (.70, .58, .44), .6)
    blue, red, steel = K.material('office_oven_box_blue', (.020, .115, .55), .40), K.material('office_oven_box_red', (.74, .10, .025), .35), K.material('office_oven_nut', (.36, .37, .38), .35, .7)
    hole = K.material('office_oven_hole', (.20, .15, .10), .8)
    y, x0, t = length/2, -plank/2, .010
    a = K.box('toolbox', (x0, -y, top-.0085), (-x0, y, top), pale, .0008, 1)
    for k, (u, v) in enumerate([(0, s*w) for s in (-1, 1) for w in (.035, .068)]):
        K.cut(a, K.move(K.revolve('hole', [(0, top-.004), (.0050, top-.004), (.0050, top+.01), (0, top+.01)], hole, 20), (u, v, 0)))
    side = [(-x0, .0050), (-x0, top-.0083), (x0+.004, top-.0083), (x0-.050, top-.036), (x0-.050, .0170), (x0-.010, .0050)]
    for s in (-1, 1):
        K.join(a, K.extrude('end', side, min(s*(y-.002), s*(y-.002-t)), max(s*(y-.002), s*(y-.002-t)), blue, .001, 1, axes='xzy'))
    K.join(a, K.box('back', (-x0-.008, -y+.006, .0), (-x0-.001, y-.006, top-.0080), back))
    K.join(a, K.box('floor', (x0-.006, -y+.006, .0), (-x0-.004, y-.006, .0070), back))
    K.join(a, K.box('rail', (x0-.004, -y+.035, .0060), (x0+.012, y-.035, .0160), red, .001, 1))
    K.join(a, K.move(K.revolve('bar', [(0, -y+.008), (.0075, -y+.008), (.0075, y-.008), (0, y-.008)], red, 24), (x0-.036, 0, top-.050), (90, 0, 0)))
    n = K.extrude('nut', [(nut/3**.5*cos(pi*k/3), nut/3**.5*sin(pi*k/3)) for k in range(6)], top-.002, top+proud, steel, .0010, 1)
    K.dense(n, .0040)
    bore = K.revolve('bore', [(0, top+proud-.003), (.0048, top+proud-.003), (.0048, top+proud+.01), (0, top+proud+.01)], hole, 20)
    return [K.join(a, K.cut(n, bore))]


@K.model
def mint_mug(r=.0445, height=.098):
    """Mint green steel mug with a bare steel rim and a black handle towards +x."""
    mint, steel = K.material('office_oven_mint', (.28, .60, .53), .4), K.material('office_oven_steel', (.62, .62, .61), .24, .9)
    black = K.material('office_oven_mug_black', (.030, .030, .032), .38)
    q = .0385
    mug = K.revolve('mug', [(0, 0), (q-.002, 0), (q, .002), (r, height*.55), (r, height-.0010), (r-.0010, height),
                            (r-.0025, height-.0005), (r-.0035, height*.55), (q-.004, .006), (0, .006)], mint, 64)
    K.paint(mug, steel, lambda c, n: c.z > height-.010 or (c.x**2+c.y**2)**.5 < q-.003 and c.z > .004 or n.x*c.x+n.y*c.y < -.01)
    ear = K.sweep('ear', K.smooth([(r-.002, 0, height*.84), (r+.016, 0, height*.86), (r+.030, 0, height*.76),
                                   (r+.030, 0, height*.42), (r+.018, 0, height*.30),
                                   (r-.003, 0, height*.32)], 5), K.rounded_rect((-.0060, -.0032), (.0060,
                                   .0032), .0025, 3), black, (0, 1, 0))
    return [K.join(mug, ear)]


@K.model
def office_screwdriver():
    """Short red screwdriver lying along x, tip towards +x; origin in the middle on the table."""
    red, steel = K.material('office_oven_box_red', (.74, .10, .025), .35), K.material('office_oven_steel', (.62, .62, .61), .24, .9)
    g = K.extrude('grip', [(.0095*cos(pi*k/4+pi/8), .0095*sin(pi*k/4+pi/8)) for k in range(8)], -.050, .012, red, .0015, 2)
    K.join(g, K.revolve('blade', [(0, .010), (.0042, .010), (.0042, .044), (.0026, .050), (0, .050)], steel, 16))
    return [K.move(K.move(g, (0, 0, 0), (0, 90, 0)), (0, 0, .0091))]
