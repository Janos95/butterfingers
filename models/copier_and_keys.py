"""Copier and keys. Sizes from the videos named in each sim."""
from math import cos, pi, sin

import numpy as np

from models import kit as K


# ---- Ricoh MP C305 copier with its four toner bottles (HoloAssist z157-aug-27-22-printer_big) ----
LONG, KNOB, SHOULDER, TIP = .425, .0180, .382, .425       # along the black bottle from the face of its knob: whole length; the knob's length; where the head's shoulder is


def _bottle(name, r, mat, long=.318, rk=.0178):
    """Body of a toner bottle along +y, the knob's face at y = 0: knob, neck, plain cylinder, seven bands with slanting grooves."""
    q = [(0, .0012), (rk-.0060, .0008), (rk-.0025, 0), (rk, .0028), (rk+.0002, .0080), (rk, .0135), (rk-.0030, KNOB),
         (.0108, KNOB+.0015), (.0105, .0225), (.0112, .0262), (r-.0050, .0268), (r-.0010, .0290), (r, .0330)]
    q += [(r, s) for s in np.arange(.038, .0721, .005)]
    n, a, b = 7, .0745, long-.0065
    p = (b-a)/n
    for i in range(n):                                   # a deep groove before each band and a shallow one in its middle
        s = a+i*p
        q += [(r-.0024, s+.0026), (r-.0024, s+.0042), (r, s+.0068), (r, s+.0115), (r, s+p/2-.0010), (r-.0010, s+p/2+.0006),
              (r-.0010, s+p/2+.0016), (r, s+p/2+.0032), (r, s+p/2+.0085), (r, s+p)]
    q += [(r-.0030, b+.0030), (r-.0045, long), (0, long)]
    ob = K.revolve(name, q, mat, 40)
    for v in ob.data.vertices:                           # the grooves run slanting over the top, as a thread does
        s = v.co.z
        w = np.clip((s-.060)/.020, 0, 1)*np.clip((b+.004-s)/.020, 0, 1)
        v.co.z = s+.18*w*v.co.x
    return K.move(ob, rot=(-90, 0, 0))


def _dee(r, flat, grow=0., n=30):
    """Round below, cut flat at z = flat: outline in x, z, against the clock."""
    r, flat = r+grow, flat+grow
    a = np.arcsin(flat/r)
    return [(r*cos(t), r*sin(t)) for t in np.linspace(pi-a, 2*pi+a, n)]


@K.model
def copier_toner():
    """Black toner bottle, 425 long, 57 thick; its head is black, flat on top where the label is, and carries a nose. Lies along +y, label up, origin on the axis at the face of the knob."""
    grey, black = K.material('copier_grey', (.34, .38, .40), .28), K.material('copier_black', (.035, .036, .04), .35)
    white, ink = K.material('copier_white', (.90, .90, .90), .5), K.material('copier_ink', (.15, .15, .16), .6)
    red, yellow = K.material('copier_red', (.80, .22, .20), .5), K.material('copier_yellow', (.93, .77, .10), .5)
    parts = [_bottle('bottle', .0285, grey)]
    parts.append(K.move(K.revolve('collar', [(0, .3182), (.0255, .3182), (.0275, .3195), (.0275, .3235), (.0255, .3250), (0, .3250)], black, 40),
                        rot=(-90, 0, 0)))
    head = K.loft('head', [[(x*k, y, z*k) for x, z in _dee(.0235, .0180)] for y, k in ((.3248, 1), (.336, 1), (.348, 1),
            (.360, 1), (.370, 1), (.378, 1), (SHOULDER, .86))], black)
    rod = K.revolve('rod', [(0, .3810), (.0052, .3810), (.0052, .395), (.0052, .408), (.0052, TIP-.003), (.0030, TIP), (0, TIP)], black, 20)
    parts.append(K.join(head, K.move(rod, rot=(-90, 0, 0))))
    for i, x in enumerate((-.0105, .0105)):
        parts.append(K.move(K.revolve(f'post_{i}', [(0, .3815), (.0036, .3815), (.0036, .3930), (.0036, .4030), (.0020, .4050), (0, .4050)], black, 16),
                            (x, 0, -.002), (-90, 0, 0)))
    z = .0180
    parts.append(K.box('label', (-.0110, .3290, z-.0010), (.0110, .3620, z+.0002), white))
    parts.append(K.extrude('sign', [(-.0095, .3530), (-.0010, .3530), (-.0052, .3605)], z, z+.0003, yellow))
    for i, (x, y) in enumerate(((.0050, .3565), (-.0050, .3460), (.0050, .3460))):
        ring = K.revolve(f'ban_{i}', [(.0030, 0), (.0042, 0), (.0042, .0003), (.0030, .0003)], red, 20)
        parts.append(K.move(ring, (x, y, z+.00005)))
    parts += [K.box(f'line_{i}', (-.0085, .3310+.0028*i, z), (.0085, .3322+.0028*i, z+.0003), ink) for i in range(3)]
    parts.append(K.extrude('arrow',
                           [(.0030, .3640), (.0058, .3640), (.0058, .3690), (.0080, .3690), (.0044, .3745), (.0008, .3690), (.0030, .3690)],
                           z-.0010, z+.0002, white))
    k = [(-.0090, .3640), (-.0070, .3640), (-.0070, .3672), (-.0040, .3640), (-.0016, .3640), (-.0054, .3682),
         (-.0018, .3725), (-.0042, .3725), (-.0070, .3692), (-.0070, .3725), (-.0090, .3725)]
    parts.append(K.extrude('letter', k, z-.0010, z+.0002, white))
    return parts


HOLE, COLOURS = .03025, (.0745, .1420, .2130)             # radius of the black bottle's hole: 1.75 mm of air all round; the axes of the other three


@K.model
def copier():
    """The copier with its front flap folded down. Origin on the axis of the black bottle's place, level with the knobs' faces; +y goes into the machine."""
    pale, white = K.material('copier_pale', (.80, .79, .76), .45), K.material('copier_flap', (.90, .90, .90), .4)
    black, plate = K.material('copier_inside', (.030, .030, .033), .5), K.material('copier_plate', (.055, .056, .06), .45)
    mid = K.material('copier_mid', (.16, .165, .175), .45)
    metal, sign = K.material('copier_screw', (.70, .70, .72), .3, .8), K.material('copier_sign', (.90, .90, .90), .5)
    x0, x1, a0, a1 = -.047, .455, -.0315, .412
    parts = [K.box('side_left', (x0, .004, -.158), (a0, .50, .060), pale, .003, 2), K.box('side_right', (a1, .004, -.158), (x1, .50, .060), pale, .003, 2)]
    parts.append(K.extrude('hood', [(.004, .0412), (.50, .0412), (.50, .105), (.10, .100), (.012, .080), (.004, .070)], x0, x1, pale, .003, 2, 'yzx'))
    parts.append(K.box('vent_sign', (.030, .0030, .046), (.062, .0045, .056), sign))
    front = K.box('front_plate', (a0+.0002, .015, -.081), (.268, .019, .0410), plate)
    for r, x in ((HOLE, 0), *((.0250, x) for x in COLOURS)):
        K.cut(front, K.move(K.revolve('hole', [(0, -.03), (r+.0012, -.03), (r+.0012, .0149), (r, .0163), (r, .03), (0, .03)], plate, 48),
                            (x, 0, 0), (-90, 0, 0)))
    parts.append(front)
    parts.append(K.box('cover', (.2682, .001, -.081), (a1-.0002, .030, .0410), mid, .002, 2))
    parts.append(K.box('strip', (a0+.0002, -.004, -.156), (a1-.0002, .030, -.0812), mid, .002, 2))
    # inside: the black bottle lies on two rails; above it the hood, on its left the machine's wall, on its right the next bottle's box
    r = HOLE+.0001
    for i, s in enumerate((-1, 1)):
        t = 35*pi/180
        rail = K.box(f'rail_{i}', (-.0040, .0192, -.0090), (.0040, .3290, 0), black, .0008, 1)
        parts.append(K.move(K.move(rail, rot=(0, -s*35, 0)), (s*r*sin(t), 0, -r*cos(t))))
    parts.append(K.box('boxes', (.0400, .0192, -.081), (.268, .0215, .0408), black))
    parts.append(K.box('wall_inside', (.0385, .0192, -.060), (.0398, .4500, .0408), black))
    block = K.box('socket', (a0+.0002, .3300, -.060), (.0383, .4500, .0408), black)
    seat = _dee(.0235, .0180, .0015)
    c = -.0012
    K.cut(block, K.loft('mouth', [[(x*k, y, z*k+c) for x, z in seat] for y, k in ((.3290, 1.34), (.3390, 1.0), (.3825, 1.0))], black))
    K.cut(block, K.move(K.revolve('nose_hole', [(0, .38), (.0185, .38), (.0185, .4320), (0, .4320)], black, 32), (0, 0, c), (-90, 0, 0)))
    parts.append(block)
    for i, (x, rgb) in enumerate(zip(COLOURS, ((.42, .56, .62), (.52, .27, .25), (.72, .68, .32)))):
        parts.append(K.move(_bottle(f'neighbour_{i}', .0230, K.material(f'copier_toner_{i}', rgb, .25)), (x, 0, 0)))
    # what stands out of the front plate below the bottles
    for i, x in enumerate((.056, .130, .203, .240)):
        for z, q in ((-.052, .0095), (-.074, .0065)):
            parts.append(K.move(K.revolve(f'wheel_{i}_{z}', [(0, 0), (.0030, 0), (.0035, .0010), (q, .0010), (q, .0100), (0, .0100)], mid, 24),
                                (x, .0052, z), (-90, 0, 0)))
    for i, (x, z) in enumerate(((.038, .024), (.105, .025), (.175, .026), (.0475, -.0150), (.1165, -.0140), (.186, -.013), (.018, -.045))):
        parts.append(K.move(K.revolve(f'screw_{i}', [(0, 0), (.0030, 0), (.0036, .0010), (.0036, .0020), (0, .0020)], metal, 16), (x, .0131, z), (-90, 0, 0)))
    for i, (x, rgb) in enumerate(((.0370, (.88, .88, .88)), (.1090, (.15, .50, .75)), (.1780, (.80, .15, .45)), (.2460, (.90, .80, .12)))):
        parts.append(K.box(f'tag_{i}', (x-.0035, .0140, -.0090), (x+.0035, .0149, .0110), K.material(f'copier_tag_{i}', rgb, .5)))
    for i, x in enumerate((-.012, .030, .165, .236)):
        parts.append(K.box(f'clip_{i}', (x-.006, -.0065, -.1080), (x+.006, -.0041, -.0860), K.material('copier_clip', (.45, .46, .48), .4)))
    parts.append(K.box('warning', (.075, -.0049, -.1200), (.112, -.0041, -.1060), sign))
    # below: drawers down to the floor, the flap hanging open in front of them
    parts.append(K.box('drawer', (x0, -.005, -.3300), (x1, .50, -.1585), white, .004, 2))
    for i in range(3):
        parts.append(K.box(f'cassette_{i}', (x0, -.005, -.4720-.105*i), (x1, .50, -.3710-.105*i), white, .004, 2))
    parts.append(K.box('body', (x0+.002, .002, -.3705), (x1-.002, .50, -.3305), pale))
    parts.append(K.box('foot', (x0+.02, .02, -.80), (x1-.02, .48, -.6825), mid))
    flap = K.box('flap', (x0, -.258, -.018), (x1, -.002, 0), white, .003, 2)
    parts.append(K.move(flap, (0, -.006, -.2430), (-5, 0, 0)))
    parts.append(K.box('panel', (.185, -.090, .118), (.450, .090, .160), mid, .006, 3))
    parts.append(K.box('screen', (.225, -.060, .1595), (.335, .040, .1606), K.material('copier_screen', (.10, .13, .17), .15)))
    parts.append(K.box('post', (.300, .0905, .1010), (.450, .30, .200), pale, .004, 2))
    parts.append(K.box('scanner', (x0+.004, .140, .2210), (x1, .50, .335), mid, .008, 3))
    parts.append(K.box('scanner_back', (x0+.004, .380, .1000), (.2990, .50, .2205), mid, .003, 2))
    return parts


@K.model
def copier_corner(floor=-.80, left=-.120, front=.086, back=.56, right=.60, near=-1.9, high=1.5):
    """Beige cabinet on the left of the copier, walls and floor around."""
    from models.room import lamps
    beige, wall = K.material('copier_beige', (.66, .63, .54), .5), K.material('copier_wall', (.80, .79, .75), .85)
    ground = K.material('copier_floor', (.20, .20, .21), .7)
    grip = K.material('copier_hinge', (.74, .72, .64), .4)
    parts = [K.box('floor', (-2.4, near-.2, floor-.1), (right+.2, back+.2, floor), ground),
             K.box('wall_back', (-2.4, back, floor), (right+.2, back+.2, high), wall),
             K.box('wall_right', (right, near, floor), (right+.2, back, high), wall),
             K.box('wall_left', (-2.4, near, floor), (-2.2, back, high), wall),
             K.box('wall_near', (-2.4, near-.2, floor), (right+.2, near, high), wall),
             K.box('ceiling', (-2.4, near-.2, high), (right+.2, back+.2, high+.1), wall)]
    parts += [K.box('cabinet', (left-.90, front+.020, floor+.0002), (left, back-.0002, 1.10), beige, .003, 2),
              K.box('cabinet_door_0', (left-.448, front, floor+.06), (left-.012, front+.0198, 1.08), beige, .003, 2),
              K.box('cabinet_door_1', (left-.888, front, floor+.06), (left-.452, front+.0198, 1.08), beige, .003, 2)]
    parts += [K.box(f'hinge_{i}', (left-.0115, front-.004, z-.045), (left-.001, front+.0195, z+.045), grip, .003, 2) for i, z in enumerate((-.45, 0., .75))]
    return parts+lamps([(-1.2, -1.0), (.0, -.9), (-.2, .1)], high)


# ---- wooden key board "HOME" with eight cup hooks, and key rings (Neocambrian-UMI-1000, episode 7655) ----
PITCH, HOOK_R, HOOK_D, HOOK_WIRE = .0294, .0040, .0055, .0010        # distance of the hooks; middle radius of a hook's bow, how far its middle stands before the board, half its wire
TIP_ANGLE = 50.


def _ring(name, r, axial, radial, mat, n=48):
    """A flat round ring, outside radius r; axis along z."""
    a, b, c = axial/2, radial, min(axial, radial)*.28
    return K.revolve(name, [(r-b, -a+c), (r-b+c, -a), (r-c, -a), (r, -a+c), (r, a-c), (r-c, a), (r-b+c, a), (r-b, a-c)], mat, n)


def _bow(name, r, wire, mat, a0, a1, n=20, k=8):
    """A bent wire in the plane y, z about the origin from angle a0 to a1 (degrees, 0 = towards -y, 90 = up)."""
    p = [(0., -r*cos(t), r*sin(t)) for t in np.radians(np.linspace(a0, a1, n))]
    return K.sweep(name, p, K.circle(wire, k), mat)


@K.model
def key_hanger_board():
    """Origin on the front face at the first (left) hook's shank; hooks at x = 0, .0294, ...; -y is out of the wall."""
    from models import textures as T
    wood = K.material('copier_wood', (.47, .31, .16), .55)
    dark, steel = K.material('copier_grain', (.33, .20, .10), .6), K.material('copier_hook', (.86, .84, .80), .22, .85)
    grey = K.material('copier_wallpaint', (.80, .80, .81), .9)
    top, lo = .092, -.0070
    parts = [K.extrude('board', [(-.0155, lo), (.2120, lo), (.2150, .040), (.2170, top-.012), (.2150, top), (.10, top+.006),
                                 (-.0190, top), (-.0210, top-.002), (-.0205, .040)], 0, .0050, wood, .0006, 1, 'xzy')]
    x = .030
    o = top+.003                                         # HOME on top: H, a house, M, E
    for i, (a, b, c, d) in enumerate(((0, 0, .008, .034), (.018, 0, .026, .034), (.007, .013, .019, .021))):
        parts.append(K.box(f'h_{i}', (x+a, .0001+.0002*(i == 2), o+b), (x+c, .0049-.0002*(i == 2), o+d), wood))
    house = K.extrude('house', [(x+.030, o), (x+.058, o), (x+.062, o+.022), (x+.044, o+.040), (x+.027, o+.022)], .0001, .0049, wood, axes='xzy')
    K.cut(house, K.extrude('heart',
                           [(x+.044, o+.008), (x+.053, o+.018), (x+.050, o+.024), (x+.044, o+.020), (x+.038, o+.024), (x+.035, o+.018)],
                           -.01, .02, wood, axes='xzy'))
    parts.append(house)
    m = [(0, 0), (.007, 0), (.007, .018), (.013, .006), (.019, .018), (.019, 0), (.026, 0), (.026, .031), (.019, .031), (.013, .018), (.007, .031), (0, .031)]
    parts.append(K.extrude('m', [(x+.064+p, o+q) for p, q in m], .0001, .0049, wood, axes='xzy'))
    e = [(0, 0), (.019, 0), (.019, .007), (.008, .007), (.008, .012), (.016, .012), (.016, .017), (.008, .017),
         (.008, .022), (.019, .022), (.019, .028), (0, .028)]
    parts.append(K.extrude('e', [(x+.093+p, o+q-.001) for p, q in e], .0001, .0049, wood, axes='xzy'))
    for i, (a, b, c, d) in enumerate(((-.012, .040, -.008, .072), (.010, .018, .072, .0215), (.088, .038, .092, .072), (.105, .017, .165, .0205))):      # the slots in it, only painted: thin dark plates let in
        parts.append(K.box(f'slot_{i}', (a, -.0003, b), (c, .0010, d), dark))
    for i in range(8):
        h = _bow(f'hook_{i}', HOOK_R, HOOK_WIRE, steel, 180., 360.+TIP_ANGLE, 22)
        # shank: from inside the board to where the bow begins, a little below its middle so that the two run into each other
        s = K.sweep(f'shank_{i}',
                    [(0, .0035, 0), (0, .0025, 0), (0, .0006+HOOK_D-HOOK_R-.0010, 0), (0, HOOK_D-HOOK_R-.0006-.0004, 0)],
                    K.circle(HOOK_WIRE*1.02, 8), steel)
        parts += [K.move(h, (i*PITCH, -HOOK_D, 0)), K.move(s, (i*PITCH, -.0002, 0))]
    return parts


def _tag(eye, colour, name, shape):
    """What hangs on a key ring beside the key: an eye, 33 mm of chain and a plate. Origin in the middle of the eye, whose hole looks along x. The chain is stiff (stand-in)."""
    steel = K.material('copier_chain', (.72, .72, .73), .28, .85)
    parts = [K.move(_ring('eye', .0052, .0017, .0017, steel, 24), rot=(0, 90, 0))]
    for i in range(5):
        l = K.sweep(f'link_{i}', [(0, -.0014*cos(t), .0036*sin(t)) for t in np.linspace(0, 2*pi, 13)[:-1]]+[(0, -.0014, 0)], K.circle(.00075, 6), steel)
        parts.append(K.move(l, (0, 0, -.0083-.0056*i), (0, 0, 90*(i % 2))))
    parts.append(K.move(K.extrude('plate', shape, -.0020, .0020, colour, .0006, 1, 'xzy'), (0, 0, -.0340)))
    return parts


@K.model
def metal_key_ring(r=.01425, dark=False):
    """Key ring, axis along y, origin in its middle."""
    return [K.move(_ring('ring', r, .0026, .0020,
                         K.material('copier_ring_dark' if dark else 'metal_key_ring', (.42, .42, .44) if dark else (.80, .80, .81), .22, .9)), rot=(90,
                         0, 0))]


@K.model
def small_key():
    """Small flat key, 34 long, 2 thick; hangs edge on. Origin in the middle of its hole, which looks along x."""
    m = K.material('copier_key', (.66, .65, .62), .3, .85)
    o = [(.0075*cos(t), .0075*sin(t)-.0020) for t in np.linspace(-pi/2+.45, 1.5*pi-.45, 22)]+[(-.0030, -.0110),
            (-.0030, -.0150), (-.0020, -.0165), (-.0030, -.0180), (-.0030, -.0225), (-.0018, -.0240), (-.0030, -.0255),
            (0, -.0290), (.0030, -.0265), (.0030, -.0110)]
    k = K.extrude('key', o, -.0010, .0010, m, 0, 1, 'yzx')
    return [K.cut(k, K.move(K.revolve('hole', [(0, -.01), (.0034, -.01), (.0034, .01), (0, .01)], m, 24), rot=(0, 90, 0)))]


@K.model
def green_tag():
    """Clear green acrylic house."""
    return _tag(.0052, K.material('copier_green', (.45, .74, .62), .15), 'green',
                [(-.0120, -.0420), (.0120, -.0420), (.0120, -.0100), (.0120, -.0060), (.0030, 0), (-.0030, 0), (-.0120, -.0060), (-.0120, -.0100)])


@K.model
def brown_tag():
    return _tag(.0052, K.material('copier_brown', (.52, .42, .18), .4), 'brown',
                [(.0090*sin(t)*(1-.25*cos(t)), -.0190+.0190*cos(t)) for t in np.linspace(2*pi, 0, 25)[:-1]])


@K.model
def key_room(high=.42):
    """White wall with the board on it, dark desk below. Origin on the desk's top at the wall."""
    from models.room import lamps
    wall, desk = K.material('copier_wallpaint', (.80, .80, .81), .9), K.material('copier_desk', (.10, .105, .115), .6)
    floor, leg = K.material('copier_carpet', (.30, .30, .31), .9), K.material('copier_leg', (.30, .30, .32), .5)
    f, h = -.74, 1.7
    parts = [K.box('wall_back', (-1.6, 0, f), (1.6, .1, h), wall), K.box('wall_left', (-1.7, -2.4, f), (-1.6, .1, h), wall),
             K.box('wall_right', (1.6, -2.4, f), (1.7, .1, h), wall),
             K.box('wall_near', (-1.7, -2.5, f), (1.7, -2.4, h), wall),
             K.box('floor', (-1.7, -2.5, f-.1), (1.7, .1, f), floor),
             K.box('ceiling', (-1.7, -2.5, h), (1.7, .1, h+.1), wall),
             K.box('desk', (-.70, -.75, -.028), (.80, -.002, 0), desk, .002, 2)]
    parts += [K.box(f'leg_{i}', (x-.025, y-.025, f), (x+.025, y+.025, -.0282),
                    leg) for i, (x, y) in enumerate(((-.64, -.69), (.74, -.69), (-.64, -.06), (.74, -.06)))]
    return parts+lamps([(-.8, -1.2), (.5, -1.2)], h)


# ---- FurnitureBench: the desk ----
THIN = .40, .70                                          # share of the triangles kept (of the whole part; only the threads give way)
# The makers' own meshes (github.com/clvrai/furniture-bench, furniture_bench/assets/furniture/mesh/desk/*.obj, MIT, text in models/furniture_bench/LICENSE), welded, the threads with fewer points: thread 9.375 mm a turn,
# beads of 12.16 mm radius on a core of 10 in a bore of 12.5 with beads down to 10.93: .34 mm of air at the bore, .93 at the core.
# Read as furniture_bench/<name>.npz with pos and tri (*.npz is not kept in git there; the finished model is).
def _thin(ob, inside, ratio):
    """The makers' threads have 27 x 12 points a turn, more than the contacts have room for when four legs stand in the top: the finest edges go, the shape stays within about .1 mm."""
    import bpy
    from mathutils.bvhtree import BVHTree
    before = [v.co.copy() for v in ob.data.vertices if inside(v.co)]
    g = ob.vertex_groups.new(name='thread')
    g.add([v.index for v in ob.data.vertices if inside(v.co)], 1., 'ADD')
    m = ob.modifiers.new('thin', 'DECIMATE')
    m.ratio, m.vertex_group, m.use_collapse_triangulate = ratio, 'thread', True
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    n = len(ob.data.vertices)
    bpy.ops.object.modifier_apply(modifier='thin')
    ob.vertex_groups.clear()
    tree = BVHTree.FromPolygons([v.co for v in ob.data.vertices], [p.vertices for p in ob.data.polygons])
    d = sorted(tree.find_nearest(p)[3] for p in before)
    print(f'{ob.name}: {n} -> {len(ob.data.vertices)} points; the thread is off by {1e3*d[len(d)//2]:.3f} mm in the middle, {1e3*d[-1]:.3f} at most')
    return ob


@K.model
def desk_top():
    """The desk's top upside down, a tray of 210 x 150 x 31.25 mm with a round threaded socket in each corner (at 80, 50 mm); origin in the middle of its foot."""
    from models import furniture_bench as fb
    tags = [(109, (0, 0, -.07375), 'back'), (110, (.10375, 0, 0), 'right'), (111, (0, 0, .07375), 'front'), (112, (-.10375, 0, 0), 'left')]
    ob = fb.part('top', 'desk_top', tags, np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]]), .015625, [])
    return [_thin(ob, lambda p: ((abs(p.x)-.08)**2+(abs(p.y)-.05)**2)**.5 < .0157 and .0055 < p.z < .0308, THIN[0])]


@K.model
def desk_leg(n=1):
    """A leg lying, its threaded end to +x: 30 x 30 x 100 mm and 25 mm of thread. Origin under the middle of the makers' part: foot at x = -49.4 mm, shoulder at 50.6, tip at 75.6."""
    from models import furniture_bench as fb
    k = 109+4*n
    tags = [(k, (0, 0, -.01375), 'back'), (k+1, (-.01375, 0, 0), 'left'), (k+2, (0, 0, .01375), 'front'), (k+3, (.01375, 0, 0), 'right')]
    ob = fb.part('leg', f'desk_leg{n}', tags, np.array([[0, -1., 0], [1, 0, 0], [0, 0, 1]]), .015, [(1, -.044, .044, .008)])
    return [_thin(ob, lambda p: p.x > .0510, THIN[1])]
