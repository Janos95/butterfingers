"""Electric toothbrush, its brush head and their travel case."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K
from models.kit import TEX, model
from models.coffee_station import _points

LONG, WIDE, RIM, WALL, SIDE = .215, .0602, .0235, .0012, .0006       # one half of the case: length, width, height of its rim, wall, distance from the crease
SLOT, DISC = .0445, .2010                                # the head's slot: its middle across and where the round of the brush lies
GROOVE = .0190                                           # the handle's place, across
AXIS = .0072                                             # the head's axis lies so high above the table


def _half(name, mat):
    """An open half shell: long walls upright, round where they meet the floor."""
    def outline(a, b, z, r, top):
        return [(a, top), *[(a+r-r*cos(radians(t)), z+r-r*sin(radians(t))) for t in range(0, 91, 15)], *[(b-r+r*sin(radians(t)), z+r-r*cos(radians(t))) for t in range(0, 91, 15)], (b, top)]
    ob = K.extrude(name, outline(SIDE, SIDE+WIDE, 0, .0105, RIM), 0, LONG, mat, axes='xzy')
    K.cut(ob, K.extrude('inside', outline(SIDE+WALL, SIDE+WIDE-WALL, WALL, .0093, RIM+.01), WALL, LONG-WALL, mat, axes='xzy'))
    return ob


def _arc(x, z, r, a, b, n=9):
    return [(x+r*cos(radians(t)), z+r*sin(radians(t))) for t in np.linspace(a, b, n)]


def _rib(name, y, r, mat):
    """A rib across the floor with a trough for the handle and a notch of radius r for the head, wider towards the top."""
    top, g = .0125, .0130
    m, q = .0006, .0099                                  # the rib's foot and ends lie in the middle of the shell's wall
    line = [*_arc(SIDE+m+q, m+q, q, 180, 270, 7), *_arc(SIDE+WIDE-m-q, m+q, q, 270, 360, 7), (SIDE+WIDE-m, top), (SLOT+r+.0022, top), *_arc(SLOT, AXIS, r, 0, -180), (SLOT-r-.0022, top)]
    e = np.degrees(np.arcsin((.0152-top)/g))
    line += [*_arc(GROOVE, .0152, g, -e, -180+e, 11), (SIDE+m, top)]
    return K.extrude(name, line, y, y+.0014, mat, axes='xzy')


@model
def toothbrush_case(q0=180.):
    """Travel case of cloudy plastic, two half shells on a soft crease. The crease is the y axis at the height of the rim, z = 0 the table; the half with the ribs lies on +x, the other half is 'lid': shut at 0 degrees,
    at 180 it lies open on -x. The slots for two brush heads are at the far end (+y)."""
    cloudy, dark = K.material('plotter_cloudy', (.90, .90, .93), .28, clear=.80), K.material('plotter_sign', (.10, .10, .12), .5)
    case = _half('case', cloudy)
    _points(case, x=(.0123, .0203, .0303, .0403, .0487), y=np.arange(.0117, .21, .0121), z=(.0131, .0183))
    for y, r in ((.1411, .0066), (.1680, .0052)):
        K.join(case, _rib('rib', y, r, cloudy))
    for x in (SLOT, .0165):                              # a low wall round each slot, open towards the rib
        a, b = .0078, .0092
        ring = [(x+a, .1690), (x+b, .1690), *[(x+b*cos(radians(t)), DISC+b*sin(radians(t))) for t in range(0, 181, 15)], (x-b, .1690), (x-a, .1690), *[(x+a*cos(radians(t)), DISC+a*sin(radians(t))) for t in range(180, -1, -15)]]
        K.join(case, K.extrude('slot', ring, .00105, .0070, cloudy))
    lid = _half('lid', cloudy)
    K.move(lid, rot=(0, 180, 0))                         # over the case, its rim down
    K.move(lid, (2*SIDE+WIDE, 0, 2*RIM+.0004))
    for y in (.055, .150):                               # the two tabs that catch over the rim
        tab = K.box('tab', (SIDE+WIDE-.0004, y, RIM+.0008), (SIDE+WIDE+.0018, y+.010, RIM+.0060), cloudy)
        K.join(lid, K.join(tab, K.box('hook', (SIDE+WIDE+.0004, y+.0004, RIM-.0030), (SIDE+WIDE+.0016, y+.0096, RIM+.0020), cloudy)))
    _points(lid, x=(.0123, .0203, .0303, .0403, .0487), y=np.arange(.0117, .21, .0121), z=(.029, .034))
    sign = K.revolve('sign', [(.0062, 2*RIM), (.0078, 2*RIM), (.0078, 2*RIM+.0007), (.0062, 2*RIM+.0007)], dark, 32)
    K.move(sign, (.0307, .120, 0))
    lid = K.move(K.join(lid, sign), (0, 0, -RIM-.0004))   # drawn round its hinge
    lid.name = 'lid'
    lid.location = (0, 0, RIM+.0004)
    return [case, lid], {'lid': dict(joint='hinge', axis=[0., -1., 0.], limits=[0., pi], q0=radians(q0))}


def _along(ob):
    return K.move(ob, rot=(-90, 0, 0))                   # what was spun round z lies along +y


@model
def brush_head():
    """Round brush head for an electric toothbrush, 71 mm. Its axis is the y axis, y = 0 its open end with the blue ring, the bristles point to +z."""
    white, blue, green, light = K.material('plotter_head', (.93, .93, .92), .3), K.material('plotter_ring', (.10, .30, .70), .35), K.material('plotter_green', (.45, .75, .10), .7), K.material('plotter_bristle', (.72, .88, .92), .7)
    rod = _along(K.revolve('rod', [(0, .010), (.0030, .010), (.0032, 0), (.0062, 0), (.0066, .0005), (.0066, .0028), (.0060, .0032), (.0060, .0080), (.0060, .0140), (.0053, .020), (.0047, .026), (.0045, .032), (.0044, .038), (.0044, .044), (.0043, .050), (.0043, .058), (0, .060)], white, 28))
    disc = K.revolve('disc', [(0, -.0057), (.0055, -.0057), (.0066, -.0046), (.0068, -.002), (.0068, .0024), (.0064, .0032), (0, .0032)], white, 28)
    K.move(disc, (0, .0640, 0))
    K.join(rod, disc)
    hair = K.revolve('hair', [(0, .0028), (.0061, .0028), (.0063, .0105), (.0055, .0112), (0, .0104)], light, 24)
    K.paint(hair, green, lambda c, n: abs(c[1]) > .0034)
    K.move(hair, (0, .0640, 0))
    K.join(rod, hair)
    K.paint(rod, blue, lambda c, n: c[1] < .0031 and c[0]**2+c[2]**2 > .0055**2)
    return [rod]


@model
def travel_toothbrush():
    """Handle of an electric toothbrush without its head, 188 mm. Its axis is the y axis, y = 0 its foot, the steel shaft at +y, the button towards +z."""
    white, teal, steel, grey = K.material('plotter_handle', (.93, .94, .94), .32), K.material('plotter_teal', (.42, .74, .80), .4), K.material('plotter_shaft', (.72, .73, .74), .25, .85), K.material('plotter_button', (.80, .82, .84), .3)
    body = [(0, 0), (.0125, 0), (.0140, .0015)]+[(.0140, y) for y in np.arange(.010, .111, .010)]+[(.0137, .120), (.0127, .130), (.0114, .140), (.0104, .150), (.0095, .160), (.0085, .1640), (.0050, .1660), (.0046, .1730), (0, .1735)]
    ob = _along(K.revolve('handle', body, white, 40))
    K.paint(ob, teal, lambda c, n: c[1] > .155 or (n[2] > .55 and c[1] > .012))
    button = K.revolve('button', [(0, .010), (.0055, .010), (.0055, .0141), (.0048, .0145), (0, .0145)], grey, 24)
    K.join(ob, K.move(button, (0, .105, 0)))
    K.join(ob, _along(K.revolve('shaft', [(0, .170), (.0019, .170), (.0019, .187), (.0014, .188), (0, .188)], steel, 14)))
    return [ob]


@model
def pine_table(size=(1.5, .86), top=.032, height=.74):
    """Table of reddish pine boards. z = 0 is its top, the origin the middle of its near edge."""
    from models.kitchen_robot_stand import _strips, slab
    wood = K.material('plotter_pine', rough=.42, image=_strips(TEX/'plotter_pine.jpg', [.80, .50, .34], [.71, .41, .26], 5, 1, 9, .9))
    x, y = size[0]/2, size[1]
    parts = [slab('top', (-x, 0, -top), (x, y, 0), wood, .60)]
    for i, (a, b) in enumerate(((-x+.05, .05), (x-.12, .05), (-x+.05, y-.12), (x-.12, y-.12))):
        parts.append(slab(f'leg_{i}', (a, b, -height), (a+.07, b+.07, -top-.0002), wood, .60))
    return parts


@model
def canister():
    """Box for coffee beans with a white lid."""
    beans, white = K.material('plotter_beans', (.10, .055, .035), .5), K.material('plotter_canister_lid', (.90, .90, .90), .4)
    return [K.box('beans', (-.055, -.055, .0002), (.055, .055, .170), beans, .008, 2), K.box('lid', (-.058, -.058, .1702), (.058, .058, .195), white, .006, 2)]


@model
def toothbrush_white_room(x0=-1.9, x1=2.0, y0=-2.2, y1=.62, floor=-.74, h=1.75):
    """A plain white room with lamps and a pale floor."""
    from models.room import lamps
    wall, ground = K.material('plotter_wall', (.80, .80, .79), .8), K.material('plotter_ground_2', (.52, .47, .42), .6)
    parts = [K.box('floor', (x0-.2, y0-.2, floor-.1), (x1+.2, y1+.2, floor), ground), K.box('back', (x0, y1, floor), (x1, y1+.2, h), wall), K.box('near', (x0, y0-.2, floor), (x1, y0, h), wall),
             K.box('left', (x0-.2, y0-.2, floor), (x0, y1+.2, h), wall), K.box('right', (x1, y0-.2, floor), (x1+.2, y1+.2, h), wall), K.box('ceiling', (x0-.2, y0-.2, h), (x1+.2, y1+.2, h+.1), wall)]
    return parts+lamps([(-.7, -.7), (.8, -.7)], h)
