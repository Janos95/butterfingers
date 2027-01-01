"""Things of (DROID, evening of): the toaster oven whose two dials turn."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K


@K.model
def hood_oven(tilt=10., dials=(.111, .172), dy=-.150, wide=.0115, long=.036, out=.034):
    """The Black+Decker toaster oven of black_oven with its door shut, on its slotted crate; both dials turn (dial_low, dial_top: + to the left, counterclockwise as seen from in front; at 0 the bar stands upright).
    Origin on the table under the lower front edge, the front faces -x and leans back by `tilt`, y to the left when seen from the arm. dials: their heights on the front, dy: how far to the side, wide, long, out: their steel bars."""
    grey, dark = K.material('office_oven_oven_grey', (.47, .49, .51), .32, .55), K.material('office_oven_oven_dark', (.10, .105, .11), .45)
    steel, wood = K.material('office_oven_oven_steel', (.66, .68, .70), .25, .85), K.material('office_oven_crate', (.83, .67, .44), .5)
    slot = K.material('office_oven_slot', (.16, .11, .07), .8)
    glass, disc = K.material('office_oven_oven_glass', (.20, .215, .225), .10), K.material('hood_disc', (.17, .175, .185), .4)
    t = radians(tilt)
    x = lambda z: (z-.072)*np.tan(t)
    side = [(.012, .072), (.200, .072), (.222, .100), (.222, .238), (.212, .252), (x(.252)+.010, .252), (x(.242), .242), (x(.080), .080)]
    parts = [K.extrude('shell', side, -.181, .199, grey, .004, 2, axes='xzy'), K.box('crate', (.004, -.143, .0), (.205, .1565, .0695), wood, .002, 1)]
    parts += [K.box(f'slot_{i}', (.0030, -.100, z), (.0039, .120, z+.008), slot) for i, z in enumerate((.044, .020))]
    lay = lambda ob, z, y=0.: K.move(ob, (x(z), y, z), (0, tilt, 0))             # built upright before the front plane, -x outwards
    parts.append(lay(K.box('glass', (-.0045, -.105, .012), (-.0005, .1735, .150), glass, .0008, 1), .080))
    parts.append(lay(K.box('sill', (-.0060, -.105, .0), (-.0005, .1735, .0115), grey, .001, 1), .080))
    bar = K.box('bar', (-.0400, -.030, -.010), (-.0310, .112, .010), steel, .003, 2)
    for y in (-.022, .104):
        K.join(bar, K.box('arm', (-.0312, y-.006, -.006), (-.0046, y+.006, .006), steel, .001, 1))
    parts.append(lay(bar, .222))
    parts.append(lay(K.box('lamp', (-.0016, -.006, -.005), (-.0004, .006, .005), K.material('office_oven_red', (.25, .03, .04), .3)), .226, dy))
    for i in range(12):                                   # the marks round the upper dial
        a = 2*pi*i/12
        parts.append(lay(K.box(f'mark_{i}', (-.0012, .0245*sin(a)-.0018, .0245*cos(a)-.0006), (-.0004, .0245*sin(a)+.0018, .0245*cos(a)+.0006), disc),
                         dials[1], dy))
    joints = {}
    for name, z in zip(('dial_low', 'dial_top'), dials):
        d = K.revolve(name, [(0, .0006), (.0185, .0006), (.0185, .010), (.0170, .012), (0, .012)], disc, 40)
        K.join(d, K.dense(K.box('grip', (-long/2, -wide/2, .0115), (long/2, wide/2, out), steel, .0015, 2)))          # along x: upright once laid on the front
        K.join(d, K.box('line', (long/2-.012, -.0012, out-.0004), (long/2-.002, .0012, out+.0006), K.material('hood_red', (.55, .05, .04), .4)))
        K.move(d, rot=(0, -90, 0))
        K.move(d, rot=(0, tilt, 0))
        joints[name] = K.hinged(d, (x(z), dy, z), (radians(-150), radians(150)), 0., (-cos(t), 0., sin(t)))
        parts.append(d)
    return parts, joints


@K.model
def hood_kitchen(W=(.380, .385), low=.065, high=.745, bar=(.0414, .2474), beside=.045, out=.035):
    """The small beech kitchen of kitchen_drawers seen at its stove, with the pair of cupboards above the hood that open: door_left (hinges at its left edge) and door_right (hinges at its right edge), 0 shut, + open,
    115 degrees at most. Behind them one hollow cupboard with a salt box, a bottle, a bag and a jar. Origin at the lower edge of the gap between the two doors, on their front, x to the right, y to the wall, z up.
    low: how much further below them stove and counter lie than in kitchen_drawers."""
    import bpy
    from mathutils import Matrix
    from models.closet_and_drawers import _bar, _grain, kitchen_drawers
    lay = Matrix.Translation((.429, -.320, -.798-low)) @ Matrix.Rotation(pi/2, 4, 'Z')
    parts = []
    for ob in kitchen_drawers()[0]:
        if ob.name.startswith(('upper_', 'hood', 'stove_back', 'clock', 'mat')):
            bpy.data.objects.remove(ob, do_unlink=True)
            continue
        ob.data.transform(lay @ (Matrix.Translation((0, 0, .104)) if ob.name.startswith('knob_') else Matrix()) @ ob.matrix_basis)
        ob.matrix_basis = Matrix()
        parts.append(ob)
    beech = K.material('beech_front', rough=.42, image=_grain(K.TEX/'beech_front_flat.jpg', (222, 176, 120), (7, 8, 9)))
    white, inner = K.material('stove_white', (.86, .87, .84), .25), K.material('hood_board_white', (.80, .80, .77), .5)
    steel, black = K.material('bar_steel', (.62, .62, .60), .30, .85), K.material('rack_black', (.025, .025, .028), .30)
    glass, orange = K.material('oven_glass', (.13, .14, .13), .12), K.material('scissors_orange', (.90, .20, .04), .45)
    t, back, (a, b) = .018, .3345, W
    parts += [K.box('stove_back', (-.378, .245, -.7730), (.379, .331, -.478), white, .012, 3),
              K.box('clock', (-.075, .2435, -.590), (.075, .2447, -.548), glass)]

    def door(name, x0, x1, z0, side):
        """side: 1 with its bar near the right edge, -1 near the left"""
        d = K.slab(name, (x0+.0015, 0, z0), (x1-.0015, t, high), beech, .9, .001, 1)
        x, (u, v) = x1-beside if side > 0 else x0+beside, bar if z0 > -.1 else (-.162, .044)
        g = [K.sweep(name+'_bar', [(x, -out, z) for z in np.linspace(u, v, 42)], K.circle(.0060, 14), steel, (0, 1, 0))]
        g += [K.sweep(f'{name}_post{i}', [(x, -out+.0063, z), (x, -.0003, z)], K.circle(.0040, 10), steel, (0, 0, 1)) for i, z in enumerate((u+.034, v-.034))]
        return [K.dense(d, .03)]+g
    parts += door('tall_right', b+.002, b+.402, -.200, -1)+door('tall_left', -a-.402, -a-.002, -.200, 1)
    parts += [K.box('tall_box_r', (b+.0005, t+.0006, -.200), (b+1.0, back, high), beech),
              K.box('tall_box_l', (-a-.402, t+.0006, -.200), (-a-.0005, back, high), beech),
              K.slab('tall_right_2', (b+.405, 0, -.200), (b+1.0, t, high), beech, .9, .001, 1)]
    c = K.box('carcase', (-a, t+.0012, .0), (b, back, high), beech)
    K.cut(c, K.box('room', (-a+.017, -.1, .018), (b-.017, back-.010, high-.018), inner))
    parts += [c, K.box('mid_shelf', (-a+.0172, t+.020, .400), (b-.0172, back-.0102, .418), inner)]
    side = [(-.0005, -.0006), (back, -.0006), (back, -.1450), (-.140, -.1450), (-.140, -.112), (-.0005, -.060)]
    parts.append(K.extrude('hood', side, -a+.004, b-.004, white, .003, 2, axes='yzx'))
    parts += [K.box(f'vent_{i}_{k}', (-.150+.085*i, -.0013, -.022-.009*k), (-.150+.085*i+.075, -.0008, -.018-.009*k),
                    black) for i in range(3) for k in range(4)]
    parts.append(K.move(K.box('meter', (-.045, -.014, 0), (.045, .014, .016), orange, .005, 2), (-.217, -.082, -.0880), (-20.5, 0, 8)))
    z = .0183                                            # what stands in the cupboard
    parts += [K.box('salt', (.085, .055, z), (.150, .150, z+.200), white, .001, 1),
              K.box('salt_top', (.0845, .0545, z+.2003), (.1505, .1505, z+.212), orange),
              K.box('salt_low', (.0845, .0545, z+.0003), (.0849, .1505, z+.012), orange),
              K.move(K.revolve('bottle',
                               [(0, 0), (.036, 0), (.038, .004), (.038, .120), (.030, .140), (.031, .165), (0, .165)],
                               K.material('hood_navy', (.03, .05, .16), .3), 32), (.215, .115, z)),
              K.box('bag', (.255, .070, z), (.330, .130, z+.110), K.material('hood_lime_bag', (.66, .74, .05), .5), .012, 2),
              K.move(K.revolve('jar',
                               [(0, 0), (.040, 0), (.042, .004), (.042, .110), (.036, .118), (.037, .135), (0, .135)],
                               K.material('hood_violet', (.16, .10, .30), .3), 32), (.290, .200, z)),
              K.move(K.revolve('jar_2', [(0, 0), (.030, 0), (.030, .100), (0, .100)], black, 28), (.030, .180, z))]
    doors, joints = [], {}
    for name, x0, x1, side, h, s in (('door_left', -a, 0., 1, -a, -1.), ('door_right', 0., b, -1, b, 1.)):
        d = door(name, x0, x1, .0004, side)
        for o in d[1:]:
            K.join(d[0], o)
        doors.append(K.move(d[0], (-h, 0, 0)))
        joints[name] = K.hinged(d[0], (h, 0, 0), (0, radians(115)), 0., (0., 0., s))
    return K.cut_up(parts)+doors, joints


def _side_tap(chrome, turn=-13.4, axis=(-.52, .855, 0.), up=.0835, limit=36.):
    """Mixer tap: a foot, a lying cylinder along x, a cap at its right end with an upright blade that tips outwards, an arched spout with a pull-out head. Origin at the foot. Returns fixed parts, the cap and its joint."""
    from mathutils import Matrix, Vector
    spin = Matrix.Rotation(radians(turn), 4, 'Z')
    lay = spin @ Matrix.Translation((0, 0, .0765)) @ Matrix.Rotation(radians(-5.2), 4, 'Y')          # the cylinder rises by 5 degrees to the right
    along = lambda name, line: K.move(K.revolve(name, line, chrome, 40), rot=(0, 90, 0))              # a turned part that lies along +x
    foot = K.revolve('tap_foot', [(0, .0002), (.0250, .0002), (.0250, .004), (.0215, .008), (.0205, .066), (0, .066)], chrome, 40)
    dome = [(.0210*sin(a), -.036-.0190*cos(a)) for a in np.linspace(.02, pi/2, 9)]
    body = along('tap_body', [(0, dome[0][1])]+dome+[(.0210, .0510), (.0190, .0525), (0, .0525)])
    ring = along('tap_ring', [(0, .0526), (.0186, .0526), (.0186, .0550), (0, .0550)])
    for ob in (body, ring):
        ob.data.transform(lay)
    neck = K.sweep('tap_neck', K.smooth([(0, 0, .0960), (-.002, -.002, .150), (-.014, -.015, .205), (-.048, -.050, .243),
            (-.100, -.105, .2610), (-.146, -.153, .2600)], 6), K.circle(.0125, 20), chrome)
    head = K.revolve('tap_head', [(0, -.030), (.0225, -.030), (.0240, -.026), (.0240, .012), (.0200, .028), (.0120, .036), (0, .038)], chrome, 36)
    lip = K.revolve('tap_lip', [(0, -.0380), (.0215, -.0380), (.0232, -.0362), (.0232, -.0303), (0, -.0303)],
                    K.material('hood_lip', (.05, .05, .055), .4), 36)
    for ob in (head, lip):
        K.move(K.move(ob, rot=(14, -14, 0)), (-.158, -.166, .234))
    # the cap turns about a point inside it: a ball there, a short cylinder, the blade at its end
    ball = [(.0204*cos(a), .0204*sin(a)) for a in np.linspace(-1.05, 0, 7)]
    cap = along('lever', [(0, ball[0][1])]+ball+[(.0206, .0120), (.0190, .0145), (0, .0145)])
    side = [(.0090, -.0185), (.0155, -.0185), (.0210, -.0060), (.0245, .0150), (.0305, .0400), (.0380, .0600),
            (.0330, .0610), (.0255, .0410), (.0198, .0165), (.0165, .0010), (.0090, -.0100)]
    blade = K.dense(K.extrude('blade', side, -.0110, .0110, chrome, .0012, 2, axes='xzy'))
    cap = K.join(cap, blade)
    pivot = lay @ Vector((.0640, 0, up-.0765))
    cap.data.transform(spin)
    a = spin @ Vector(axis).normalized()
    return [foot, body, ring, neck, head, lip], cap, K.hinged(cap, tuple(pivot), (0, radians(limit)), 0., tuple(float(v) for v in a))


@K.model
def side_tap_sink(ground=-.846, high=.0115):
    """Corner of a white kitchen: a counter of white stone with a wide steel sink, a mixer tap on the sink's deck, a yellow wall. The tap's cap with its blade is the part 'lever': 0 shut, + tips outwards (to the right) and a
    little to the wall. Origin at the tap's foot on the deck, x to the right along the counter, y to the wall, z up; the counter's top is `high` above it."""
    stone, steel = K.material('hood_white_stone', (.80, .81, .83), .35), K.material('hood_sink', (.50, .48, .45), .33, .8)
    chrome = K.material('hood_chrome', (.74, .74, .75), .14, .95)
    yellow, grey = K.material('hood_yellow', (.76, .55, .20), .6), K.material('hood_rubber', (.45, .48, .50), .5)
    wood = K.material('hood_grey_wood', (.47, .45, .40), .6)
    black, clear = K.material('hood_black', (.05, .05, .055), .4), K.material('hood_clear', (.72, .76, .78), .25)
    white = K.material('hood_paper', (.86, .86, .85), .5)
    floor, light = K.material('hood_floor', (.36, .35, .34), .7), K.material('hood_room', (.70, .70, .68), .9)
    left, right, front, back = -.86, 1.25, -.452, .172
    top = K.box('counter', (left+.0005, front, high-.040), (right, back+.012, high), stone, .003, 2)
    hole = [(-.790, -.392), (.150, -.420), (.180, -.385), (.186, .020), (.160, .046), (-.760, .046), (-.790, .020)]
    K.cut(top, K.extrude('hole', hole, -.2, .1, stone))
    plate = K.extrude('deck', [(x*1.004+.0004, y+(.002 if y > 0 else -.002)) for x, y in hole], -.0030, 0., steel)
    rim = K.rounded_rect((-.735, -.372), (.128, -.058), .070, 5)
    out = K.rounded_rect((-.7375, -.3745), (.1305, -.0555), .0725, 5)
    tub = K.extrude('tub', out, -.2130, -.0006, steel)
    sink = K.join(plate, tub)
    K.cut(sink, K.extrude('tub_in', rim, -.2100, .05, steel))
    parts = [top, sink, K.move(K.revolve('drain',
            [(0, .0002), (.076, .0002), (.080, .004), (.070, .010), (.060, .005), (.038, .005), (.033, .013), (0, .013)],
            grey, 48), (-.223, -.217, -.2100))]
    parts += [K.box('upstand', (left+.0005, back, high+.0003), (right, back+.012, high+.062), stone, .003, 2),
              K.box('wall', (left-.6, back+.0125, ground), (right+.4, back+.09, 1.55), yellow),
              K.box('side_cupboard', (left-.05, front+.03, ground), (left, back+.012, 1.549), wood),
              K.box('under', (left+.001, front+.030, ground+.10), (right-.002, front+.048, high-.0405), wood),
              K.box('toe', (left+.001, front+.075, ground+.0005), (right-.002, front+.090, ground+.0995), black),
              K.box('end', (right-.020, front+.0485, ground+.0005), (right-.002, back, high-.0405), wood)]
    parts += [K.box(f'seam_{i}', (x, front+.0290, ground+.11), (x+.003, front+.0298, high-.05), black) for i, x in enumerate((-.35, .16, .67))]
    # what stands about
    parts += [K.box('soap', (-.520, -.008, .0003), (-.452, .036, .118), clear, .006, 2),
              K.box('soap_label', (-.512, -.0088, .020), (-.476, -.0082, .100), white),
              K.move(K.revolve('pump', [(0, .1183), (.016, .1183), (.016, .138), (.006, .140), (.006, .168), (0, .168)], white, 24), (-.486, .014, 0)),
              K.box('pump_head', (-.498, -.026, .1683), (-.474, .024, .180), white, .003, 2)]
    lid = K.move(K.revolve('lid', [(0, 0), (.056, 0), (.060, .004), (.060, .009), (0, .009)], black, 48), (-.212, -.070, -.012), (76, 0, 0))
    wires = [K.sweep(f'wire_{i}', [(-.300, -.0665, z), (-.300, -.115, z), (-.125, -.115, z), (-.125, -.0665, z)],
                     K.circle(.0016, 8), steel, (0, 0, 1)) for i, z in enumerate((-.080, -.045))]
    parts += [lid]+wires
    parts += [K.box('clear_tub', (-.600, -.330, -.2095), (-.440, -.120, -.120), clear, .012, 2),
              K.box('dish', (-.780, -.045, .0003), (-.600, .040, .045), clear, .012, 2),
              K.box('cloth', (-.840, -.430, high+.0003), (-.700, -.395, high+.030), K.material('hood_cloth', (.22, .22, .23), .95), .010, 2)]
    parts += [K.box('floor', (left-.6, -2.6, ground-.05), (right+.4, back+.09, ground-.0005), floor),
              K.box('ceiling', (left-.6, -2.6, 1.5505), (right+.4, back+.09, 1.60), light),
              K.box('wall_l', (left-.65, -2.6, ground), (left-.6005, back+.09, 1.55), light),
              K.box('wall_r', (right+.4005, -2.6, ground), (right+.45, back+.09, 1.55), light),
              K.box('wall_f', (left-.6, -2.65, ground), (right+.4, -2.6005, 1.55), light)]
    parts += [K.box(f'lamp_{i}', (x-.30, y-.15, 1.530), (x+.30, y+.15, 1.5495),
                    K.material('hood_lamp', (1., .98, .95), .5, emit=14.)) for i, (x, y) in enumerate(((-.1, -.6), (.9, -.6), (-.1, -1.7), (.9, -1.7)))]
    tap, cap, joint = _side_tap(chrome)
    return K.cut_up(parts)+tap+[cap], {'lever': joint}
