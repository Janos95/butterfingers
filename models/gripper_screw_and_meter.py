"""Gripper screw and meter.
hand_*: M5 screw, its green holder and the robot hand whose finger it fastens, from Flex-pi self_repair_gripper_bc, episode 3 (CC BY 4.0). Sizes from the wrist cameras' own depth pictures and intrinsics (+-1 mm)."""
from math import cos, pi, sin, radians

import numpy as np

from models import kit as K, textures as T



def disc(r, n=40, at=(0, 0)):
    return [(at[0]+r*cos(2*pi*i/n), at[1]+r*sin(2*pi*i/n)) for i in range(n)]


@K.model
def finger_screw(long=.020, r=.00245, head=.00425, high=.005):
    """M5 x 20 socket head cap screw, black. z = 0 is the underside of its head, the shaft goes down to -20 mm. Its thread is drawn as a smooth cylinder of nearly the outer diameter."""
    black = K.material('hand_black_steel', (.045, .045, .05), .32, .6)
    s = K.revolve('screw', [(0, -long), (r-.0006, -long), (r, -long+.0006), (r, 0), (head, 0), (head, .0025),
                            (head, high-.0005), (head-.0005, high), (.0023, high), (.0023, high-.0028),
                            (0, high-.0028)], black, 48)
    return [s]


BIG, SMALL, HIGH, FLOOR = .00465, .0028, .0183, .0025
PLACES = [(68, .0334, BIG), (57, .0264, SMALL), (102, .0286, BIG), (134, .0353, BIG), (146, .0291, SMALL),
          (-40, .0265, SMALL), (-51, .0328, BIG), (-85, .0280, BIG), (-119, .0330, BIG), (-130, .0265, SMALL)]


@K.model
def green_ring():
    """Green printed screw holder: 86 mm across, 18.3 high, a 37 mm hole in the middle, ten blind holes. The one at -85 degrees held the screw."""
    green = K.material('hand_green', (.52, .80, .18), .45)
    ring = K.revolve('ring', [(.0186, 0), (.0422, 0), (.0430, .0008), (.0430, HIGH-.0008), (.0422, HIGH), (.0192, HIGH), (.0186, HIGH-.0006)], green, 96)
    for i, (a, d, r) in enumerate(PLACES):
        K.cut(ring, K.extrude(f'hole_{i}', disc(r, 24, (d*cos(radians(a)), d*sin(radians(a)))), FLOOR, HIGH+.01, green))
    return [ring]


DEEP, BORE, TALL, GAP = .005, .00275, .042, .095         # counterbore, bore below it, height of the bracket; between the pads
OUT, IN, PAD = .0215, -.0168, -.0173                     # the bracket's outer side, its side towards the other jaw, the pad's face


def _finger(s, name, white, orange, black, open_hole):
    """One finger; the hole's middle is the origin, z = 0 the white top. s = -1: the mirrored one."""
    m = lambda p: [(u, v) for u, v in p] if s > 0 else [(u, 2*(PAD-GAP/2)-v) for u, v in p][::-1]
    c = (0., 0.) if s > 0 else (0., 2*(PAD-GAP/2))
    b = K.extrude(f'bracket_{name}', m([(-.034, IN), (-.0066, IN), (.0215, .0107), (.0215, .0185), (.0195, OUT), (-.034, OUT)]), -TALL, 0, white, .0006, 2)
    K.cut(b, K.extrude('bore', disc(.00455, 40, c), -.020, .01, white))
    parts = [b]
    sleeve = K.move(K.tube(f'sleeve_{name}', BORE, .00452, -.0199, -DEEP, orange, 48), (*c, 0))
    parts.append(sleeve)
    if not open_hole:                                    # the other finger's screw is driven home
        parts.append(K.move(K.revolve(f'fixed_screw_{name}', [(0, -DEEP+.0002), (.00425, -DEEP+.0002), (.00425, -.0007),
                (.0040, -.0003), (.0023, -.0003), (.0023, -.003), (0, -.003)], K.material('hand_black_steel',
                (.045, .045, .05), .32, .6), 40), (*c, 0)))
    fin = K.extrude(f'fin_{name}',
                    m([(-.0060, IN-.0002), (.0478, IN-.0002), (.0440, -.0060), (.0375, .0030), (.0300, .0085), (.0219, .0112), (.0219, .0104)]),
                    -.032, -.010, orange)
    for k in range(7):                                   # slots between the ribs
        u = .0035+k*.0056
        top = min(.0112+(.0219-u)*-.0-.0 if u > .022 else (u+.0066)*.985+IN, .0085-(max(u-.024, 0)*.75))-.0032
        if top > IN+.004:
            K.cut(fin, K.extrude('slot', m([(u, IN+.0020), (u+.0036, IN+.0020), (u+.0036-.004, top), (u-.004, top)]), -.05, .01, orange))
    parts += [fin, K.extrude(f'pad_{name}', m([(-.012, PAD), (.0475, PAD), (.0478, IN-.0003), (-.012, IN-.0003)]), -.032, -.010, black)]
    return parts


@K.model
def robot_hand(ground=-.171):
    """The left robot hand, which stands still in the film: origin in the mouth of the empty screw hole in its left finger, x along the fingers, z up. Behind it only the outline of the robot, on a post of our own."""
    white, orange = K.material('hand_white', (.90, .91, .90), .4), K.material('hand_orange', (.93, .36, .04), .5)
    black, grey = K.material('hand_dark', (.05, .05, .055), .5), K.material('hand_grey', (.52, .55, .54), .4)
    mid = PAD-GAP/2
    parts = _finger(1, 'left', white, orange, black, True)+_finger(-1, 'right', white, orange, black, False)
    parts += [K.box('bar_left', (-.0400, mid+.004, -.030), (-.0345, .020, .013), white, .001, 2),
              K.box('bar_right', (-.0400, 2*mid-.020, -.030), (-.0345, mid-.004, .013), white, .001, 2),
              K.box('rail', (-.066, mid-.105, -.034), (-.0405, mid+.105, .015), black, .002, 2),
              K.box('body', (-.175, mid-.043, -.050), (-.0665, mid+.043, .056), grey, .006, 3),
              K.box('camera', (-.110, mid-.050, .0565), (-.080, mid+.050, .118), black, .005, 3),
              K.box('post', (-.260, mid-.035, ground), (-.1755, mid+.035, .030), black, .006, 3)]
    return parts


@K.model
def gripper_table(size=(1.5, 1.1), ground=-.75):
    """Table of pale glued wood, plain. Top at z = 0."""
    wood = K.material('hand_wood', rough=.45, image=T.wood(K.TEX/'hand_wood.jpg')) if True else None
    top = K.box('top', (-size[0]/2, -size[1]/2, -.03), (size[0]/2, size[1]/2, 0), wood, .002, 2)
    K.box_uv(top, 1.2)
    leg = K.material('hand_leg', (.25, .25, .27), .5)
    return [top]+[K.box(f'leg_{i}', (x-.03, y-.03, ground), (x+.03, y+.03, -.0302),
                        leg) for i, (x, y) in enumerate(((-.7, -.5), (.7, -.5), (-.7, .5), (.7, .5)))]


# meter_*: melting point heater (Mel-Temp II) and what stands around it, from MIT's Digital Laboratory Techniques Manual (MITRES.5.0001, CC BY-NC-SA 3.0 US), 318 to 334 s. Scale: the Fluke 51 beside it, 76 mm wide.
ML_BOX, ML_POST, ML_RIM, ML_BLOCK, ML_FOOT = .050, .142, .189, .177, .154      # heights over the table: top of the box, of the grey tube, of the chimney; of the heating block in it; bottom of its slots
ML_SLOTS, ML_WIDE = (-.0043, 0., .0043), .0022


@K.model
def melting_tube(long=.090, r=.0008):
    """Melting point tube of glass, 90 x 1.6 mm, closed below, with 4 mm of white powder in its end. z = 0 is its lower end. One solid; its bore (1.2) is not modelled."""
    glass, white = K.material('meter_glass', (.93, .95, .95), .08, clear=.55), K.material('meter_powder', (.95, .95, .93), .7)
    top = [(r, long-.020+k*.005) for k in range(4)]
    a = K.revolve('tube', [(0, .0040), (r, .0040), (r, .035), *top, (r, long-.0002), (r-.0002, long), (0, long)], glass, 14)
    return [a, K.revolve('powder', [(0, 0), (r-.0004, 0), (r, .0004), (r, .00399), (0, .00399)], white, 14)]


@K.model
def melting_point_heater():
    """The heater: black box with knob and switch, grey tube, on it a short metal chimney with a lens in front; 12 mm under the chimney's rim the heating block with three slots of 2.2 x 2.2 mm. Behind it to the left the thermometer.
    Origin on the table below the chimney's axis; +y is away from the lens."""
    black, grey = K.material('meter_black', (.055, .055, .06), .45), K.material('meter_grey', (.55, .57, .58), .5)
    yellow, metal = K.material('meter_yellow', (.88, .80, .10), .5), K.material('meter_metal', (.50, .45, .40), .35, .7)
    alu, cream = K.material('meter_alu', (.80, .80, .78), .4, .5), K.material('meter_cream', (.80, .80, .72), .4)
    dark, red = K.material('meter_dark', (.12, .10, .09), .4), K.material('meter_red', (.85, .10, .06), .3, emit=.4)
    P = [K.box('box', (-.030, -.075, 0), (.130, .085, ML_BOX), black, .004, 3), K.revolve('post',
               [(0, ML_BOX+.0001), (.0150, ML_BOX+.0001), (.0153, ML_BOX+.0010), (.0153, ML_POST-.0010), (.0145, ML_POST), (0, ML_POST)],
               grey, 48),
         K.tube('label', .0106, .0144, ML_POST+.0001, ML_POST+.0009, yellow, 48), K.tube('chimney', .0090, .0100, ML_POST+.0002, ML_RIM, metal, 48)]
    block = K.revolve('block', [(0, ML_POST+.0002), (.0089, ML_POST+.0002), (.0089, ML_BLOCK-.0003), (.0086, ML_BLOCK), (0, ML_BLOCK)], alu, 48)
    for x in ML_SLOTS:
        K.cut(block, K.box('slot', (x-ML_WIDE/2, -ML_WIDE/2, ML_FOOT), (x+ML_WIDE/2, ML_WIDE/2, ML_BLOCK+.01), alu))
    lens = K.move(K.revolve('lens',
                            [(0, 0), (.0062, 0), (.0062, .0010), (.0085, .0012), (.0085, .0050), (.0068, .0062), (.0058, .0052), (0, .0046)],
                            cream, 40), (0, -.0097, .167), (90, 0, 0))
    glass = K.move(K.revolve('lens_glass', [(0, 0), (.0056, 0), (.0040, .0013), (0, .0019)], dark, 32), (0, -.0145, .167), (90, 0, 0))
    thermo = [K.tube('sheath', .0035, .0055, ML_BOX+.0001, .227, metal, 32),
              K.revolve('probe', [(0, ML_BOX+.0002), (.0034, ML_BOX+.0002), (.0034, .222), (0, .222)], dark, 24)]
    for t in thermo:
        K.move(t, (-.0160, .0145, 0))
    knob = K.move(K.join(K.revolve('knob', [(0, 0), (.0150, 0), (.0150, .004), (.0120, .0055), (0, .0055)], black, 40),
                         K.box('grip', (-.0035, -.013, .004), (.0035, .013, .020), black, .0015, 2)), (.065, -.020,
                         ML_BOX+.0001), (0, 0, 20))
    white = K.material('meter_white', (.85, .85, .85), .6)
    ticks = [K.move(K.box(f'tick_{k}', (-.0005, .018, 0), (.0005, .026, .0003), white), (.065, -.020, ML_BOX+.0001), (0, 0, -140+28*k)) for k in range(11)]
    return P+[block, lens, glass, *thermo, knob, *ticks, K.box('switch', (.100, -.055, ML_BOX+.0001), (.113, -.047, ML_BOX+.004), red, .001, 2),
              K.box('sticker', (.020, -.0757, .015), (.060, -.0751, .034), white)]


@K.model
def temperature_meter(size=(.076, .032, .169)):
    """Thermometer with a grey display in a dark rubber frame, standing upright. Origin in the middle of its foot, the display towards -y."""
    w, d, h = size
    case, lcd = K.material('meter_case', (.20, .21, .19), .55), K.material('meter_lcd', (.55, .60, .50), .25)
    keys = K.material('meter_keys', (.55, .60, .57), .5)
    return [K.box('case', (-w/2, -d/2, 0), (w/2, d/2, h), case, .006, 3), K.box('lcd', (-.027, -d/2-.0008, h-.045), (.027, -d/2-.0001, h-.020), lcd)]+[
        K.box(f'key_{k}', (-.026, -d/2-.0015, h-.066-.011*k), (-.014, -d/2-.0001, h-.061-.011*k), keys, .0004, 1) for k in range(3)]


@K.model
def black_room(ground=-.75):
    """A black bench in a dark room."""
    from models.room import lamps
    black, wall = K.material('meter_bench', (.045, .045, .05), .5), K.material('meter_wall', (.10, .10, .105), .85)
    floor = K.material('meter_floor', (.16, .16, .17), .7)
    x0, x1, y0, y1, h = -2.2, 2.2, -2.2, 2.2, 2.2
    parts = [K.box('floor', (x0-.2, y0-.2, ground-.1), (x1+.2, y1+.2, ground), floor),
             K.box('wall_0', (x0-.2, y0, ground), (x0, y1, h), wall),
             K.box('wall_1', (x1, y0, ground), (x1+.2, y1, h), wall),
             K.box('wall_2', (x0-.2, y0-.2, ground), (x1+.2, y0, h), wall),
             K.box('wall_3', (x0-.2, y1, ground), (x1+.2, y1+.2, h), wall),
             K.box('ceiling', (x0-.2, y0-.2, h), (x1+.2, y1+.2, h+.1), wall)]
    top = [K.box('bench', (-.70, -.50, -.03), (.75, .50, 0), black, .002, 2)]+[K.box(f'leg_{i}', (x-.03, y-.03, ground),
                 (x+.03, y+.03, -.0302),
                 black) for i, (x, y) in enumerate(((-.65, -.45), (.70, -.45), (-.65, .45), (.70, .45)))]
    return K.cut_up(parts)+top+lamps([(.4, -1.1), (.4, 1.1), (1.6, 0.), (-1.2, 0.)], h)


# bulb_*: long lamp with a 2G11 base in an open lamp housing. x along the lamp, x = 0 the socket's face, the lamp lies on the side of -x; z = 0 the table.
LM_PLATE, LM_AXIS, LM_CLIP = .012, .0345, -.392            # the reflector's surface, the lamp's axis in the socket, the clip's place
LM_PINS, LM_PIN, LM_PLAY = (-.0165, -.0055, .0055, .0165), .00118, .0006


@K.model
def tube_lamp(long=.535, r=.00875, apart=.0102):
    """PL-L 55 W: 535 mm without its pins, two tubes of 17.5 mm, base 26 x 43.8 x 23.6, four pins of 2.36 x 6.6 in a row, 11 mm apart. Origin: middle of the base's face, pins towards +x."""
    glass, white = K.material('bulb_glass', (.93, .94, .92), .18), K.material('bulb_white', (.88, .88, .85), .4)
    brass, ink = K.material('bulb_brass', (.72, .62, .38), .3, .9), K.material('bulb_ink', (.10, .10, .12), .6)
    n = 28
    base = K.box('base', (-.026, -.0219, -.0118), (0, .0219, .0118), white, .0025, 3)
    parts = [base]
    end = [(-(long-.0262-r)-r*sin(a), r*cos(a)) for a in np.linspace(0, pi/2, 7)]
    for i, s in enumerate((-1, 1)):                      # each tube with a round end
        t = K.revolve(f'tube_{i}',
                      [(0, -(long-.0262))]+[(q, z) for z, q in end[-2::-1]]+[(r, -.0004*k*k-.05*k) for k in range(9, 0, -1)]+[(r, 0), (0, 0)],
                      glass, n)
        parts.append(K.move(t, (-.0262, s*apart, 0), (0, 90, 0)))
    bridge = K.move(K.revolve('bridge', [(0, -.0014), (.0060, -.0014), (.0060, .0014), (0, .0014)], glass, 24), (-(long-.012), 0, 0), (90, 0, 0))
    parts.append(bridge)
    for i, y in enumerate(LM_PINS):
        parts.append(K.move(K.revolve(f'pin_{i}',
                                      [(0, .0001), (LM_PIN, .0001), (LM_PIN, .0033), (LM_PIN, .0062), (LM_PIN-.0004, .0066), (0, .0066)],
                                      brass, 16), (0, y, 0), (0, 90, 0)))
    for i, (x, w) in enumerate(((-.0205, .012), (-.0185, .010), (-.0165, .008), (-.0125, .006))):
        parts.append(K.box(f'print_{i}', (x-.0004, -w/2, .0118), (x+.0004, w/2, .01187), ink))
    return parts


@K.model
def lamp_housing():
    """The housing on its back: black tray with a bright reflector, socket at one end, two sprung arms that clasp the tubes 392 mm from it, the lid folded open behind it."""
    black, bright = K.material('bulb_black', (.04, .04, .045), .5), K.material('bulb_reflector', (.72, .73, .74), .30, .6)
    white, dark = K.material('bulb_socket', (.86, .86, .82), .45), K.material('bulb_dark', (.05, .05, .05), .6)
    red = K.material('bulb_red', (.80, .05, .05), .35)
    gold, steel = K.material('bulb_lid', (.62, .58, .42), .45, .5), K.material('bulb_steel', (.60, .60, .60), .3, .9)
    p, a, end = LM_PLATE, LM_AXIS, -.575
    parts = [K.box('tray', (end, -.050, 0), (.030, .042, p-.0010), black, .001, 1),
             K.box('reflector', (end+.004, -.0465, p-.0009), (-.020, .0385, p), bright),
             K.box('bracket', (-.0195, -.0465, p-.0009), (.0265, .0385, p), black)]
    for n, lo, hi in (('rim_a', (end, -.050, p-.0009), (.030, -.0475, p+.010)),
                      ('rim_b', (end, .0395, p-.0009), (.030, .042, p+.010)),
                      ('rim_c', (end, -.0474, p-.0009), (end+.0025, .0394, p+.010)),
                      ('rim_d', (.0275, -.0474, p-.0009), (.030, .0394, p+.010))):
        parts.append(K.box(n, lo, hi, black))
    s = K.box('socket', (0, -.0245, p+.0001), (.017, .0245, a+.0125), white, .0008, 2)
    for i, y in enumerate(LM_PINS):
        h = LM_PIN+LM_PLAY
        K.cut(s, K.box('hole', (-.001, y-h, a-h), (.0085, y+h, a+h), dark))
    parts += [s, K.box('ledge', (-.013, -.0245, p+.0001), (-.0001, .0245, a-.0118-.0005), white, .0006, 1)]
    for i, y in enumerate(LM_PINS):
        parts.append(K.box(f'slit_{i}', (.0010, y-.0008, a+.0125), (.0105, y+.0008, a+.01258), dark))
    parts.append(K.move(K.revolve('button', [(0, 0), (.0048, 0), (.0048, .0018), (.0040, .0026), (0, .0028)], red, 32), (.0120, 0, a+.0126)))
    parts.append(K.box('saddle', (LM_CLIP-.004, -.0150, p+.0001), (LM_CLIP+.004, .0150, a-.00875-.0002), steel, .0004, 1))
    parts += [K.box('lid', (end, .046, .006), (.026, .190, .009), gold, .0008, 1), K.box('lid_rim', (end, .1905, .002), (.026, .193, .020), black)]
    for i, x in enumerate((-.54, -.004)):
        parts.append(K.box(f'hinge_{i}', (x-.010, .0422, .002), (x+.010, .0459, .018), black, .0006, 1))
    joints, up = {}, a-p-.0015
    for n, s in (('arm_a', -1), ('arm_b', 1)):           # springs of 1.3 mm steel strip, 4 wide; each turns about its foot
        inner = [(.0205, 0), (.0205, up-.002), (.0157, up+.0062), (.0225, up+.0120)]
        outer = [(.0238, up+.0113), (.0175, up+.0060), (.0218, up-.0015), (.0218, 0)]
        q = [(y-.0212, z) for y, z in inner+outer]
        q = q[::-1] if s < 0 else q
        arm = K.extrude(n, [(s*y, z) for y, z in q], -.002, .002, steel, axes='yzx')
        arm.location = (LM_CLIP, s*.0212, p+.0015)
        parts.append(arm)
        joints[n] = dict(joint='hinge', axis=[-float(s), 0., 0.], limits=[-.06, .5], q0=0.,
                stiffness=1.35, rest=0., damping=.004, friction=0., mu=.3, mass=.008)
    return parts, joints


# motor_*: drive end of a motorcycle, HomER v2 744 (CC BY 4.0). Scale from its 428 chain (12.7 mm a link, 14 links round the wheel). Drawn with the shaft along +z, z = 0 the wheel's face.
MC_RING, MC_GROOVE, MC_LAND, MC_HOLE = .0020, .0042, .0064, .015


def _lobes(root, tip, w, turn=0.):
    """Outline with six splines: root radius, tip radius, half width of a spline (m)."""
    a, b = np.arcsin(w/root), np.arcsin(w/tip)
    return [(rho*cos(t+u+turn), rho*sin(t+u+turn)) for t in np.arange(6)*pi/3 for rho, u in [(tip, -b), (tip, 0), (tip, b),
             *((root, q) for q in np.linspace(a, pi/3-a, 6))]]


@K.model
def sprocket_ring(body=.0128, ear=.0055):
    """Lock ring: flat, 2 thick, six-lobed opening, an ear with a 6.6 hole at each end, 30 between them. Origin in its middle, ears along x, a lobe towards each ear."""
    zinc = K.material('motor_zinc', (.80, .74, .54), .35, .35)
    a = np.arccos((body-ear)/MC_HOLE)                    # where the straight sides touch
    right = [(MC_HOLE+ear*cos(t), ear*sin(t)) for t in np.linspace(-a, a, 9)]
    top = [(body*cos(t), body*sin(t)) for t in np.linspace(a, pi-a, 7)]
    half = right+top
    p = K.extrude('ring', half+[(-x, -y) for x, y in half], -MC_RING/2, MC_RING/2, zinc)
    K.cut(p, K.extrude('opening', _lobes(.00705, .00888, .00205), -.01, .01, zinc))
    for s in (-1, 1):
        K.cut(p, K.extrude('hole', disc(.0033, 12, (s*MC_HOLE, 0)), -.01, .01, zinc))
    return [p]


@K.model
def sprocket_bolt():
    """M6 x 14, hexagon head 10 across flats and 4.5 high. z = 0 under the head, tip at +14."""
    from models.metric_thread import metric_stud
    dark = K.material('sprocket_bolt', (.44, .43, .42), .36, .35)
    shaft = metric_stud(length=.014)
    for o in shaft:
        o.data.materials.clear()
        o.data.materials.append(dark)
    r = .010/3**.5
    return [*shaft, K.extrude('head', K.circle(r, 6), -.0045, .00001, dark)]


MC_TURN = 75.                                            # how the line of the wheel's holes stands


@K.model
def motorcycle_drive():
    """Wheel on its shaft with the chain round it, clutch cover to the left, black panel above; stands on the floor .331 below. Origin on the shaft at the wheel's face, the shaft points to -y."""
    iron, grey = K.material('motor_iron', (.34, .30, .27), .5, .2), K.material('motor_cast', (.62, .64, .67), .42, .2)
    black = K.material('motor_black', (.09, .09, .10), .5)
    link, pin = K.material('motor_link', (.50, .48, .46), .42, .25), K.material('motor_pin', (.72, .71, .69), .3, .4)
    steel = K.material('motor_shaft', (.72, .72, .70), .3, .35)
    t = radians(MC_TURN)
    wheel = K.extrude('wheel', disc(.0245, 72), -.0070, 0, iron)
    for s in (-1, 1):
        K.cut(wheel, K.move(K.extrude('seat', K.circle(.0099/3**.5, 6), -.01, .01, iron), (s*MC_HOLE*cos(t), s*MC_HOLE*sin(t), 0)))
    lands = lambda n, k, z0, z1: K.extrude(n, _lobes(.0066, k, .0017, t+pi/6), z0, z1, steel)
    parts = [wheel, K.revolve('neck', [(0, .0001), (.0066, .0001), (.0066, MC_GROOVE), (0, MC_GROOVE)], steel, 48),
             lands('lands', .0085, MC_GROOVE+.0001, MC_LAND-.0004), lands('lands_tip', .0081, MC_LAND-.00039, MC_LAND),
             K.revolve('boss', [(0, -.030), (.0085, -.030), (.0085, -.0071), (0, -.0071)], black, 40),
             K.revolve('case', [(0, -.045), (.040, -.045), (.040, -.016), (0, -.016)], grey, 64),
             K.move(K.revolve('cover', [(0, -.045), (.052, -.045), (.052, .008), (.046, .015), (0, .017)], grey, 64), (-.104, .004, 0)),
             K.move(K.revolve('window', [(0, .0171), (.019, .0171), (.019, .0183), (0, .0183)], black, 40), (-.108, -.006, 0)),
             K.box('crankcase', (-.185, -.098, -.110), (.065, .093, -.046), grey, .010), K.box('panel', (-.19, .064, -.060), (.26, .150, .030), black, .009),
             K.box('foot', (-.10, -.330, -.100), (-.02, -.0981, -.060), black, .004), K.box('swing', (.075, -.022, -.060), (.30, .022, -.020), black, .005)]
    P = 28.5e-3
    pins = [(P*cos(a), P*sin(a)) for a in np.radians(90+180/7*np.arange(8))]
    up, low = [(.0127*k, P-.0008*k) for k in range(21, 0, -1)], [(.0127*k, -P-.0012*k) for k in range(1, 22)]
    pins = up+pins+low
    for k, (x, y) in enumerate(pins):                    # 428: 12.7 a link, outside of the plates 14 mm apart
        o = 0 if k % 4 in (0, 1) else .0012
        parts += [K.move(K.revolve(f'link_{k}', [(0, -.0105+o), (.0056, -.0105+o), (.0056, .0035-o), (0, .0035-o)], link, 20), (x, y, 0)),
                  K.move(K.revolve(f'pin_{k}', [(0, .0036-o), (.0022, .0036-o), (.0022, .0042), (0, .0042)], pin, 12), (x, y, 0))]
    for k, (a, b) in enumerate(zip(pins, pins[1:])):
        d = np.subtract(b, a)
        o = .0003 if k % 2 == 0 else .0015
        parts.append(K.move(K.box(f'bar_{k}', (-.0030, -.0036, -.0102+o), (.0030, .0036, .0034-o), link),
                            (*np.add(a, b)/2, 0), (0, 0, float(np.degrees(np.arctan2(d[1], d[0]))))))
    return [K.move(o, rot=(90, 0, 0)) for o in parts]


@K.model
def yellow_floor(size=(1.7, 1.4), ground=-.05):
    """Yellow tiles, 33 cm, with pale joints. z = 0 their upper face. A long lamp hangs behind the viewer and lights the machine's face."""
    tile, joint = K.material('motor_tile', (.62, .36, .08), .45), K.material('motor_joint', (.50, .36, .30), .8)
    parts = [K.box('joints', (-size[0]/2, -size[1]/2, ground), (size[0]/2, size[1]/2, -.0004), joint)]
    parts.append(K.box('lamp', (-.7, -1.35, 1.30), (.7, -1.05, 1.32), K.material('motor_lamp', (1., .98, .94), .5, emit=12.)))
    for i in range(-3, 3):
        for j in range(-2, 2):
            lo, hi = np.maximum([i*.33+.07, j*.33+.05], [-size[0]/2, -size[1]/2]), np.minimum([i*.33+.397, j*.33+.377], [size[0]/2, size[1]/2])
            if (hi-lo).min() > .01:
                parts.append(K.box(f'tile_{i+3}_{j+2}', (*lo, -.0003), (*hi, 0), tile))
    return parts


# assembly_rail_*: four way socket strip, HomER v2 id 745 (CC BY 4.0). Scale from the holes for the two pins, 20 mm apart: 2.45 px/mm at 640 s.
SS_X = (-.071, -.025, .021, .067)                        # the four sockets
SS_PIN, SS_ROW = .010, .0235                             # the holes from the middle of a socket
SS_TOP, SS_DEEP, SS_RIM = .022, .0099, .026              # face of the sockets, depth of the holes, rim of the housing
SS_BOARD, SS_SEAT = (.1135, 0), .0220                    # the green board and what it lies on


def _assembly_rail_white(): return K.material('assembly_rail_white', (.80, .80, .78), .45), K.material('assembly_rail_inner', (.70, .70, .68), .5)


def _ring(name, half, wall, z0, z1, mat, r=.003):
    o = K.extrude(name, K.rounded_rect((-half[0], -half[1]), half, r), z0, z1, mat)
    K.cut(o, K.extrude('hollow', K.rounded_rect((-half[0]+wall, -half[1]+wall), (half[0]-wall, half[1]-wall), max(r-wall, .0008)), z0-.01, z1+.01, mat))
    return o


@K.model
def socket_strip_body():
    """Front half of the strip lying on its face, open side up: 300 x 76 x 26. The two left sockets have their bars already, with the leads and the switch; the two right ones have four empty square holes each, 9.1 x 9.6, 10.5 deep. Right end: purple guard under four ledges for the board, ribs round it."""
    white, inner = _assembly_rail_white()
    purple, dark = K.material('assembly_rail_purple', (.42, .22, .58), .5), K.material('assembly_rail_dark', (.05, .05, .05), .6)
    brass = K.material('assembly_rail_brass', (.66, .62, .50), .32, .75)
    blue, red = K.material('assembly_rail_blue', (.05, .16, .42), .5), K.material('assembly_rail_red', (.50, .04, .05), .5)
    steel = K.material('assembly_rail_steel', (.6, .6, .6), .3, .8)
    parts = [K.box('face', (-.1475, -.0355, 0), (.1475, .0355, .003), white, 0), _ring('wall', (.150, .038), .0022, 0, SS_RIM, white)]
    for i, x in enumerate(SS_X):
        b = K.box(f'socket_{i}', (x-.0205, -.0325, .0031), (x+.0205, .0325, SS_TOP), inner, .0006)
        for sx in (-1, 1):
            for sy in (-1, 1):
                a, c = x+sx*SS_PIN, sy*SS_ROW
                K.cut(b, K.box('hole', (a-.00455, c-.0048, SS_TOP-SS_DEEP), (a+.00455, c+.0048, .04), dark))
        K.cut(b, K.box('earth', (x-.0035, -.007, .012), (x+.0035, .007, .04), dark))
        parts += [b, K.box(f'earth_clip_{i}', (x-.0028, -.0060, .0121), (x+.0028, .0060, .0185), steel)]
        parts += [K.move(K.revolve(f'bolt_{i}{s}', [(0, 0), (.0022, 0), (.0022, .0006), (0, .0010)], steel, 16),
                         (x+s*.0045, s*.0125, SS_TOP+.00005)) for s in (-1, 1)]
    for i in (0, 1):
        for sx in (-1, 1):
            parts += [K.move(o, (SS_X[i]+sx*SS_PIN, 0, SS_TOP+.0002)) for o in _brass_bar(brass, f'_{i}{sx+1}')]
    posts = [(-.146+.0065, .0305), (-.146+.0065, -.0305), (.1400, .0305), (.1400, -.0305)]
    parts += [K.tube(f'post_{k}', .0014, .0034, .0031, SS_TOP, white, 24) for k, _ in enumerate(posts)]
    for o, p in zip(parts[-4:], posts): K.move(o, (*p, 0))
    # left end: the switch with the lead of the cord
    parts += [K.move(K.revolve('switch_ring', [(.007, 0), (.0135, 0), (.0135, .004), (.007, .004)], purple, 40), (-.117, 0, .0031)),
              K.box('switch', (-.123, -.006, .0032), (-.111, .006, .0190), white, .001)]
    # right end
    X, Y = SS_BOARD
    parts += [K.box('guard', (X-.015, -.024, .0031), (X+.015, .024, .0075), purple, .001)]
    parts += [K.box(f'guard_slot_{k}', (X-.008, y-.003, .0076), (X+.008, y+.003, .0079), dark) for k, y in enumerate((-.015, -.005, .005, .015))]
    parts += [K.box(f'ledge_{k}', (X+sx*.0165-.0018, sy*.0265-.0022, .0031), (X+sx*.0165+.0018, sy*.0265+.0022, SS_SEAT),
                    white) for k, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))]
    parts += [K.box(f'rib_{k}', lo, hi, white, .0004) for k, (lo, hi) in enumerate((((X+.0191, -.012, .0031), (X+.0207, .012, .0256)),
            ((X-.0207, -.012, .0031), (X-.0191, .012, .0256)), ((X-.008, .0296, .0031), (X+.008, .0312, .0256)),
            ((X-.008, -.0312, .0031), (X+.008, -.0296, .0256))))]
    # leads of the finished half; the cord goes out under the rim at the left
    wire = lambda n, p, m, r=.0009: K.sweep(n, K.smooth(p, 6), disc(r, 10), m)
    z = SS_TOP+.0075
    parts += [wire('lead_blue', [(-.143, .012, .0225), (-.128, .020, .0225), (-.098, .0235, .0235),
                                 (SS_X[0]-SS_PIN, .0150, z), (SS_X[0]+.012, .0150, z+.0004),
                                 (SS_X[1]-SS_PIN, .0150, z)], blue),
              wire('lead_red',
                   [(-.111, -.004, .0195), (-.098, -.010, .0225), (SS_X[0]+SS_PIN, -.0130, z), (SS_X[1]-.012, -.0130, z+.0004), (SS_X[1]+SS_PIN, -.0130, z)],
                   red)]
    return parts


def _brass_bar(mat, tag=''):
    """z = 0 where the strip meets the face of the socket."""
    parts = [K.box('strip'+tag, (-.0006, -.0275, 0), (.0006, .0275, .0062), mat)]
    for s in (-1, 1):
        y = s*SS_ROW
        loop = lambda x, b, z: [(-x, y-b, z), (x, y-b, z), (x, y+b, z), (-x, y+b, z)]
        c = K.loft(f'clip{tag}_{s}', [loop(.0034, .0036, -.0098), loop(.00425, .0045, -.0086), loop(.00425, .0045, .0012)], mat)      # rounded off at its lower end
        K.cut(c, K.box('gap', (-.0022, y-.0032, -.02), (.0022, y+.0032, -.0010), mat))
        parts.append(c)
    return parts


@K.model
def brass_bar():
    """Contact bar: brass strip on edge, 55 long, with a spring clip at each end, 8.5 x 9.0 x 9.8 deep."""
    return _brass_bar(K.material('assembly_rail_brass', (.66, .62, .50), .32, .75))


@K.model
def green_board():
    """Green board 37 x 58 x 1.6 with its parts upwards. z = 0 its lower face."""
    green, black = K.material('assembly_rail_green', (.03, .30, .12), .4), K.material('assembly_rail_chip', (.04, .04, .045), .4)
    tin, white = K.material('assembly_rail_tin', (.66, .66, .64), .35, .7), _assembly_rail_white()[0]
    parts = [K.box('board', (-.0185, -.029, 0), (.0185, .029, .0016), green, .0003),
             K.box('coil', (-.006, -.0075, .00165), (.006, .0075, .0090), black, .0006)]
    parts += [K.box(f'part_{k}', (x-a, y-b, .00165), (x+a, y+b,
                                  .0016+h), m) for k, (x, y, a, b, h, m) in enumerate(((-.012, .020, .003, .004, .0035, tin),
                                  (.010, .021, .004, .0025, .003, black), (-.011, -.020, .004, .003, .004, white),
                                  (.012, -.018, .002, .005, .003, black), (.012, .008, .0018, .0018, .003, tin),
                                  (-.0135, .004, .0015, .003, .002, tin)))]
    return parts


def _lip(mat):
    """The lip of the back, slanted by .6 mm at its lower end so that it finds its way into the housing."""
    loop = lambda x, y, z: [(a, b, z) for a, b in K.rounded_rect((-x, -y), (x, y), .0012)]
    o = K.loft('lip', [loop(.1468, .0348, -.0020), loop(.1474, .0354, -.0006), loop(.1474, .0354, .0040)], mat)
    K.cut(o, K.extrude('hollow', K.rounded_rect((-.1460, -.0340), (.1460, .0340), .0008), -.01, .01, mat))
    return o


@K.model
def socket_strip_cover():
    """Back half, outside up: 300 x 76 x 14. z = 0 is its rim; a lip 1.2 thick goes 2 mm further down, inside the housing's wall with .4 mm of play, slanted at its end. Pegs from its roof end .5 mm above seated bars and board."""
    white, inner = _assembly_rail_white()
    hole = K.material('assembly_rail_hole', (.12, .11, .10), .7)
    H = .014
    roof = H-.0020
    parts = [_ring('wall', (.150, .038), .0022, 0, H-.00205, white),
             K.extrude('roof', K.rounded_rect((-.150, -.038), (.150, .038), .003), roof, H, white, .0006)]
    parts += [_lip(inner)]
    for o in parts[0], parts[2]:                         # the notch for the cord
        K.cut(o, K.box('notch', (-.16, .0075, -.01), (-.13, .0165, .0025), inner))
    z = SS_TOP+.0002+.0062+.0005-SS_RIM                  # over the strips
    for i, x in enumerate(SS_X):
        for sx in (-1, 1):
            parts += [K.move(K.revolve(f'peg_{i}{sx}{sy}', [(0, z), (.0017, z), (.0022, roof-.00005), (0, roof-.00005)], inner, 16),
                             (x+sx*SS_PIN, sy*.0205, 0)) for sy in (-1, 1)]
    zb = SS_SEAT+.0016+.0005-SS_RIM
    parts += [K.move(K.revolve(f'board_peg_{k}', [(0, zb), (.0015, zb), (.0022, roof-.00005), (0, roof-.00005)], inner, 16),
                     (SS_BOARD[0]+a, b, 0)) for k, (a, b) in enumerate(((-.0150, -.0255), (.0150, .0255)))]
    parts += [K.move(K.revolve(f'screw_hole_{k}', [(0, H), (.0030, H), (.0030, H+.0002), (0, H+.0002)], hole, 20), (x, y,
                               0)) for k, (x, y) in enumerate(((-.1395, .0305), (-.1395, -.0305), (.140, .0305),
                               (.140, -.0305), (-.048, .031), (.044, .031), (-.048, -.031), (.044, -.031)))]
    parts += [K.box('label', (-.060, -.016, H), (.060, .016, H+.0001), inner)]
    return parts


@K.model
def socket_strip_table(size=(1.30, .86), high=.74):
    """White lacquered table, worn. z = 0 its top; the cord, its plug, the screws and the driver lie on it as in the film."""
    top, leg = K.material('socket_strip_table', (.66, .66, .63), .22), K.material('assembly_rail_leg', (.35, .35, .35), .4, .5)
    a, b = size[0]/2, size[1]/2
    return [K.box('top', (-a, -b, -.028), (a, b, 0), top, .003),
            *[K.box(f'leg_{i}{j}', (i*(a-.05)-.02, j*(b-.05)-.02, -high), (i*(a-.05)+.02, j*(b-.05)+.02, -.0281), leg) for i in (-1, 1) for j in (-1, 1)]]


@K.model
def socket_strip_tools():
    black, orange = K.material('assembly_rail_cord', (.03, .03, .03), .45), K.material('assembly_rail_orange', (.62, .13, .03), .4)
    steel, brass = K.material('assembly_rail_steel', (.6, .6, .6), .3, .8), K.material('assembly_rail_pin', (.66, .62, .50), .32, .75)
    r = .0036
    cord = [(-.1420, .012, .0245), (-.156, .012, .0240), (-.180, .008, .0160), (-.205, .000, .0060), (-.24, -.004, r+.0002),
            (-.30, .030, r+.0002), (-.330, .090, r+.0002), (-.300, .150, r+.0002), (-.250, .160, r+.0002),
            (-.215, .120, r+.0002), (-.218, .075, r+.0002), (-.245, .042, .0045), (-.268, .0195, .0125),
            (-.292, -.005, .0125), (-.32, -.03, .0045), (-.38, -.07, r+.0002), (-.50, -.09, r+.0002)]
    parts = [K.sweep('cord', K.smooth(cord, 8), disc(r, 14), black)]
    parts += [K.box('plug', (-.335, .195, .0002), (-.290, .240, .024), black, .006),
              K.sweep('plug_cord', K.smooth([(-.334, .222, .011), (-.37, .228, .009), (-.42, .235, r+.0002), (-.52, .25, r+.0002)], 6), disc(r, 14), black)]
    parts += [K.box(f'pin_{k}', (-.322+.018*k, .180, .010), (-.318+.018*k, .1949, .014), brass) for k in range(2)]
    for k, (x, y, a) in enumerate(((-.175, .150, 20), (-.165, .140, 80), (-.158, .152, -35), (-.170, .132, 130), (-.148, .138, 60), (-.150, .124, 10))):
        parts.append(K.move(K.revolve(f'screw_{k}', [(0, 0), (.0026, 0), (.0026, .0012), (.0012, .0022), (.0010, .011), (0, .012)], steel, 14),
                            (x, y, .0027), (90, 0, a)))
    parts += [K.move(K.revolve('handle',
                               [(0, 0), (.009, .001), (.0115, .012), (.0100, .030), (.0115, .055), (.0085, .078), (.0060, .082), (0, .082)],
                               orange, 20), (.300, -.045, .0118), (90, 0, 25)), K.move(K.revolve('blade',
                               [(0, .0821), (.0028, .0821), (.0028, .150), (.0008, .158), (0, .158)], steel, 14), (.300,
                               -.045, .0118), (90, 0, 25))]
    return parts
