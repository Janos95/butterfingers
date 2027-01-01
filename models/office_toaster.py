"""Doors, drawers, knobs and levers with handles to grip (DROID)."""

import numpy as np

from models import toy_kitchen as AK, kit as K


def round_knob(r=.0185, deep=.0170):
    """The toy kitchen's knob as DROID AUTOLab+7cb094d5+2023-12-15-10h-24m-26s holds it: a printed plate on the face x = 0, on it a round body of 37 mm with a ridge right across. It turns about x; the ridge stands
    upright. The jaws hold the round body from both sides: points every 5 mm there. White marks on the plate show how far it is turned."""
    grey, dark = AK._grey(), K.material('toy_knob_ring', (.20, .22, .24), .5)
    plate = K.move(K.revolve('knob', [(0, .0004), (.0290, .0004), (.0310, .0012), (.0305, .0030), (0, .0030)], dark, 48), rot=(0, -90, 0))
    rings = [(r, .0034+k*(deep-.0044)/3) for k in range(4)]
    body = K.move(K.revolve('knob_body', [(0, .0010), (r+.0010, .0010), (r+.0010, .0030), *rings, (r-.0010, deep), (0, deep)], grey, 40), rot=(0, -90, 0))
    ridge = K.box('ridge', (-deep-.0060, -.0045, -r+.0010), (-deep+.0010, .0045, r-.0010), K.material('toy_grey_pale', (.62, .65, .67), .45), .0020, 2)
    return K.join(plate, K.join(body, ridge))


@K.model
def round_toy_kitchen(moving=('knob1', 'knob2', 'knob3'), angles={}):
    """white_toy_kitchen with the round knobs of the morning's recordings."""
    old, AK.knob = AK.knob, round_knob
    try:
        return AK.white_toy_kitchen(moving, angles)
    finally:
        AK.knob = old


@K.model
def office_wash_things():
    """What stands on the left washer in DROID IRIS+938130c4+2023-07-17-10h-55m-34s, in the frame of that washer; z = 0 is its top. One fixed piece: jug of detergent, cream blanket, navy towel with a cream end."""
    from models.laundry_room import _jug, _mats
    jug, cap, label, bag, navy, cream, yellow = _mats()
    return _jug((-.205, .155), 5., jug, cap, label)+[K.lump('blanket', (-.010, .185), (.085, .095, .10), cream, .14, 40, steps=9, z0=.0004),
                K.lump('towel', (.190, .200), (.125, .120, .16), navy, n=40, steps=9, z0=.0004),
                K.lump('towel_end', (.330, .150), (.050, .080, .05), cream, n=40, steps=9, z0=.0004)]


def _b(name, X, D, Z, mat, r=.0012, n=1):
    """A box: X to the right along a front, D into the furniture, Z up. The model's x is D, its y is -X."""
    return K.box(name, (D[0], -X[1], Z[0]), (D[1], -X[0], Z[1]), mat, r, n)


def _bar(name, X, z, steel, out=.032, deep=.017, high=.015):
    """A flat bar handle lying before the face D = 0, 32 mm out, on two legs. The jaws take the bar from above and below: points every 5 mm along it."""
    ring = lambda x: [(-out, -x, z-high/2), (-out+deep, -x, z-high/2), (-out+deep, -x, z+high/2), (-out, -x, z+high/2)]
    n = round((X[1]-X[0])/.005)
    bar = K.loft(name, [ring(X[0]+(X[1]-X[0])*k/n) for k in range(n+1)], steel)
    for i, x in enumerate((X[0]+.0001, X[1]-.0141)):
        K.join(bar, _b(f'leg_{i}', (x, x+.014), (-out+deep-.0006, .0012), (z-high/2+.0004, z+high/2-.0004), steel, 0))
    return bar


def _drawer(name, X, Z, handle, white, wood, steel, long=.44, wall=.012):
    """A drawer, drawn shut: white front 18 mm thick with a bar handle, wooden box behind it, open at the top. One closed object."""
    x0, x1, z0, z1 = X[0]+.026, X[1]-.026, Z[0]+.020, Z[1]-.028
    d = _b(name, X, (0, .0180), Z, white, .0015, 2)
    box = _b('box', (x0, x1), (.0176, long), (z0, z1), wood, .0010)
    K.cut(box, _b('room', (x0+wall, x1-wall), (.0176+wall, long-wall), (z0+.008, z1+.05), wood, 0))
    K.join(d, box)
    return K.join(d, _bar('bar', handle[0], handle[1], steel))


@K.model
def office_kitchen(moving=('top', 'middle'), ground=-.710, h=1.62):
    """White office kitchen of DROID IRIS+f94b8622+2023-12-12-17h-32m-19s: a run of base cabinets with a white counter and a steel sink, wall cupboards, a fridge at the left end, the room around it.
    The origin is the upper right corner of the top drawer's front at the height of the arm's base; x goes into the cabinets, y to the left along them. Joints `top`, `middle`, `bottom` (the three drawers), 0 is shut."""
    from models.room import lamps
    white, wood = K.material('office_toaster_white', (.83, .83, .81), .45), K.material('office_toaster_birch', (.72, .50, .28), .55)
    steel, dark = K.material('office_toaster_nickel', (.52, .51, .49), .32, .7), K.material('office_toaster_gap', (.20, .20, .20), .8)
    top, inox = K.material('office_toaster_counter', (.88, .88, .86), .35), K.material('office_toaster_steel', (.58, .58, .57), .28, .8)
    black = K.material('office_toaster_black', (.04, .04, .045), .3)
    wall, floor = K.material('office_toaster_wall', (.80, .80, .77), .85), K.material('office_toaster_floor', (.72, .66, .50), .5)
    paper = K.material('office_toaster_paper', (.86, .86, .84), .7)
    W, DEEP, BACK, LOW = .457, .600, .762, -.612
    joints, movers, parts = {}, [], []
    rows = dict(top=((-.1465, -.0015), -.058), middle=((-.3800, -.1495), -.225), bottom=((LOW+.002, -.3830), -.440))
    for n, (Z, z) in rows.items():
        d = _drawer(n, (-W+.0015, -.0015), Z, ((-.348, -.108), z), white, wood, steel)
        if n in moving:
            joints[n] = dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .400], q0=0.)
        movers.append(d)
    # the drawers' cabinet: two sides, back, floor; the others are closed boxes behind their fronts
    parts += [_b('side_l', (-W-.012, -W+.010), (.0195, DEEP), (LOW, .0015), white, 0),
              _b('side_r', (-.010, .012), (.0195, DEEP), (LOW, .0015), white, 0),
              _b('back', (-W+.0102, -.0102), (DEEP-.02, DEEP), (LOW, .0015), white, 0),
              _b('cabinet_floor', (-W+.0102, -.0102), (.0195, DEEP-.0202), (LOW-.016, LOW), white, 0),
              _b('toe', (-1.0, 2.2), (.06, DEEP), (ground, LOW-.0162), dark, 0)]
    parts += [_b('sink_unit', (.0122, .945), (.0195, DEEP), (LOW, -.24), dark, 0), _b('sink_unit_l', (.0122, .030), (.0195, DEEP), (-.2398, .0015), dark, 0)]
    for i, (a, b) in enumerate(((.0015, .4535), (.4565, .9100))):
        d = _b(f'sink_door_{i}', (a, b), (0, .0190), (LOW+.002, -.0015), white, .0015, 2)
        x = .398 if i == 0 else .498
        K.join(d, K.move(_bar('door_bar', (-.117, .117), 0, steel), (0, -x-.0075, -.145), (90, 0, 0)))
        parts.append(d)
    parts += [_b('washer', (.9140, 1.5140), (0, DEEP), (LOW, -.0015), inox, .002, 1),
              _b('washer_bar', (.96, 1.47), (-.045, -.030), (-.085, -.070), inox, .004, 2),
              _b('washer_leg_l', (.97, .985), (-.0305, .001), (-.083, -.072), inox, 0),
              _b('washer_leg_r', (1.445, 1.460), (-.0305, .001), (-.083, -.072), inox, 0),
              _b('end_unit', (1.518, 2.20), (0, DEEP), (LOW, -.0015), white, .0015)]
    # left: a microwave under the counter over a wide drawer that stays shut
    parts += [_b('oven_unit', (-.985, -W-.0125), (.0195, DEEP), (LOW, -.3200), dark, 0),
              _b('oven_drawer', (-.985, -W-.003), (0, .0190), (LOW+.002, -.3205), white, .0015, 2),
              _bar('oven_bar', (-.960, -.720), -.462, steel)]
    parts += [_b('oven', (-.975, -W-.0125), (.012, .45), (-.3195, -.012), inox, .003, 2),
              _b('oven_door', (-.960, -.640), (.004, .0125), (-.300, -.030), black, .003, 1),
              _b('oven_panel', (-.630, -.480), (.006, .0125), (-.300, -.030), black, .003, 1),
              _b('oven_grip', (-.668, -.650), (-.020, .0045), (-.280, -.050), black, .004, 2)]
    parts.append(_b('fridge', (-1.80, -1.01), (-.06, .60), (ground+.03, 1.05), inox, .01, 2))
    # the counter in four pieces round the sink, whose bowl hangs in the opening
    S, T = (.092, .800), (.130, .470)
    parts += [_b('counter_l', (-1.0, S[0]), (-.030, BACK-.0004), (.0022, .040), top, .002, 1),
              _b('counter_r', (S[1], 2.2), (-.030, BACK-.0004), (.0022, .040), top, .002, 1),
              _b('counter_f', (S[0]+.0002, S[1]-.0002), (-.030, T[0]), (.0022, .040), top, .002, 1),
              _b('counter_b', (S[0]+.0002, S[1]-.0002), (T[1], BACK-.0004), (.0022, .040), top, .002, 1)]
    sink = _b('sink', (S[0]+.001, S[1]-.001), (T[0]+.001, T[1]-.001), (-.180, .0385), inox, .004, 2)
    K.cut(sink, _b('bowl', (S[0]+.010, S[1]-.010), (T[0]+.010, T[1]-.010), (-.170, .08), inox, .02, 3))
    parts += [sink, _b('tap_foot', (.42, .47), (.505, .555), (.0402, .075), inox, .004, 2), K.sweep('tap',
                       [(.53, -.445, .076), (.53, -.445, .20), (.50, -.445, .245), (.40, -.445, .250), (.36, -.445, .235)],
                       K.circle(.010, 14), inox, (0, 1, 0))]
    # on the counter, all fixed: draining rack with plates and a white box, thermos jug, bottle
    wire = K.material('office_toaster_wire', (.86, .87, .88), .4)
    for k in range(9):
        x = -.655+.052*k
        parts.append(_b(f'rack_{k}', (x, x+.004), (.300, .560), (.0402, .0442), wire, 0))
    parts += [_b('rack_f', (-.655, -.235), (.296, .2998), (.0402, .130), K.material('office_toaster_box', (.80, .86, .90), .5), .0005),
              _b('rack_b', (-.655, -.235), (.5602, .564), (.0402, .130), wire, 0)]
    for k in range(3):
        parts.append(K.move(K.revolve(f'plate_{k}', [(0, 0), (.055, 0), (.100, .012), (.100, .015), (.054, .004), (0, .004)], top, 40),
                            (.43, .33+.045*k, .148), (90, 0, 0)))
    jug = K.revolve('jug', [(0, 0), (.055, 0), (.062, .004), (.064, .060), (.054, .110), (.045, .122), (0, .122)], inox, 40)
    K.join(jug, K.revolve('jug_lid', [(0, .1215), (.046, .1215), (.046, .150), (.030, .160), (0, .160)], black, 32))
    K.join(jug, K.box('jug_grip', (-.012, -.095, .030), (.012, -.050, .150), black, .004, 2))
    parts += [K.move(jug, (.42, .065, .0402)), K.move(K.revolve('bottle',
                           [(0, 0), (.030, 0), (.032, .003), (.032, .13), (.016, .155), (.016, .175), (0, .175)],
                           K.material('office_toaster_bottle', (.25, .42, .70), .35), 28), (.545, .030, .0402))]
    # wall cupboards, towel dispenser
    for i, (a, b) in enumerate(((-1.250, -.855), (-.852, -.457), (-.454, -.060))):
        parts.append(_b(f'upper_{i}', (a, b), (.440, BACK-.0004), (.520, 1.300), white, .0015, 1))
        x = b-.055 if i != 2 else a+.040
        parts.append(K.move(_bar(f'upper_bar_{i}', (-.080, .080), 0, steel), (.440, -x-.0075, .650), (90, 0, 0)))
    parts.append(_b('towels', (-.055, .330), (.620, BACK-.0004), (.440, .900), inox, .03, 3))
    # the room
    X0, X1, D0 = -1.95, 2.7, -2.6
    parts += [_b('floor', (X0-.1, X1+.1), (D0-.1, BACK+.1), (ground-.1, ground), floor, 0),
              _b('wall_back', (X0-.1, X1+.1), (BACK, BACK+.1), (ground, h), wall, 0),
              _b('wall_l', (X0-.1, X0), (D0, BACK), (ground, h), wall, 0),
              _b('wall_r', (X1, X1+.1), (D0, BACK), (ground, h), wall, 0),
              _b('wall_f', (X0-.1, X1+.1), (D0-.1, D0), (ground, h), wall, 0),
              _b('roof', (X0-.1, X1+.1), (D0-.1, BACK+.1), (h, h+.1), wall, 0),
              _b('board', (X0+.0004, X0+.02), (-1.3, -.15), (.30, 1.05), K.material('office_toaster_board', (.42, .43, .45), .8), 0)]
    r = np.random.default_rng(5)
    for k in range(14):
        d, z = -1.24+.15*(k % 7), .36+.34*(k//7)+r.uniform(0, .04)
        parts.append(_b(f'sheet_{k}', (X0+.0202, X0+.022), (d, d+.115), (z, z+.26),
                        paper if k % 4 else K.material('office_toaster_red', (.75, .25, .20), .7), 0))
    return K.cut_up(parts)+lamps([(-1.2, -.4), (-1.2, 1.2), (-.1, -.8)], h)+movers, joints


@K.model
def deluxe_toaster(apart=.0885, travel=.0667, w=.129):
    """Black and chrome toaster for four slices ("Avante Deluxe") on z = 0, its sloping front looks to -x. Origin: middle of the front's foot. Joints `lever_right`, `lever_left` (as one stands before it; right is -y) slide down
    along the front, 0 is up. Between them a wide chrome bar that stays, below it two dials."""
    black, dark = K.material('office_toaster_toast_black', (.022, .022, .024), .30), K.material('office_toaster_toast_slot', (.006, .006, .006), .8)
    chrome, mirror = K.material('office_toaster_chrome', (.78, .78, .77), .12, .95), K.material('office_toaster_mirror', (.50, .51, .49), .10, .95)
    side = [(.0015, .006), (.0397, .1590), (.056, .180), (.085, .200), (.120, .214), (.180, .222), (.230, .220),
            (.258, .205), (.275, .180), (.282, .120), (.280, .006)]
    body = K.extrude('body', side, -w+.0125, w-.0125, black, .004, 2, 'xzy')
    front = lambda z: .25*z                              # how far in the front is at the height z
    for i, y in enumerate((-apart, apart)):
        K.cut(body, K.extrude(f'shaft_{i}', [(-.02, .040), (.075, .040), (.075, .146), (-.02, .146)], y-.0265, y+.0265, dark, 0, 1, 'xzy'))
    K.cut(body, K.extrude('shaft_m', [(-.02, .100), (.070, .100), (.070, .146), (-.02, .146)], -.043, .043, dark, 0, 1, 'xzy'))
    for i in range(4):
        y = -.0915+.061*i
        K.cut(body, K.box(f'slot_{i}', (.088, y-.0125, .10), (.243, y+.0125, .30), dark))
    parts = [body]
    big = [(x+(.010 if x > .1 else -.004)*(1 if z > .01 else .5), z+(.005 if z > .1 else 0)) for x, z in side]
    for i, (a, b) in enumerate(((-w, -w+.0122), (w-.0122, w))):
        parts.append(K.extrude(f'end_{i}', big, a, b, black, .003, 2, 'xzy'))
        inner = [(.140+(x-.140)*.86, .110+(z-.110)*.86) for x, z in side]
        parts.append(K.extrude(f'plate_{i}', inner, a-.0010 if i == 0 else b+.0002, a-.0002 if i == 0 else b+.0010, mirror, 0, 1, 'xzy'))
    band = [(.0412, .1660), (.0560, .1812), (.0850, .2012), (.0850, .2036), (.0545, .1838), (.0390, .1680)]
    parts.append(K.extrude('band', band, -w+.0126, w-.0126, chrome, .0004, 1, 'xzy'))
    parts.append(_b('grip', (-.0405, .0405), (.0120, .0690), (.118, .127), chrome, .003, 2))
    slope = -float(np.degrees(np.arctan(.25)))
    for i, y in enumerate((-.0434, .0438)):
        dial = K.revolve(f'dial_{i}', [(0, .0004), (.0125, .0004), (.0120, .004), (.0095, .014), (.0050, .019), (0, .0195)], chrome, 28)
        parts.append(K.move(dial, (front(.053), y, .053), (0, -90+slope*-1, 0)))
    for i, (y, z) in enumerate(((.004, .040), (.004, .052), (.004, .064), (-.016, .052))):
        parts.append(K.move(K.box(f'key_{i}', (-.0030, -.006, -.0025), (-.0004, .006, .0025), chrome, .0008, 1), (front(z), y, z), (0, -slope, 0)))
    joints = {}
    axis = np.array([-.25, 0, -1.])/1.0625**.5
    for n, y in (('lever_right', -apart), ('lever_left', apart)):
        k = _b(n, (-y-.0215, -y+.0215), (.0060, .0480), (.1190, .1290), chrome, .0030, 2)
        parts.append(K.join(k, _b('stem', (-y-.006, -y+.006), (.0475, .0640), (.1200, .1280), dark, 0)))
        joints[n] = dict(joint='slide', axis=axis.round(6).tolist(), limits=[0., travel], q0=0.)
    movers = parts[-2:]
    return parts[:-2]+movers, joints


@K.model
def steel_green_kitchen(ground=-.860, h=1.55):
    """Steel counter in front of a green wall, DROID IRIS+7dfa2da3+2023-06-01-15h-12m-08s: wooden doors with steel bars, sink, microwave in the left corner, paper roll; the toaster is a thing of its own.
    Origin: the counter's front left corner on its top; x goes to the wall behind, y to the left."""
    from models.board_wipe import _speckle
    from models.doors import _maple
    from models.room import lamps
    green = K.material('office_toaster_green_wall', (.13, .24, .13), .85)
    wood = K.material('office_toaster_oak', rough=.45, image=_maple(K.TEX/'office_toaster_oak.jpg', (196, 132, 58), (10, 11, 9)))
    inox, bar = K.material('office_toaster_counter_steel', (.46, .46, .45), .30, .85), K.material('office_toaster_bar_steel', (.60, .60, .58), .30, .85)
    pale, floor = K.material('office_toaster_stone_wall', (.74, .74, .74), .7), K.material('office_toaster_grey_tile', (.46, .45, .43), .5)
    joint, black = K.material('office_toaster_tile_joint', (.30, .29, .28), .8), K.material('office_toaster_gloss', (.014, .014, .016), .12)
    keys, white = K.material('office_toaster_keys', (.62, .66, .70), .5), K.material('office_toaster_roll', (.90, .90, .89), .9)
    dark = K.material('office_toaster_dark', (.03, .03, .03), .6)
    lit = K.material('office_toaster_digits', (.10, .9, .35), .5, emit=3.)
    BACK, X1, T = .640, 3.20, .030
    S, D = (1.420, 1.980), (.085, .500)
    # the counter in four pieces round the sink, a raised edge at its left end and behind
    parts = [_b('counter_l', (0, S[0]), (0, BACK-.0004), (-T, 0), inox, .002, 1), _b('counter_r', (S[1], X1), (0, BACK-.0004), (-T, 0), inox, .002, 1),
             _b('counter_f', (S[0]+.0002, S[1]-.0002), (0, D[0]), (-T, 0), inox, .002, 1),
             _b('counter_b', (S[0]+.0002, S[1]-.0002), (D[1], BACK-.0004), (-T, 0), inox, .002, 1),
             _b('edge_l', (-.012, -.0003), (0, BACK-.0004), (-T, .115), inox, .002, 1),
             _b('edge_b', (.0003, X1), (BACK-.0140, BACK-.0004), (.0003, .115), inox, .002, 1)]
    sink = _b('sink', (S[0]+.001, S[1]-.001), (D[0]+.001, D[1]-.001), (-.200, -.0015), inox, .004, 2)
    K.cut(sink, _b('bowl', (S[0]+.010, S[1]-.010), (D[0]+.010, D[1]-.010), (-.190, .08), inox, .02, 3))
    parts += [sink, K.sweep('tap',
                            [(.555, -1.70, .0004), (.555, -1.70, .22), (.530, -1.70, .27), (.440, -1.70, .28), (.380, -1.70, .25)],
                            K.circle(.011, 14), bar, (0, 1, 0))]
    # fronts: cupboards, a dishwasher behind the third
    low = ground+.10
    parts += [_b('body', (0, S[0]-.002), (.0195, BACK-.0004), (low, -T-.0004), dark, 0),
              _b('body_r', (S[1]+.002, X1), (.0195, BACK-.0004), (low, -T-.0004), dark, 0),
              _b('body_s', (S[0]-.0016, S[1]+.0016), (.0195, BACK-.0004), (low, -.2004), dark, 0),
              _b('body_f', (S[0]-.0016, S[1]+.0016), (.0195, D[0]-.002), (-.2000, -T-.0004), dark, 0),
              _b('kick', (0, X1), (.07, BACK-.0004), (ground, low-.0004), dark, 0)]
    seams = (0, .298, .570, 1.062, 1.400, 1.740, 2.080, 2.640, X1)
    for i, (a, b) in enumerate(zip(seams, seams[1:])):
        parts.append(_b(f'door_{i}', (a+.0015, b-.0015), (0, .0190), (low+.004, -T-.004), wood, .001, 1))
        m = (a+b)/2+(.045 if i == 0 else 0)
        p, q = m-.075, m+.075
        z = -.075
        parts += [_b(f'bar_{i}', (p, q), (-.034, -.024), (z-.006, z+.006), bar, .001, 1)]+[_b(f'bar_{i}_{j}', (x, x+.010),
                     (-.0238, -.0003), (z-.005, z+.005), bar, 0) for j, x in enumerate((p, q-.010))]
    parts.append(_b('washer_plate', (.600, .760), (-.0015, -.0002), (-.058, -.040), dark, 0))
    # microwave, turned a little to the left: shell, glossy door, panel with keys, steel strip below
    W, H, L, foot = .482, .262, .340, .022
    m = [_b('mw', (0, W), (.0200, L), (foot, foot+H), dark, .003, 1),
         _b('mw_door', (.0005, W-.092), (0, .0195), (foot+.0440, foot+H-.001), black, .002, 1),
         _b('mw_panel', (W-.0910, W-.0005), (0, .0195), (foot+.0440, foot+H-.001), black, .002, 1),
         _b('mw_strip', (.0005, W-.0930), (-.0010, .0195), (foot, foot+.0430), bar, .002, 1),
         _b('mw_button', (W-.0910, W-.0005), (-.0010, .0195), (foot, foot+.0430), bar, .002, 1),
         _b('mw_window', (.055, W-.145), (-.0010, -.0002), (foot+.075, foot+.210), dark, 0)]
    m += [_b(f'mw_keys_{i}', (W-.078, W-.018), (-.0010, -.0002), (foot+a, foot+b), keys, 0) for i, (a, b) in enumerate(((.060, .090), (.170, .205)))]
    m += [_b(f'mw_key_{i}', (W-.074+.022*(i % 3), W-.064+.022*(i % 3)), (-.0010, -.0002),
             (foot+.104+.016*(i//3), foot+.110+.016*(i//3)), keys, 0) for i in range(12)]
    m += [_b(f'mw_digit_{i}', (W-.066+.018*i, W-.058+.018*i), (-.0010, -.0002), (foot+.226, foot+.238), lit, 0) for i in range(2)]
    m += [_b(f'mw_foot_{i}', (x, x+.03), (d, d+.03), (.0003, foot-.0003), dark,
             0) for i, (x, d) in enumerate(((.03, .05), (W-.06, .05), (.03, L-.06), (W-.06, L-.06)))]
    parts += [K.move(ob, (.198, -.018, 0), (0, 0, -5.6)) for ob in m]
    # paper roll on its stand, kettle and grinder at the far end
    roll = K.revolve('roll', [(.021, .0100), (.056, .0100), (.056, .2700), (.021, .2700)], white, 40)
    parts += [K.move(roll, (.385, -.945, 0)), K.move(K.revolve('roll_stand',
                            [(0, .0003), (.050, .0003), (.050, .0080), (.008, .0090), (.008, .3050), (0, .3100)], dark,
                            32), (.385, -.945, 0)),
              _b('grinder', (2.20, 2.36), (.36, .56), (.0003, .200), bar, .008, 2), _b('grinder_top', (2.21, 2.35), (.37, .55), (.2005, .290), dark, .008, 2),
              K.move(K.revolve('kettle', [(0, .0003), (.075, .0003), (.080, .01), (.070, .150), (.050, .185), (0, .190)], bar, 32), (.40, -2.55, 0))]
    for i in range(12):
        x = 1.12+.028*i
        parts.append(K.sweep(f'rack_{i}', [(BACK-.016, -x, .30), (BACK-.20, -x, .29), (BACK-.21, -x, .40)], K.circle(.0025, 8), bar, (0, 1, 0)))
    parts += [_b('rack_a', (1.10, 1.45), (BACK-.215, BACK-.205), (.402, .410), bar, 0),
              _b('rack_b', (1.10, 1.45), (BACK-.205, BACK-.195), (.278, .286), bar, 0),
              _b('socket', (.60, .67), (BACK-.008, BACK-.0004), (.24, .35), white, .002, 1)]
    # the room
    D0 = -2.4
    parts += [_b('floor', (-.15, X1+.1), (D0-.1, BACK+.1), (ground-.1, ground-.0010), joint, 0),
              _b('wall_back', (-.0125, X1), (BACK, BACK+.1), (ground, h), pale, 0),
              _b('wall_l', (-.112, -.0125), (D0, BACK+.1), (ground, h), green, 0),
              _b('wall_r', (X1, X1+.1), (D0, BACK), (ground, h), pale, 0),
              _b('wall_f', (-.15, X1+.1), (D0-.1, D0), (ground, h), pale, 0),
              _b('roof', (-.15, X1+.1), (D0-.1, BACK+.1), (h, h+.1), pale, 0),
              _b('skirt', (-.0120, -.0020), (D0, -.002), (ground, ground+.10), bar, 0)]
    for i in range(6):
        for j in range(8):
            a, b = -.012+.60*i-.30*(j % 2), D0+.30*j
            if a+.596 > 0 and a < X1:
                parts.append(_b(f'tile_{i}_{j}', (max(a, -.011), min(a+.596, X1-.001)), (b, min(b+.296, .069)), (ground-.0009, ground), floor, 0))
    return K.cut_up(parts)+lamps([(-.55, -.7), (-.55, -2.1), (.20, -1.4)], h)
