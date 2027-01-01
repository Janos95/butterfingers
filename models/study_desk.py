"""The roll-top desk of DROID TRI+52ca9b6a+2023-10-18 (from 16.32 h on), four small drawers of which open by a round knob, and the study it stands in."""

import numpy as np

from models import kit as K, textures as T
from models.doors import _cushion
from models.kitchen_robot_stand import _pine
from models.locking_pot import _glass_window, _turn

GROUND = -.86                                             # the floor below the arm's foot
FRONT, HIGH = -.235, -.099                                # the plane of the drawers' fronts and the top of the desk, in the arm's frame
MID = .9107                                               # the desk is alike on both sides of this x
COLUMNS = dict(far=(.2620, .4390), near=(.4455, .6225))
ROWS = dict(top=(-.1820, -.0360, -.1120), low=(-.3515, -.1925, -.2790))         # lower, upper edge, knob
KNOB = dict(far=.3534, near=.5361)


def _honey(path):
    """Honey-coloured pine, grain along u."""
    n = 1024
    f, g = T._noise(n, n, (150, 4), 14), T._noise(n, n, (7, 3), 13)
    return T._save(path, T._mix([.58, .42, .19], [.77, .61, .33], np.clip(.6*f+.4*g, 0, 1)))


def _wood(k=1.):
    return K.material('locking_pot_honey', rough=.42, image=_honey(K.TEX/'locking_pot_honey.jpg'))


def _front(name, x0, x1, z0, z1, mat, back=-.0165):
    """A drawer's front: a plate with a rounded edge, a flat border and a panel 5 mm lower behind a slope."""
    def ring(d, y):
        return [(x0+d, y, z0+d), (x0+d, y, z1-d), (x1-d, y, z1-d), (x1-d, y, z0+d)]
    ob = K.loft(name, [ring(0, back), ring(0, -.0050), ring(.0015, -.0015), ring(.0050, 0), ring(.0200, 0), ring(.0270, -.0050)], mat)
    return K.box_uv(ob, .8)


def _knob(name, x, z, mat, y=-.0052):
    """Round dark knob, 30 mm across, on a neck of 10 mm; it stands 25 mm out."""
    p = K.revolve(name, [(0, 0), (.0085, 0), (.0085, .0020), (.0055, .0045), (.0050, .0070), (.0050, .0160), (.0075, .0155),
                         (.0143, .0172), (.0149, .0180), (.0149, .0207), (.0140, .0217), (.0120, .0222), (.0115, .0214),
                         (.0060, .0226), (0, .0230)], mat, 32)
    return K.move(p, (x, y, z), (-90, 0, 0))


@K.model
def study_worktop(moving=('near_top', 'far_top', 'near_low', 'far_low')):
    """Roll-top desk: x along it, y = 0 the plane of its drawers' fronts, y+ towards who sits at it, z = 0 its top. The four small drawers at its -x end slide out along +y by up to 34 cm: near (beside the knee hole) and far,
    top and low."""
    g = GROUND-HIGH
    wood, dark, brass = _wood(), K.material('locking_pot_knob', (.060, .055, .055), .45, .4), K.material('locking_pot_pull', (.70, .60, .38), .25, .8)
    inside = K.material('locking_pot_drawer_in', (.50, .37, .20), .7)
    mirror = lambda a, b: (2*MID-b, 2*MID-a)
    parts, joints = [], {}
    uv = lambda p, s=.9: K.box_uv(p, s)
    x0, x1 = COLUMNS['far'][0]-.004, COLUMNS['near'][1]+.008
    # the pedestal with the drawers that open
    body = uv(K.box('desk_right', (x0, -.480, g+.0004), (x1, -.0172, -.0264), wood))
    for c, (a, b) in COLUMNS.items():
        for r, (lo, hi, k) in ROWS.items():
            K.cut(body, K.box('hole', (a+.0080, -.462, lo+.0080), (b-.0080, .05, hi-.0080), inside))
    parts.append(body)
    for c, (a, b) in COLUMNS.items():
        for r, (lo, hi, k) in ROWS.items():
            n = f'{c}_{r}'
            d = _front(n, a, b, lo, hi, wood)
            u, v, w, h = a+.0130, b-.0130, lo+.0130, hi-.0260
            tray = K.box('tray', (u, -.380, w), (v, -.0140, h), inside)
            K.cut(tray, K.box('hollow', (u+.010, -.370, w+.008), (v-.010, -.0168, h+.05), inside))
            K.join(d, tray)
            K.join(d, _knob('knob', KNOB[c], k, dark))
            parts.append(d)
            if n in moving:
                joints[n] = dict(joint='slide', axis=[0., 1., 0.], limits=[0., .34], q0=0.)
    # the other pedestal, the boards under the top, all shut
    p0, p1 = mirror(x0, x1)
    parts += [uv(K.box('desk_left', (p0, -.480, g+.0004), (p1, -.0172, -.0264), wood)),
              uv(K.box('desk_apron', (x1+.0002, -.440, -.1680), (p0-.0002, -.0172, -.0264), wood))]
    for c, (a, b) in COLUMNS.items():
        for r, (lo, hi, k) in ROWS.items():
            u, v = mirror(a, b)
            parts += [_front(f'left_{c}_{r}', u, v, lo, hi, wood, -.0170), _knob(f'left_knob_{c}_{r}', 2*MID-KNOB[c], k, dark, -.0048)]
    for i, (a, b, out) in enumerate(((.6400, .9040, .012), (.9170, 1.1810, 0.))):                 # the first stands a little open, as in the video
        p = _front(f'apron_{i}', a, b, -.1600, -.0440, wood, -.0170)
        q = _knob(f'apron_knob_{i}', (a+b)/2, -.1180, dark, -.0048)
        parts += [K.move(p, (0, out, 0)), K.move(q, (0, out, 0))]
        if out:
            parts.append(K.box('apron_box', (a+.012, -.0168, -.1480), (b-.012, out-.0172, -.0600), inside))
    for side in (0, 1):
        a, b = (COLUMNS['far'][0], COLUMNS['near'][1]) if not side else mirror(COLUMNS['far'][0], COLUMNS['near'][1])
        for i, (lo, hi, k) in enumerate(((-.5210, -.3620, -.4440), (-.7000, -.5320, -.6200))):
            parts.append(_front(f'big_{side}{i}', a, b, lo, hi, wood, -.0170))
            m = (a+b)/2
            parts.append(K.sweep(f'big_bail_{side}{i}', K.smooth([(m-.040, -.0048, k+.012), (m-.040, .012, k+.010),
                    (m-.030, .020, k-.012), (m, .021, k-.018), (m+.030, .020, k-.012), (m+.040, .012, k+.010),
                    (m+.040, -.0048, k+.012)], 4), K.circle(.0035, 8), dark, (0, 0, 1)))
            parts.append(K.extrude(f'big_plate_{side}{i}', [(m+u, k+v) for u, v in ((-.055, .010), (-.030, .002),
                    (0, -.006), (.030, .002), (.055, .010), (.040, .024), (.018, .020), (0, .030), (-.018, .020),
                    (-.040, .024))], -.0048, -.0028, dark, axes='xzy'))
    top = K.extrude('desk_top',
                    [(-.500, -.0260), (-.0060, -.0260), (.0000, -.0225), (.0010, -.0170), (.0050, -.0140), (.0055, -.0060), (.0020, 0.), (-.500, 0.)],
                    .2430, 2*MID-.2430, wood, axes='yzx')
    parts.append(uv(top))
    # the hutch with its roll: sides, back, top, the rolled-up slats, the pigeonholes
    y = lambda v: v-FRONT
    z = lambda v: v-HIGH
    line = [(y(-.735), .0002), (y(-.203), .0002)]+[(p[0], p[1]) for p in K.smooth([(y(-.203), .012), (y(-.216), z(.000)),
            (y(-.250), z(.085)), (y(-.320), z(.190)), (y(-.410), z(.270)), (y(-.490), z(.2995))], 4)]+[(y(-.735), z(.2995))]
    for i, x in enumerate((.2520, 2*MID-.2800)):
        parts.append(uv(K.extrude(f'hutch_side_{i}', line, x, x+.0280, wood, axes='yzx')))
    a, b = .2802, 2*MID-.2802
    parts += [uv(K.box('hutch_back', (a, y(-.735), .0002), (b, y(-.722), z(.2990)), wood)),
              uv(K.box('hutch_top', (.2400, y(-.740), z(.3000)), (2*MID-.2400, y(-.490), z(.3180)), wood, .004, 2))]
    for i in range(3):
        parts.append(uv(K.box(f'hutch_slat_{i}', (a, y(-.530)+.006*i, z(.2050)+.031*i), (b, y(-.512)+.006*i, z(.2352)+.031*i), wood, .004, 1)))
    f0, f1 = y(-.7218), y(-.575)
    xs = [.3980, .6050, .7560]
    xs = xs+[2*MID-x-.0120 for x in xs[::-1]]
    for i, x in enumerate(xs):
        low = .0002 if i in (0, 5) else z(.0612)
        parts.append(uv(K.box(f'hole_wall_{i}', (x, f0, low), (x+.0120, f1, z(.2250)), wood)))
    parts.append(uv(K.box('hole_top', (xs[0], f0, z(.2252)), (xs[5]+.0120, f1, z(.2350)), wood)))
    parts.append(uv(K.box('hole_floor', (xs[0]+.0122, f0, z(.0490)), (xs[5]-.0002, f1, z(.0610)), wood)))
    for i in (0, 2, 4):
        parts.append(uv(K.box(f'hole_shelf_{i}', (xs[i]+.0122, f0, z(.1340)), (xs[i+1]-.0002, f1, z(.1420)), wood)))
    for i in (1, 3):
        m = (xs[i]+xs[i+1]+.012)/2
        parts.append(uv(K.box(f'hole_fin_{i}', (m-.0035, f0, z(.0612)), (m+.0035, f1-.02, z(.2248)), wood)))
    for i in (0, 4):
        parts.append(uv(K.box(f'hole_drawer_{i}', (xs[i]+.0140, f0+.01, z(.0625)), (xs[i+1]-.0020, f1+.006, z(.1325)), wood, .002, 1)))
        parts.append(K.move(K.revolve(f'hole_pull_{i}',
                                      [(0, 0), (.0040, 0), (.0035, .006), (.0075, .010), (.0080, .014), (.0050, .018), (0, .019)],
                                      brass, 20), ((xs[i]+xs[i+1]+.012)/2, f1+.0062, z(.0980)), (-90, 0, 0)))
    return K.cut_up(parts, .5), joints


@K.model
def study_desk_things():
    """On the desk, in the arm's frame: a black plastic tray with a remote control, a folded blue cloth."""
    t = HIGH+.0004
    black, grey = K.material('locking_pot_tray', (.025, .025, .028), .35), K.material('locking_pot_tray_remote', (.36, .36, .35), .5)
    blue = K.material('locking_pot_blue_cloth', (.22, .47, .66), .95)
    tray = K.box('tray', (-.095, -.062, t), (.095, .062, t+.048), black, .005, 2)
    K.cut(tray, K.box('hollow', (-.090, -.057, t+.004), (.090, .057, t+.06), black))
    remote = K.move(K.box('tray_remote', (-.080, -.022, 0), (.080, .022, .017), grey, .004, 2), (0, .008, t+.022), (0, 9, 6))
    parts = [K.move(p, (.505, -.375, 0), (0, 0, -8)) for p in (tray,)]+[K.move(remote, (.505, -.375, 0), (0, 0, -8))]
    parts += [_cushion('cloth_a', (.27, .20, .030), blue, (.850, -.350, t+.0165), (0, 0, 24)),
              _cushion('cloth_b', (.18, .15, .024), blue, (.760, -.385, t+.0450), (0, 0, -20))]
    return parts


@K.model
def round_study(day=1.8, light=30.):
    """The study round the desk, in the arm's frame: window wall at x = 1.585 with two windows, the wall behind the desk at y = -.75 with a picture, a plywood chair on steel legs at the desk, a white night table with a
    lamp and a blue marker before the window, the door at the far side."""
    g, X, Y, h = GROUND, 1.585, -.750, 1.55
    wall, trim = K.material('locking_pot_study_wall', (.60, .575, .50), .9), K.material('locking_pot_trim', (.86, .86, .87), .45)
    floor = K.material('locking_pot_study_floor', (.27, .265, .26), .95)
    white = K.material('locking_pot_white_table', (.84, .84, .82), .4)
    ply = K.material('locking_pot_ply', rough=.35, image=_pine(K.TEX/'pine.jpg'))
    steel = K.material('locking_pot_steel', (.40, .38, .35), .35, .8)
    x0, y1 = -1.9, 2.6
    parts = [K.box('floor', (x0-.1, Y-.1, g-.1), (X+.1, y1+.1, g), floor),
             K.box('wall_window', (X, Y-.1, g+.0002), (X+.1, y1+.1, h), wall),
             K.box('wall_desk', (x0-.1, Y-.1, g+.0002), (X-.0002, Y, h), wall),
             K.box('wall_door', (x0-.1, y1, g+.0002), (X-.0002, y1+.1, h), wall),
             K.box('wall_back', (x0-.1, Y+.0002, g+.0002), (x0, y1-.0002, h), wall),
             K.box('ceiling', (x0-.1, Y-.1, h+.0002), (X+.1, y1+.1, h+.1), trim)]
    parts += _glass_window('study_a', X, -.095, .665, .0, 1.30, day, sill=False)+_glass_window('study_b', X, .855, 1.930, .0, 1.30, day, sill=False)
    parts += [K.box('study_sill', (X-.085, -.190, -.022), (X-.0002, 2.05, -.0002), trim, .005, 2),
              K.box('study_apron', (X-.022, -.190, -.085), (X-.0002, 2.03, -.0222), trim, .003, 1),
              K.box('skirt_window', (X-.016, .02, g+.0004), (X-.0002, y1-.0004, g+.10), trim, .003, 1),
              K.box('skirt_desk', (x0+.0004, Y+.0002, g+.0004), (.24, Y+.016, g+.10), trim, .003, 1)]
    parts += [K.box('picture_frame', (-.46, Y+.0002, .431), (.544, Y+.022, 1.10), K.material('locking_pot_pale_frame', (.62, .55, .47), .5), .005, 2),
              K.box('picture_mat', (-.42, Y+.0222, .470), (.505, Y+.0245, 1.06), K.material('locking_pot_mat', (.50, .47, .45), .8)),
              K.box('picture_sheet', (-.33, Y+.0247, .555), (.415, Y+.0262, .98), K.material('locking_pot_sheet', (.80, .79, .76), .8)),
              K.box('picture_drawing', (-.22, Y+.0264, .62), (.33, Y+.0275, .90), K.material('locking_pot_drawing', (.33, .32, .33), .8))]
    parts += [K.box(f'ceiling_lamp_{i}', (x-.2, y-.2, h-.03), (x+.2, y+.2, h-.0002),
                    K.material('locking_pot_lamp', (1., .97, .92), .5, emit=light), .01,
                    1) for i, (x, y) in enumerate(((.7, .9), (-1.0, 1.0)))]
    # the door frame and the open door
    parts += [K.box('door_dark', (.05, y1-.012, g+.0004), (.85, y1-.0002, 1.15), K.material('locking_pot_door_dark', (.16, .15, .14), .9)),
              K.box('door_leaf', (.872, y1-.85, g+.012), (.912, y1-.03, 1.13), trim, .003, 1)]
    parts += [K.box(f'door_jamb_{i}', (a, y1-.030, g+.0004), (b, y1-.0126, 1.24), trim, .003, 1) for i, (a, b) in enumerate(((-.06, .05), (.85, .96)))]
    # night table: its drawer looks to -x
    t = -.170
    parts += [K.box('table_top', (1.150, .185, t-.022), (1.525, .662, t), white, .006, 2),
              K.box('table_box', (1.180, .205, t-.215), (1.505, .642, t-.0222), white, .003, 1),
              K.box('table_drawer', (1.166, .225, t-.195), (1.1798, .622, t-.045), white, .005, 2),
              K.box('table_shelf', (1.180, .2275, g+.13), (1.500, .6195, g+.15), white, .003, 1)]
    parts += [K.extrude(f'table_side_{i}',
                        [(1.180, g+.0004), (1.500, g+.0004), (1.500, t-.2152), (1.180, t-.2152), (1.205, t-.33), (1.225, g+.22), (1.180, g+.12)],
                        a, a+.022, white, axes='xzy') for i, a in enumerate((.2052, .6198))]
    parts.append(K.sweep('table_pull', K.smooth([(1.1655, .370, t-.125), (1.150, .372, t-.125), (1.148, .400, t-.112),
            (1.148, .4235, t-.128), (1.148, .447, t-.112), (1.150, .475, t-.125),
            (1.1655, .477, t-.125)], 4), K.circle(.0045, 8), K.material('locking_pot_brass', (.55, .40,
            .16), .3, .9), (0, 0, 1)))
    # the lamp
    shade = K.material('locking_pot_study_shade', (.90, .87, .76), .9, emit=.12*day)
    parts += [K.box('lamp_foot', (1.345, .445, t+.0002), (1.515, .615, t+.016), steel, .002, 1),
              K.move(K.revolve('lamp_pole', [(0, 0), (.0080, 0), (.0080, .370), (0, .370)], steel, 20), (1.430, .533, t+.0162)),
              K.move(K.revolve('lamp_shade', [(.150, .215), (.153, .215), (.146, .425), (.143, .425)], shade, 48), (1.425, .530, 0)),
              K.move(K.box('lamp_cross', (-.1445, -.003, 0), (.1445, .003, .004), steel), (1.425, .530, .226))]
    marker = K.revolve('marker',
                       [(0, 0), (.0080, 0), (.0085, .002), (.0085, .062), (.0050, .064), (.0045, .080), (0, .081)],
                       K.material('locking_pot_marker', (.05, .50, .68), .4), 24)
    parts.append(K.move(marker, (1.262, .385, t+.0090), (0, 90, -40)))
    # plywood chair: back and seat in one piece, slots in the back
    lean, wide = 12.3, .1950
    shell = K.extrude('chair_back', [(u, v) for u, v in K.rounded_rect((-wide, .0), (wide, .365), .035, 6)], -.006, .006, ply, .002, 1, axes='xzy')
    for i in range(6):
        K.cut(shell, K.box('slot', (-.115, -.05, .150+.030*i), (.120, .05, .161+.030*i), ply))
    K.box_uv(shell, .5)
    K.move(shell, (.8340, .1270, -.4265), (-lean, 0, 1.5))
    seat = K.box_uv(K.extrude('chair_seat', K.rounded_rect((-.180, -.345), (.180, .0), .035, 6), -.4380, -.4270, ply, .003, 1), .5)
    parts += [shell, K.move(seat, (.8370, .1330, 0))]
    chrome = K.material('locking_pot_chrome', (.75, .75, .76), .15, 1.)
    for i, (sx, y) in enumerate(((-.15, .10), (.15, .10), (-.15, -.17), (.15, -.17))):
        foot = .16 if y > 0 else -.21
        parts.append(K.sweep(f'chair_leg_{i}',
                             [(.837+sx*.6, y*.8, -.4482), (.837+sx, y, -.4490), (.837+sx*1.12, foot, g+.0004)],
                             K.circle(.009, 10), chrome, (0, 1, 0)))
    return K.cut_up(parts, .5)


@K.model
def desk_stand():
    """The table the arm stands on in the study: a wooden top on dark legs, z = 0 under the arm's foot."""
    wood = K.material('locking_pot_stand_wood', rough=.45, image=T.wood(K.TEX/'wood.jpg'))
    dark, alu = K.material('stand_steel', (.05, .05, .055), .5), K.material('profile', (.70, .71, .72), .35, .7)
    parts = [K.box_uv(K.box('stand_top', (-.62, -.216, -.060), (.155, 1.10, -.0204), wood, .003, 2), .9),
             K.box('stand_plate', (-.1088, -.12, -.0202), (.0998, .12, -.0006), alu, .001, 1)]
    parts += [K.box(f'stand_leg_{i}', (x, y, GROUND+.0004), (x+.07, y+.07, -.0602), dark, .003,
                    1) for i, (x, y) in enumerate(((-.58, -.18), (.075, -.18), (-.58, .99), (.075, .99)))]
    return K.cut_up(parts, .5)
