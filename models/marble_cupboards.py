"""Taps, dials and doors."""
from math import cos, radians, sin

import numpy as np

from models import kit as K
from models.rail_box import _carpet, _dark_granite, _sheet


@K.model
def lab_counter(width=.325, right=.325, rod=.0071, stand=.0300, ground=-.705, h=1.75):
    """Black cupboard under a dark granite counter in the office corner of the lab, with the room around it. The origin is at the outer hinge corner of the left door of the pair, at the
    height of the arm's base; x goes into the cupboard, y to the left along its face. As rail_counter, but both doors turn, each about its outer edge: joints `door` (left) and `door_right`, from shut (0) outwards (-x); the right door is 17 mm wider here than in the video, so that both turn alike; behind it a carcass with a shelf, too (a guess: it is never open in the video). Its upright bar handle: rod = radius (the jaws stop at 14.2 mm on it), stand = the bar's middle before the face."""
    black, edge = K.material('counter_black', (.060, .062, .062), .55), K.material('counter_bar', (.016, .016, .017), .4)
    stone = K.material('dark_granite', rough=.28, image=_dark_granite(K.TEX/'dark_granite.jpg'))
    floor = K.material('office_carpet', rough=.95, image=_carpet(K.TEX/'office_carpet.jpg'))
    navy, dark = K.material('office_navy', (.035, .035, .070), .6), K.material('office_dark', (.065, .065, .070), .8)
    white = K.material('office_white', (.70, .70, .68), .5)
    clear, steel = K.material('bag_grey', (.45, .47, .50), .35), K.material('post_steel', (.62, .62, .62), .3, .9)
    lo, hi, t = ground+.008, -.0150, .018                 # lower and upper edge of the doors, their thickness
    end, left = -width-.003-right, 1.17
    deep = .60

    def bar(y, z, name='bar', rounds=16):
        """Bar 156 mm long on two posts 96 mm apart; z is its middle."""
        b = K.move(K.revolve(name,
                             K.densify([(0, -.078), (rod-.0008, -.078), (rod, -.0772), (rod, .0772), (rod-.0008, .078), (0, .078)], .004),
                             edge, rounds), (-stand, y, z))
        for s in (-.048, .048):
            K.join(b, K.sweep('post', [(-stand+.002, y, z+s), (.0004, y, z+s)], K.circle(.0038, 12), edge, (0, 0, 1)))
        return b

    parts = []
    # The door that turns, and its fixed neighbour.
    door = K.box('door', (0, -width, lo), (t, 0, hi), black, .0008, 1)
    K.join(door, bar(-width+.040, -.185))
    pair = K.box('door_right', (0, 0, lo), (t, right, hi), black, .0008, 1)      # modelled around its hinge at the outer edge
    K.join(pair, bar(right-.040, -.185))
    # Carcass, open behind the door; a shelf with a clear box and a white bag.
    c = t+.0006
    for name, p, q in (('side', (c, .0004, lo), (deep, .0184, hi)),
                       ('middle', (c+.02, -width-.012, lo), (deep, -width+.004, hi)),
                       ('side_right', (c, end-.0004, lo), (deep, end+.0176, hi)),
                       ('bottom_right', (c, end+.018, lo), (deep, -width-.0124, lo+.018)),
                       ('back_right', (deep-.012, end+.018, lo+.0184), (deep, -width-.0124, hi)),
                       ('shelf_right', (c+.02, end+.018, -.330), (deep-.0125, -width-.0124, -.312)),
                       ('lid_right', (c, end+.018, hi-.006), (deep-.0125, -width-.0124, hi)),
                       ('bottom', (c, -width+.0044, lo), (deep, .0002, lo+.018)),
                       ('back', (deep-.012, -width+.0044, lo+.0184), (deep, .0002, hi)),
                       ('shelf', (c+.02, -width+.0044, -.330), (deep-.0125, .0002, -.312)), ('lid', (c, -width+.0044, hi-.006), (deep-.0125, .0002, hi))):
        parts.append(K.box(name, p, q, black, .0005, 1))
    box = K.box('bin', (.05, -.300, -.3115), (.30, -.110, -.150), clear, .001, 1)
    K.cut(box, K.box('bin', (.054, -.296, -.3070), (.296, -.114, -.1), clear))
    parts += [box, K.box('tissue', (.06, -.290, lo+.0186), (.30, -.130, lo+.20), white, .03, 4)]
    # Two waste fronts at the left, open above, with bags hanging over the rims.
    for i, (y0, y1) in enumerate(((.0215, .386), (.390, .772))):
        parts += [K.box(f'waste_{i}', (0, y0, lo), (t, y1, -.130), black, .0008, 1),
                  K.box(f'waste_side_{i}', (c, y1-.012, lo), (deep, y1+.0035, hi), black, .0005, 1),
                  K.box(f'waste_back_{i}', (deep-.012, y0+.001, lo), (deep, y1-.0125, hi), black)]
        rim = [(.055, y0+.05, -.085), (.05, .5*(y0+y1), -.105), (.055, y1-.06, -.085), (.30, y1-.05, -.070),
               (.33, .5*(y0+y1), -.070), (.30, y0+.05, -.070), (.055, y0+.05, -.085)]
        parts.append(K.sweep(f'bag_{i}', K.smooth(rim, 6), [(.007*a, .026*b) for a, b in K.circle(1., 12)], clear, (0, 0, 1)))
        parts.append(bar(y1-.040 if i == 0 else y0+.040, -.330, f'waste_bar_{i}', 12))
    parts.append(K.box('cupboard_left', (0, .7765, lo), (deep, left, hi), black, .001, 1))
    for name, y0, y1, z0, z1, col, rows, seed in (('paper_only', .045, .325, -.362, -.243, None, 2, 3),
            ('recycling', .485, .735, -.390, -.175, (.02, .16, .50), 1, 4)):
        s = K.box(name, (-.0014, y0, z0), (-.0002, y1, z1), K.material(f'sheet_{name}', rough=.5, image=_sheet(K.TEX/f'sheet_{name}.jpg', col, rows, seed)))
        parts.append(K.fit_uv(s, (y0, z0), (y1, z1), (1, 2), True))
    top = K.box('stone', (-.022, end-.0015, hi+.0010), (.665, left+.02, .030), stone, .003, 2)
    parts.append(K.box_uv(top, .45))
    parts += [K.box('gable', (-.010, end-.030, ground+.0002), (.667, end-.002, h-.001), dark, .001, 1),
              K.box('wall_back', (.6675, end-.030, ground), (.77, 2.6, h), navy),
              K.box('seam', (.6655, .30, .0304), (.6673, .304, h-.001), steel)]
    # What stands on the stone: guillotine, two hole punches, sharpener, tub of pens, staple remover, a black tray.
    maple, grey = K.material('cutter_board', (.62, .42, .17), .5), K.material('cutter_grey', (.10, .10, .11), .5)
    cut = K.box('cutter', (.24, .235, .0304), (.60, .545, .050), maple, .003, 2)
    for p, q in (((.55, .205, .0304), (.61, .56, .066)), ((.18, .205, .0304), (.55, .232, .062))):
        K.join(cut, K.box('cutter', p, q, grey, .004, 2))
    parts.append(cut)
    for i, (x, y, a) in enumerate(((.27, .015, 12), (.41, .085, 78))):
        p = K.box('punch', (-.045, -.105, 0), (.045, .105, .072), edge, .020, 4)
        K.join(p, K.box('punch', (-.0465, -.095, .018), (-.0452, .095, .034), white, .0004, 1))
        p.name = f'punch_{i}'
        parts.append(K.move(p, (x, y, .0304), (0, 0, a)))
    parts.append(K.box('sharpener', (.44, -.225, .0304), (.60, -.135, .130), edge, .012, 3))
    tub = K.loft('tub', [K.rounded_rect((-a, -b), (a, b), .02,
            6) and [(x, y, z) for x, y in K.rounded_rect((-a, -b), (a, b), .02, 6)] for a, b, z in ((.068, .080, 0),
            (.080, .092, .165))], K.material('tub_clear', (.42, .45, .48), .25))
    parts += [K.move(tub, (.50, -.480, .0304)), K.box('tub_lid', (.415, -.578, .1958), (.585, -.382, .212), white, .006, 3),
              K.box('tray', (.36, .60, .0304), (.62, .80, .14), edge, .01, 2),
              K.box('eraser', (.40, -.612, .0304), (.47, -.5805, .115), edge, .004, 2)]
    pens = [(.85, .22, .02), (.05, .35, .12), (.05, .10, .45), (.75, .60, .10)]
    for k in range(14):
        parts.append(K.box(f'pen_{k}', (.4190, -.545+.0095*k, .050+.018*(k*7 % 5)),
                           (.4205, -.538+.0095*k, .066+.018*(k*7 % 5)), K.material(f'pen_{k%4}', pens[k % 4], .4)))
    red = K.material('remover_red', (.45, .045, .02), .4)
    for i, a in enumerate((-28, 28)):
        r = K.extrude(f'remover_{i}', [(0, -.008), (.030, -.010), (.052, -.004), (.052, .004), (.030, .010), (0, .008)], 0, .010, red, .002, 2)
        parts.append(K.move(r, (.030, -.205+.012*(-1)**i, .0306), (0, 0, 170+a)))
    # The room: carpet, a white filing cabinet, a paper box, the glass office at the right, a wooden wall.
    pale, wood = K.material('filing', (.56, .57, .58), .45), K.material('office_wood', (.060, .050, .042), .6)
    glass = K.material('office_glass', (.030, .040, .050), .12)
    parts += [K.box_uv(K.box('floor', (-3.2, -4.2, ground-.08), (4.4, 2.6, ground), floor), .5),
              K.box('ceiling', (-3.2, -4.2, h), (4.4, 2.6, h+.08), white),
              K.box('wall_left', (-3.2, 2.6, ground), (4.4, 2.7, h), white),
              K.box('wall_rear', (-3.3, -4.2, ground), (-3.2, 2.7, h), white),
              K.box('wall_far', (4.4, -4.2, ground), (4.5, 2.7, h), dark),
              K.box('wall_right', (-3.2, -4.3, ground), (4.4, -4.2, h), wood)]
    parts += [K.box('filing', (.05, left+.10, ground+.0002), (.62, left+.56, -.10), pale, .004, 2)]+[K.box(f'filing_{k}',
                    (.0360, left+.115, ground+.03+.185*k), (.0498, left+.545, ground+.205+.185*k), pale, .004,
                    2) for k in range(3)]
    parts += [K.box('paper_box', (.90, end-.50, ground+.0002), (1.22, end-.10, -.28), white, .006, 2),
              K.box('office_glass', (1.10, -2.2, ground+.10), (1.112, end-.62, h-.12), glass),
              K.box('office_glass_2', (1.112, -2.212, ground+.10), (3.2, -2.2, h-.12), glass)]
    parts += [K.box(f'frame_{k}', p, q, white, .002, 1) for k, (p, q) in enumerate((((1.08, end-.619, ground+.0002), (1.13, end-.57, h-.001)),
            ((1.08, -2.26, ground+.0002), (1.111, -2.2125, h-.001)),
            ((1.0995, -2.199, ground+.0002), (1.13, end-.6192, ground+.0998))))]
    parts.append(K.box('screen', (1.095, -1.90, .42), (1.0990, -1.50, .72), K.material('office_screen', (.10, .42, .75), .3, emit=1.5)))
    lamp = K.material('office_lamp', (1., .98, .94), .5, emit=26.)
    parts += [K.box(f'lamp_{i}', (x, y, h-.03), (x+.6, y+.6, h-.0004), lamp) for i, (x, y) in enumerate(((-1.5, .3), (-.75, -1.5), (.0, 1.3), (1.6, -1.2)))]
    door.name, pair.name = 'door', 'door_right'
    return parts+[door, pair], {'door': dict(joint='hinge', axis=[0., 0., -1.], limits=[0., 1.75], q0=0.),
                  'door_right': K.hinged(pair, (0, end, 0), (0., 1.75))}


@K.model
def marble_oven(tilt=8.2, rows=(.118, .179)):
    """Black+Decker toaster oven on a slotted wooden crate. The front faces -x and leans back; glass door hinged at its lower edge, a grey bar handle hangs before its upper edge, two dials on the right.
    As black_oven, but its door is shut for good and both knobs turn: joints `knob_low` and `knob_top`, 0 with the bar level, turning to the left (seen from before the oven) counts up, with a stop
    3 degrees past level (12h-04m-34s turned one against it: it sprang back). Knobs measured anew in 11h-35m-45s: 61 mm apart, disc 40 mm, bar 10 mm thick, standing about 29 mm out.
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
    knobs, joints = [], {}
    chrome, grip = K.material('marble_cupboards_chrome', (.80, .81, .82), .16, .95), K.material('marble_cupboards_knob', (.30, .31, .32), .4, .2)
    for name, z in zip(('knob_low', 'knob_top'), rows):
        parts.append(K.move(K.revolve(f'ring_{name}', [(.0212, .0004), (.0222, .0004), (.0222, .0009), (.0212, .0009)], dark, 40), (x(z), -.143, z), (0, -90+tilt, 0)))
        d = K.revolve(name, [(0, .0008), (.0200, .0008), (.0200, .0085), (.0200, .0142), (.0192, .0150), (0, .0153)], grip, 40)
        K.join(d, K.dense(K.box('bar', (-.0050, -.0190, .0100), (.0050, .0190, .0290), chrome, .0015, 1), .0045))
        d.name = name
        K.move(d, rot=(0, -90+tilt, 0))
        knobs.append(d)
        joints[name] = K.hinged(d, (x(z), -.143, z), (-4.9, .052), 0., (-cos(t), 0., sin(t)))
    parts.append(K.move(K.box('lamp_field', (-.006, -.010, .0005), (.006, .010, .0015), K.material('office_oven_red', (.25, .03, .04), .3)), (x(.226), -.143, .226), (0, -90+tilt, 0)))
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
    K.move(door, (.0025, 0, .0820))
    return parts+[door]+knobs, joints


@K.model
def black_stove_kitchen(ground=-.92, h=1.50, knobs=(-.1315, -.2095), foot=.050):
    """Black slide-in stove with coil burners between granite counters, with its kitchen; everything but two knobs is fixed. Origin: the arm's base; x goes to the wall, y to the left along it.
    The control panel at the front rises 30 degrees towards the wall: its edges, icons and lamp come from three frames of the moving wrist camera (1 to 3 mm). Joints `knob_left` and `knob_second`
    (from the left end), 0 = pointer at OFF, turning to the left (seen from above) counts up; such knobs turn all the way round, here there is a stop at 170 degrees both ways.
    The knob: disc 55 mm, on it a ridge 20 mm wide (the jaws stop at 20.7 mm), 36 mm high at the front end, falling off at the pointer. The two knobs at the right end are fixed."""
    from models.stone_counter import _olive_granite
    from models.dark_kitchen import _boards
    black = K.material('marble_cupboards_panel', (.045, .046, .047), .55)
    body = K.material('marble_cupboards_stove_black', (.018, .018, .020), .35)
    gloss = K.material('marble_cupboards_hob', (.010, .010, .011), .12)
    shine = K.material('marble_cupboards_knob_black', (.012, .012, .014), .16)
    glass = K.material('marble_cupboards_display', (.020, .022, .024), .10)
    white = K.material('marble_cupboards_print', (.80, .80, .78), .6)
    orange = K.material('marble_cupboards_orange', (.80, .17, .03), .5)
    green = K.material('marble_cupboards_digits', (.05, .75, .30), .5, emit=1.2)
    red = K.material('marble_cupboards_lamp_red', (.45, .03, .02), .3)
    chrome = K.material('marble_cupboards_wire', (.70, .70, .69), .18, .95)
    coil = K.material('marble_cupboards_coil', (.075, .075, .08), .5, .4)
    steel = K.material('marble_cupboards_steel', (.62, .62, .61), .25, .9)
    stone = K.material('marble_cupboards_granite', rough=.25, image=_olive_granite(K.TEX/'marble_cupboards_granite.jpg'))
    wood = K.material('marble_cupboards_floor', rough=.45, image=_boards(K.TEX/'marble_cupboards_boards.jpg'))
    front, wall = K.material('marble_cupboards_cabinet', (.70, .67, .62), .5), K.material('marble_cupboards_wall', (.78, .73, .64), .8)
    dark = K.material('marble_cupboards_fryer', (.030, .030, .032), .3)
    cream, tan = K.material('marble_cupboards_mug', (.82, .82, .80), .3), K.material('marble_cupboards_spoon', (.70, .52, .28), .6)
    cloth = K.material('marble_cupboards_towel', (.78, .80, .80), .9)
    blue = K.material('marble_cupboards_towel_blue', (.33, .62, .70), .9)
    a, b = -.0377, -.797                                   # left and right end of the stove
    tilt, x0, z0, top, slab = radians(30), .318, -.042, .005, -.012
    on = lambda u, s=0.: (x0+u*cos(tilt)-s*sin(tilt), z0+u*sin(tilt)+s*cos(tilt))      # u up along the panel, s out of it -> x, z

    def flat(name, u0, u1, y0, y1, mat, s0=.0003, s1=.0008, r=0.):
        """A thin plate on the panel."""
        return K.move(K.move(K.box(name, (u0, y0, s0), (u1, y1, s1), mat, r, 2), rot=(0, -30, 0)), (x0, 0, z0))

    def knob(name):
        d = K.revolve(name, [(0, .0008), (.0275, .0008), (.0275, .0070), (.0255, .0105), (0, .0115)], shine, 40)
        r = K.extrude('ridge',
                      [(-.0258, .0090), (.0262, .0090), (.0262, .0125), (.0140, .0310), (-.0225, .0360), (-.0258, .0330)],
                      -.0101, .0101, shine, .0010, 1, axes='xzy')
        r = K.dense(r, .0045)
        K.paint(r, orange, lambda c, n: c.x > .0135 and n.x > .4 and n.z > .3 and abs(c.y) < .0050)
        K.join(d, r)
        d.name = name
        return K.move(d, rot=(0, -30, 0))

    outline = lambda s, f: [(x0-.020-f, -.110), (.4160, -.110), on(.1132, s), on(0., s), (x0-.014-f, z0-.014)]
    parts = [K.extrude('panel', outline(0., 0.), b+.0342, a-.0342, black, .0015, 1, axes='xzy')]
    parts += [K.extrude(f'cap_{i}', outline(.007, .004), y, y+.0338, body, .005, 3, axes='xzy') for i, y in enumerate((a-.0338, b))]
    joints, moving = {}, []
    for name, y in zip(('knob_left', 'knob_second'), knobs):
        x, z = on(foot)
        k = knob(name)
        joints[name] = K.hinged(k, (x, y, z), (-2.97, 2.97), 0., (-sin(tilt), 0., cos(tilt)))
        moving.append(k)
    for i, y in enumerate((a+b-knobs[1], a+b-knobs[0])):
        x, z = on(foot, .0002)
        parts.append(K.move(knob(f'knob_fixed_{i}'), (x, y, z)))
    for i, y in enumerate((*knobs, a+b-knobs[1], a+b-knobs[0])):       # icon, OFF and the numbers round each knob
        parts += [flat(f'icon_{i}_{k}', u0, u1, y+p, y+q, white) for k, (u0, u1, p, q) in enumerate(((.0900, .0908, -.006, .006),
                (.0980, .0988, -.006, .006), (.0909, .0979, -.006, -.0052), (.0909, .0979, .0052, .006)))]
        parts.append(flat(f'off_{i}', .0830, .0860, y-.0050, y+.0050, white))
        parts += [flat(f'number_{i}_{k}', foot+.0325*cos(radians(g))-.0012, foot+.0325*cos(radians(g))+.0012,
                       y+.0325*sin(radians(g))-.0009, y+.0325*sin(radians(g))+.0009,
                       white) for k, g in enumerate((38, 62, 90, 118, 146, 180, 214, 242, 270, 298, 322))]
    for i, y in enumerate((-.1690, a+b+.1690)):
        parts.append(K.move(K.revolve(f'lamp_{i}', [(0, .0003), (.0022, .0003), (.0022, .0014), (0, .0018)], red, 14),
                            (on(.0118)[0], y, on(.0118)[1]), (0, -30, 0)))
    parts += [flat('display', .018, .090, -.520, -.316, glass, .0003, .0012, .0003),
              flat('digits', .044, .054, -.452, -.424, green, .0014, .0018),
              flat('display_line', .020, .088, -.3560, -.3552, black, .0014, .0018)]
    parts += [flat(f'touch_{i}', u, u+.0022, y, y+.013, white, .0014,
                   .0017) for i, (u, y) in enumerate((u, y) for u in (.030, .066) for y in (-.505, -.480, -.395, -.374, -.346, -.329))]
    # Hob with a raised rim, four coils in chrome dishes, two wire racks on it.
    parts += [K.box('hob', (.4166, b, -.055), (.9790, a, top-.004), gloss, .002, 1)]
    parts += [K.box(f'rim_{i}', p, q, gloss, .0015, 2) for i, (p, q) in enumerate((((.4170, b+.0005, top-.0038), (.4330, a-.0005, top)),
            ((.9640, b+.0005, top-.0038), (.9785, a-.0005, top)), ((.4332, a-.0165, top-.0038), (.9638, a-.0005, top)),
            ((.4332, b+.0005, top-.0038), (.9638, b+.0165, top))))]
    g = top-.0038
    for i, (x, y, r) in enumerate(((.548, -.212, .098), (.825, -.212, .076), (.548, -.622, .076), (.825, -.622, .098))):
        parts.append(K.move(K.revolve(f'dish_{i}',
                                      [(.010, .0002), (r+.019, .0002), (r+.019, .0040), (r+.010, .0052), (r+.004, .0022), (.010, .0018)],
                                      steel, 56), (x, y, g)))
        q, k = r, 0
        while q > .020:
            parts.append(K.move(K.revolve(f'coil_{i}_{k}', [(q-.0095, .0085), (q-.0075, .0068), (q-.0020, .0068),
                    (q, .0085), (q, .0125), (q-.0018, .0140), (q-.0077, .0140), (q-.0095, .0125)], coil, 48), (x, y, g)))
            q, k = q-.0150, k+1
    wire = K.circle(.0028, 8)
    for i, (y0, y1) in enumerate(((-.405, -.085), (-.750, -.430))):
        x1, x2, z = .455, .935, .0240
        c = .035
        loop = [(x1+c, y1, z), (x2-c, y1, z), (x2, y1-c, z), (x2, y0+c, z), (x2-c, y0, z), (x1+c, y0, z), (x1, y0+c, z),
                (x1, y1-c, z), (x1+c-.0001, y1-.0001, z)]
        parts.append(K.sweep(f'rack_{i}', loop, wire, chrome, up=(0, 0, 1)))
        parts += [K.sweep(f'rack_{i}_{k}', [(x1+.0035, y, z), (x2-.0035, y, z)], K.circle(.0019, 8), chrome,
                          up=(0, 0, 1)) for k, y in enumerate(np.linspace(y0+.045, y1-.045, 6))]
        parts += [K.sweep(f'rack_{i}_b{k}', [(x, y0+.0035, z-.0048), (x, y1-.0035, z-.0048)], K.circle(.0022, 8), chrome,
                          up=(0, 0, 1)) for k, x in enumerate((.60, .79))]
        parts += [K.box(f'rack_foot_{i}_{k}', (x-.003, y-.003, g+.0001), (x+.003, y+.003, z-.0032),
                        chrome) for k, (x, y) in enumerate(((x1+.06, y0), (x2-.06, y0), (x1+.06, y1), (x2-.06, y1)))]
    # Below: drawer, oven door with a bar.
    parts += [K.box('oven_body', (.345, b+.002, ground+.05), (.970, a-.002, -.1105), body),
              K.box('oven_door', (.322, b+.006, ground+.22), (.3446, a-.006, -.125), gloss, .004, 2),
              K.box('oven_drawer', (.322, b+.006, ground+.06), (.3446, a-.006, ground+.21), body, .004, 2)]
    parts.append(K.sweep('oven_bar',
                         [(.3215, a-.06, -.175), (.283, a-.075, -.175), (.278, .5*(a+b), -.175), (.283, b+.075, -.175), (.3215, b+.06, -.175)],
                         K.circle(.010, 14), body, up=(0, 0, 1)))
    # Counters with cupboards; the granite goes up the wall.
    far, left, right = .990, 1.75, -1.30
    for name, y0, y1 in (('left', a+.0015, left), ('right', right, b-.0015)):
        parts += [K.box_uv(K.box('counter_'+name, (.384, y0, slab-.038), (far-.0005, y1, slab), stone, .003, 2), .62),
                  K.box('base_'+name, (.420, y0+.001, ground+.09), (far-.0005, y1-.0005, slab-.0385), front)]
    for i, (y0, y1) in enumerate(((-.030, .395), (.400, .845), (.850, 1.295), (1.300, 1.745), (-1.295, -.805))):
        parts += [K.box(f'front_{i}', (.4015, y0, ground+.10), (.4195, y1, slab-.045), front, .0015, 1)]
        y = y0+.05 if i % 2 else y1-.05
        parts.append(K.sweep(f'pull_{i}',
                             K.smooth([(.4012, y, -.115), (.372, y, -.115), (.372, y, -.275), (.4012, y, -.275)], 4),
                             K.circle(.005, 10), steel, up=(0, 1, 0)))
    parts += [K.box_uv(K.box('splash', (far, right, slab-.05), (far+.02, left, h-.001), stone), .62),
              K.box('uppers', (.660, -.02, .56), (far-.0005, left-.001, 1.30), front, .002, 1),
              K.box('hood', (.52, b, .62), (far-.0005, -.0205, .70), K.material('marble_cupboards_hood', (.72, .72, .70), .4), .004, 2)]
    parts += [K.box('socket', (far-.006, .020, .235), (far-.0003, .090, .350), white, .002, 1)]
    # On the counter: air fryer, mug with spoons, towel, tongs, paper cup; a steel bowl on the rack.
    z = slab+.0002
    fry = K.box('fryer', (.672, .130, z), (.960, .395, z+.300), dark, .035, 5)
    parts += [fry, K.box('fryer_front', (.6655, .160, z+.040), (.6718, .365, z+.205), steel, .002, 1),
              K.box('fryer_grip', (.612, .245, z+.075), (.6652, .280, z+.195), dark, .008, 3),
              K.box('fryer_band', (.6665, .160, z+.215), (.6718, .365, z+.255), steel, .002, 1)]
    mug = K.revolve('mug', [(0, 0), (.036, 0), (.040, .004), (.042, .100), (.0385, .100), (.0365, .006), (0, .006)], cream, 40)
    mug = K.join(mug, K.sweep('mug_ear',
                              K.smooth([(-.0395, 0, .082), (-.066, 0, .076), (-.066, 0, .032), (-.0385, 0, .026)], 5),
                              K.circle(.0055, 10), cream, up=(0, 1, 0)))
    parts.append(K.move(mug, (.742, .030, z), (0, 0, 60)))
    parts += [K.sweep(f'spoon_{i}', [(.742+p, .030+q, z+.0125), (.742+u, .030+v, z+t)], K.circle(r, 10), m, up=(1, 0,
            0)) for i, (p, q, u, v, t, r, m) in enumerate(((.010, .012, -.020, -.052, .275, .0060, tan),
            (-.012, .014, .020, -.040, .330, .0050, dark)))]
    for i, (x, y, dx, dy, t, g_, m) in enumerate(((.560, .150, .085, .060, .030, 25, cloth),
            (.520, .115, .055, .035, .024, -20, blue), (.600, .205, .060, .040, .022, 60, cloth))):
        parts.append(K.move(K.box(f'towel_{i}', (-dx, -dy, 0), (dx, dy, t), m, .011, 4), (x, y, z+.0002+.00*i), (0, 0, g_)))
    parts += [K.sweep(f'tongs_{i}', [(.425, .050, z+.0068), (.560, .046+.011*s, z+.0068)],
                      [(p, .0055*q) for p, q in ((-.0055, -1), (.0055, -1), (.0055, 1), (-.0055, 1))], steel,
                      up=(0, 0, 1)) for i, s in enumerate((-1.4,))]
    parts.append(K.move(K.revolve('tongs_ring', [(.0055, .0002), (.0125, .0002), (.0135, .0035), (.0125, .0070), (.0055, .0070), (.0045, .0035)], dark, 24),
                        (.408, .0505, z)))
    parts.append(K.move(K.revolve('paper_cup',
                                  [(0, .004), (.0285, .004), (.0285, 0), (.0300, 0), (.0410, .112), (.0425, .114), (.0395, .114), (.0288, .0052), (0, .0052)],
                                  cream, 40), (.500, .420, z)))
    bowl = K.revolve('bowl', [(0, 0), (.050, 0), (.078, .018), (.098, .055), (.106, .105), (.110, .1065), (.1105, .1085),
                              (.1045, .1080), (.0962, .056), (.0766, .0198), (.0494, .0018), (0, .0018)], steel, 64)
    parts.append(K.move(bowl, (.628, -.198, .0272)))
    # The room.
    parts += [K.box_uv(K.box('floor', (-2.6, -1.9, ground-.06), (far+.02, left+.02, ground), wood), .9),
              K.box('wall_left', (-2.6, left+.0005, ground), (far+.02, left+.12, h), wall),
              K.box('wall_right', (-2.6, -2.02, ground), (far+.02, -1.90, h), wall),
              K.box('wall_rear', (-2.72, -2.02, ground), (-2.6, left+.12, h), wall),
              K.box('ceiling', (-2.72, -2.02, h), (far+.02, left+.12, h+.06), white),
              K.box('wall_behind', (far+.0005, -1.90, ground), (far+.02, right-.0005, h-.001), wall),
              K.box('fridge', (.30, -1.895, ground+.02), (far-.001, right-.005, .82), steel, .01, 2),
              K.box('fridge_gap', (.2985, -1.893, -.10), (.2998, right-.007, -.09), dark),
              K.box('window', (-.70, left-.012, .15), (.20, left+.0002, 1.10), K.material('marble_cupboards_window', (.88, .94, 1.), .4, emit=5.)),
              K.box('window_bar', (-.28, left-.024, .12), (-.24, left-.0125, 1.13), dark)]
    lamp = K.material('marble_cupboards_ceiling_lamp', (1., .95, .86), .5, emit=16.)
    parts += [K.box(f'lamp_room_{i}', (x, y, h-.025), (x+.5, y+.5, h-.0004), lamp) for i, (x, y) in enumerate(((-.55, .35), (-.45, -1.0), (-1.8, -.3)))]
    return parts+moving, joints


@K.model
def tan_flask(r=.0440, height=.272, cap=.0211):
    """Tan steel bottle, as yeti, whose small cap turns on the lid: joint `cap`, 0 as found, turning to the left (seen from above) counts up; stops at 150 degrees both ways. Carrying loop at +x."""
    tan, lid = K.material('yeti_tan', (.80, .65, .45), .55), K.material('yeti_cap', (.82, .67, .47), .4)
    b = K.revolve('flask', [(0, .0002), (r-.003, .0002), (r, .003), (r, .036), (r-.0006, .0366), (r-.0006, .0374), (r, .038), (r, .178), (r-.004, .190), (.034, .198), (.032, .200), (.0355, .202), (.0355, .232), (.0335, .2345), (.0215, .2360),
                            (.0195, .2375), (0, .2375)], tan, 56)
    K.paint(b, lid, lambda c, n: c.z > .200)
    K.join(b, K.sweep('loop', K.smooth([(.0345, -.013, .214), (.050, -.013, .205), (.056, -.010, .186), (.056, .010, .186), (.050, .013, .205), (.0345, .013, .214)], 4), [(.0022*p, .0040*q) for p, q in K.circle(1., 10)], lid, up=(1, 0, 0)))
    c = K.dense(K.revolve('cap', [(0, .0003), (cap-.0014, .0003), (cap, .0018), (cap, .0290), (cap-.0022, .0338), (0, .0342)], lid, 48), .0045)
    K.join(c, K.box('mark', (.0060, -.0012, .0342), (.0150, .0012, .0345), K.material('yeti_mark', (.50, .36, .20), .6)))
    c.name = 'cap'
    return [b, c], {'cap': K.hinged(c, (0, 0, .2378), (-2.62, 2.62))}


@K.model
def marble_cupboards():
    """marble_counter whose two right wall cupboards open, each about its outer edge: joints `door_right` (the first from the right, hinge at its right) and `door_left` (the second, hinge at its left), from shut (0)
    outwards, as far as 105 degrees (cup hinges). Behind them a carcass with a wall between, a shelf and little in it (a guess). Of the painted flower only the petals that lie on one door are there."""
    from models.candy_and_cutlery import _panel_door, _pull, marble_counter
    white, steel = K.material('candy_white', (.86, .86, .85), .45), K.material('candy_steel', (.55, .55, .54), .3, .9)
    box = K.material('marble_cupboards_sleeve', (.70, .76, .80), .5)
    xf, zb, y0, w, back, h = .279, .455, -.115, .43, .612, 1.45
    lo, hi = y0+.055, y0+.055+2*w                       # the two doors together
    gone = {'upper', 'upper_door_0', 'upper_door_1', 'upper_bar_0', 'upper_bar_1', 'lock'}
    keep, petals = [], []
    for p in marble_counter():
        if p.name in gone:
            continue
        if p.name.startswith(('petal', 'flower')):
            ys = [(p.matrix_world @ v.co).y for v in p.data.vertices]
            if min(ys) > lo+.004 and max(ys) < lo+w-.004:
                petals.append(p)
            continue
        keep.append(p)
    c = xf+.0200
    keep += [K.box('upper', (c, hi+.0002, zb), (back-.0003, 2.4, h), white, .001, 1),
             K.box('upper_side', (c, y0, zb), (back-.0003, lo-.0002, h), white, .001, 1),
             K.box('upper_wall', (c+.004, lo+w-.009, zb+.0182), (back-.0123, lo+w+.009, h-.0182), white),
             K.box('upper_floor', (c, lo, zb), (back-.0003, hi, zb+.018), white, .0005, 1),
             K.box('upper_top', (c, lo, h-.018), (back-.0003, hi, h), white),
             K.box('upper_back', (back-.0120, lo, zb+.0182), (back-.0003, hi, h-.0182), white),
             K.box('shelf_0', (c+.02, lo+.0002, zb+.40), (back-.0123, lo+w-.0092, zb+.418), white),
             K.box('shelf_1', (c+.02, lo+w+.0092, zb+.40), (back-.0123, hi-.0002, zb+.418), white),
             K.box('sleeve', (c+.06, lo+w+.09, zb+.0184), (c+.20, lo+w+.26, zb+.22), box, .02, 3)]
    joints, doors = {}, []
    for name, hinge_y, side, bar in (('door_right', lo+.0015, 1, w-.0375), ('door_left', hi-.0015, -1, w-.0375)):
        a, b = sorted((0., side*(w-.003)))
        d = _panel_door(name, 0., a, b, zb+.0003, h, .0192, white)
        y = side*bar
        K.join(d, K.dense(_pull('bar', ((-.0002, y, zb+.075), (-.0002, y, zb+.180)), (-.0303, 0, 0), steel, .0045), .006))
        if name == 'door_right':
            K.join(d, K.move(K.revolve('lock', [(0, 0), (.010, 0), (.010, .003), (0, .003)], steel, 20), (-.0002, .315-hinge_y, zb+.225), (0, -90, 0)))
            for p in petals:
                p.data.transform(p.matrix_world)
                p.matrix_world = K.Matrix.Identity(4)
                K.join(d, K.move(p, (-xf, -hinge_y, 0)))
        d.name = name
        joints[name] = K.hinged(d, (xf, hinge_y, 0), (0., 1.83), 0., (0., 0., float(side)))
        doors.append(d)
    return keep+doors, joints


@K.model
def marble_lever_tap(shut=44.9, stop=45.9, least=18., light_lever=False):
    """white_lever_tap whose lever starts shut (degrees from upright towards the spout) and has its other end stop at `least`: with the water fully on it was seen at 19 to 23 degrees."""
    from models.white_kitchen import white_lever_tap
    parts, joints = white_lever_tap(shut, stop)
    if light_lever:
        lever = next(part for part in parts if part.name == 'lever')
        lever.data.materials[0] = K.material('marble_cupboards_lever_satin', (.87, .85, .80), .46, .16)
    joints['lever'] = {**joints['lever'], 'limits': [radians(least), radians(stop)]}
    return parts, joints
