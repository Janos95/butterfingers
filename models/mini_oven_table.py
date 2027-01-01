"""The counter beside the sink (white_sink_room) in the evening: a mini oven with an open door, a red bowl, a white plate and what lies around, measured from both room cameras of TRI+52ca9b6a+2023-10-23-15h-56m-09s."""
from math import cos, sin

import numpy as np

from models import kit as K


@K.model
def white_mini_oven(w=.330, d=.240, h=.198, rack=.0710):
    """White mini oven, its glass door open and lying level. Everything is fixed. The origin is the lower left corner of its front on the counter, x to the right, y goes into it. `rack` is the height of the wire rack's top.
    On top a rolling pin and a red lid."""
    white, frame = K.material('vegetable_oven_white', (.86, .86, .83), .35), K.material('vegetable_oven_frame', (.72, .66, .52), .35)
    dark, wire = K.material('vegetable_oven_inside', (.10, .095, .09), .5, .4), K.material('vegetable_wire', (.55, .55, .54), .25, .85)
    glass, black = K.material('vegetable_oven_glass', (.42, .44, .42), .08), K.material('vegetable_black', (.03, .03, .035), .4)
    wood, red = K.material('vegetable_pin_wood', (.66, .50, .32), .55), K.material('vegetable_bowl_red', (.70, .03, .02), .3)
    x0, x1, z0, z1, f = .0180, .2720, .0300, .1820, .012
    p = [K.box('left', (0, 0, f), (x0-.002, d, h), white, .003, 2),
         K.box('right', (x1+.002, 0, f), (w, d, h), white, .003, 2),
         K.box('roof', (x0-.0018, 0, z1), (x1+.0018, d, h-.0004), white),
         K.box('bottom', (x0-.0018, 0, f), (x1+.0018, d, z0), white),
         K.box('back', (x0-.0018, d-.012, z0+.0002), (x1+.0018, d-.0002, z1-.0002), white)]
    p += [K.box('in_left', (x0-.0018, .004, z0+.0002), (x0, d-.0122, z1-.0002), dark),
          K.box('in_right', (x1, .004, z0+.0002), (x1+.0018, d-.0122, z1-.0002), dark),
          K.box('in_back', (x0+.0002, d-.0140, z0+.0002), (x1-.0002, d-.0122, z1-.0002), dark),
          K.box('in_floor', (x0+.0002, .004, z0+.0002), (x1-.0002, d-.0142, z0+.0022), dark),
          K.box('in_roof', (x0+.0002, .004, z1-.0022), (x1-.0002, d-.0142, z1-.0002), dark)]
    p += [K.box('edge_left', (x0-.0060, -.0030, z0-.004), (x0-.0004, -.0002, z1+.006), frame),
          K.box('edge_right', (x1+.0004, -.0030, z0-.004), (x1+.0060, -.0002, z1+.006), frame),
          K.box('edge_top', (x0-.0002, -.0030, z1+.0006), (x1+.0002, -.0002, z1+.006), frame)]
    for i, (x, y) in enumerate(((.025, .025), (w-.025, .025), (.025, d-.025), (w-.025, d-.025))):
        p.append(K.move(K.revolve(f'foot_{i}', [(0, 0), (.011, 0), (.011, f-.0002), (0, f-.0002)], black, 16), (x, y, 0)))
    # the rack: wires into the oven, two bars across below them, held by ledges
    ys, ye, r = -.0040, d-.018, .0016
    p += [K.box(f'wire_{i}', (x-r, ys, rack-2*r), (x+r, ye, rack), wire) for i, x in enumerate(np.linspace(x0+.010, x1-.010, 13))]
    p += [K.box(f'bar_{i}', (x0+.0006, y-.002, rack-2*r-.0042), (x1-.0006, y+.002, rack-2*r-.0002), wire) for i, y in enumerate((.004, .105, d-.022))]
    p += [K.box('ledge_left', (x0+.0002, .006, rack-.0125), (x0+.006, d-.016, rack-.0078), dark),
          K.box('ledge_right', (x1-.006, .006, rack-.0125), (x1-.0002, d-.016, rack-.0078), dark)]
    # the open door
    a, b, c, e, u, v = x0+.002, x1-.002, -.1700, -.0040, .0100, .0220
    p += [K.box('door_left', (a, c, u), (a+.016, e, v), frame, .002, 1),
          K.box('door_right', (b-.016, c, u), (b, e, v), frame, .002, 1),
          K.box('door_far', (a+.0162, c, u), (b-.0162, c+.018, v), frame, .002, 1),
          K.box('door_near', (a+.0162, e-.014, u), (b-.0162, e, v), frame, .002, 1),
          K.box('door_glass', (a+.0162, c+.0182, u+.003), (b-.0162, e-.0142, v-.003), glass),
          K.box('door_leg', (a+.09, c+.004, .0002), (b-.09, c+.014, u-.0002), black)]
    for i, z in enumerate((.158, .108, .058)):
        p.append(K.move(K.revolve(f'knob_{i}', [(0, 0), (.0145, 0), (.0130, .0140), (.0120, .0155), (0, .0155)], white, 28),
                        (x1+.030, -.0003, z), (90, 0, 0)))
        p.append(K.box(f'mark_{i}', (x1+.0290, -.0172, z), (x1+.0310, -.0160, z+.011), black))
    pin = K.revolve('pin', [(0, -.172), (.010, -.170), (.0125, -.155), (.010, -.132), (.0085, -.126), (.0250, -.1255),
                            (.0262, -.120), (.0262, .120), (.0250, .1255), (.0085, .126), (.010, .132), (.0125, .155),
                            (.010, .170), (0, .172)], wood, 32)
    p += [K.move(pin, (w/2+.010, .070, h+.0264), (0, 90, 4)),
          K.move(K.revolve('lid', [(0, 0), (.050, 0), (.054, .004), (.054, .024), (.050, .028), (0, .028)], red, 40), (w/2-.005, .170, h+.0002))]
    return p


@K.model
def mini_red_bowl(r=.0850, h=.0472):
    """Red melamine bowl, round below, whose rim flares out at 33 degrees from a neck; measured from the wrist camera, which looks at it from the side. z = 0 is its underside."""
    red = K.material('vegetable_bowl_red', (.70, .03, .02), .3)
    m = K.revolve('bowl', [(0, .0012), (.036, .0012), (.037, 0), (.044, 0), (.0492, .0036), (.0540, .0105), (.0588, .0210),
                           (.0628, h-.0142), (r-.0006, h-.0024), (r, h-.0010), (r-.0010, h), (.0613, h-.0115),
                           (.0590, h-.0140), (.0560, .0212), (.0514, .0116), (.0470, .0058),
                           (.0420, .0032), (0, .0032)], red, 72)
    return [m]


@K.model
def mini_white_plate(r=.1060, h=.0170):
    """White china plate with a broad rim; z = 0 is its underside."""
    return [K.revolve('plate', [(0, .0012), (.054, .0012), (.055, 0), (.060, 0), (.0660, .0030), (.0720, .0062),
                                (r-.0015, h-.0030), (r, h-.0014), (r-.0012, h), (.0720, .0098), (.0650, .0064),
                                (.0590, .0042), (0, .0042)], K.material('vegetable_china', (.93, .92, .88), .10), 80)]


@K.model
def evening_things():
    """What lies on the counter of white_sink_room in the evening, all fixed: a carton of sugar, green bags, a clock on a black tray, a black spoon, two water bottles, a black mocha pot, tongs, a white board with a black stand, two turners, two cream bowls.
    Same origin as white_sink_room."""
    from models.kitchen_island import bar
    M = lambda n, rgb, r=.4, m=0.: K.material(n, rgb, r, m)
    white, black = M('vegetable_plastic_white', (.88, .88, .85), .35), M('vegetable_black', (.03, .03, .035), .4)
    green, steel = M('vegetable_bag_green', (.05, .55, .22), .45), M('rolltop_steel', (.62, .61, .58), .20, .9)
    cream, pink = M('vegetable_cream', (.74, .71, .60), .35), M('vegetable_pink', (.72, .08, .26), .5)
    clear, blue = M('vegetable_water', (.74, .77, .78), .10), M('vegetable_label', (.10, .30, .62), .4)
    dial, orange = M('vegetable_dial', (.80, .76, .60), .4), M('vegetable_orange', (.80, .20, .03), .4)
    grey = M('vegetable_turner', (.14, .14, .15), .45)
    p = []
    at = lambda ob, x, y, z=.0002, turn=0: p.append(K.move(ob, (x, y, z), (0, 0, turn)))
    box = K.box('sugar', (-.048, -.020, 0), (.048, .020, .152), white, .001, 1)
    at(box, -.340, -.408, turn=117-180)
    for i, (a, b, c, e) in enumerate(((-.044, .104, .044, .120), (-.026, .062, .026, .080), (-.032, .038, .030, .060), (-.024, .010, .024, .036))):
        at(K.box(f'print_{i}', (a, .0202, b), (c, .0208, e), M('vegetable_print', (.12, .10, .22), .5) if i == 0 else pink), -.340, -.408, turn=117-180)
    for i, (x, y, z, t, a, b) in enumerate(((-.410, -.372, .0002, 20, .042, .026), (-.440, -.395, .0110, -25, .048, .024),
            (-.520, -.415, .0002, 60, .050, .030))):
        at(K.loft(f'bag_{i}', [[(q*a, s*b, z_) for q, s in ((-1, -.8), (-.3, -1), (.6, -.9), (1, -.2), (.8, .9), (-.2, .7),
                                 (-1, 1))] for z_, a, b in ((0, a, b), (.006, a*1.04, b*.95), (.0095, a*.7,
                                 b*.6))], green), x, y, z, t)
    tray = K.box('tray', (-.105, -.052, 0), (.105, .045, .012), black, .003, 2)
    at(tray, -.660, -.586, turn=-4)
    body = K.loft('clock', [[(x*s, y, z) for x, z in ((-.056, .0), (.056, .0), (.066, .020), (.080, .120), (.074, .142),
                              (.050, .152), (-.050, .152), (-.074, .142), (-.080, .120),
                              (-.066, .020))] for y, s in ((-.040, .88), (-.030, 1), (.034, 1), (.040, .97))], black)
    at(body, -.640, -.590, .0125, -8)
    at(K.revolve('dial', [(0, 0), (.060, 0), (.060, .003), (0, .004)], dial, 48), 0, 0, 0)
    p[-1] = K.move(p[-1], (-.640+.0406*sin(np.radians(8)), -.590+.0406*cos(np.radians(8)), .0925), (-90, 0, -8))
    for i, (dx, dz) in enumerate(((.010, .030), (-.022, -.010))):
        at(K.sweep(f'hand_{i}', [(0, .0452, .080), (dx, .0452, .080+dz)], K.circle(.0018, 6), black, (0, 1, 0)), -.640, -.590, .0125, -8)
    for i, x in enumerate((-.040, 0, .040)):
        at(K.sweep(f'top_{i}', K.smooth([(x-.012, 0, .150), (x-.010, 0, .172), (x+.004, 0, .186), (x+.014, 0, .180)], 3),
                   K.circle(.005, 8), black, (0, 1, 0)), -.640, -.590, .0125, -8)
    at(K.sweep('clock_ear',
               K.smooth([(-.070, 0, .118), (-.100, 0, .118), (-.112, 0, .085), (-.098, 0, .050), (-.064, 0, .046)], 4),
               K.circle(.005, 8), black, (0, 1, 0)), -.640, -.590, .0125, -8)
    at(bar('spoon',
           [(0, 0, .0035), (.012, 0, .0040), (.045, 0, .0050), (.075, 0, .0050), (.095, 0, .0065), (.160, 0, .0100), (.290, 0, .0110)],
           [(.010, .002), (.026, .003), (.033, .004), (.022, .004), (.007, .004), (.005, .004), (.009, .004)], black, 2.4,
           4), -.785, -.575, turn=160)
    prof = [(0, 0), (.027, 0), (.0305, .004), (.0305, .050), (.0290, .062), (.0300, .072), (.0300, .128), (.0270, .148),
            (.0130, .184), (.0130, .190), (0, .190)]
    for i, (x, y) in enumerate(((-.712, -.280), (-.778, -.272))):
        b = K.revolve(f'bottle_{i}', prof, clear, 40)
        at(b, x, y)
        at(K.revolve(f'label_{i}', [(.0304, .082), (.0310, .082), (.0310, .124), (.0304, .124)], blue, 40), x, y)
        at(K.revolve(f'cap_{i}', [(0, .1902), (.0150, .1902), (.0150, .205), (0, .205)], white, 24), x, y)
    pot = K.revolve('mocha',
                    [(0, 0), (.036, 0), (.038, .003), (.036, .030), (.0285, .052), (.029, .056), (.040, .100), (.0385, .100), (.026, .058), (0, .056)],
                    black, 40)
    at(pot, -.785, -.160)
    at(K.box('pot_lug', (.034, -.007, .004), (.056, .007, .010), black), -.785, -.160, turn=130)
    for i, (x0, y0, x1, y1, w) in enumerate(((-.600, -.050, -.735, -.195, .005), (-.612, -.040, -.700, -.225, .005),
            (-.590, -.052, -.545, -.200, .003), (-.640, -.060, -.850, -.075, .0025))):
        q = [(0, 0, w+.0002+.0062*i), (.5*np.hypot(x1-x0, y1-y0), .012 if i < 2 else 0, w+.0002+.0062*i), (np.hypot(x1-x0, y1-y0), 0, w+.0002+.0062*i)]
        at(K.sweep(f'tong_{i}', K.smooth(q, 4), K.circle(w*.6, 8), steel, (0, 0, 1)), x0, y0, 0, float(np.degrees(np.arctan2(y1-y0, x1-x0))))
    board = K.box('board', (0, 0, 0), (.300, .190, .010), white, .002, 1)
    at(board, -.988, -.265, turn=140-90+90)
    stand = K.box('stand', (-.065, -.026, 0), (.065, .026, .014), black, .003, 2)
    at(stand, -1.082, -.168, .0104, 146)
    for i, x in enumerate((-.040, .040)):
        at(K.box(f'block_{i}', (x-.019, -.018, .0142), (x+.019, .018, .052), black, .003, 2), -1.082, -.168, .0104, 146)
    at(bar('turner',
           [(0, 0, .0035), (.012, 0, .0035), (.070, 0, .0035), (.095, 0, .0060), (.130, 0, .0180), (.200, 0, .0660), (.300, 0, .0720)],
           [(.028, .0016), (.036, .0018), (.040, .0018), (.020, .003), (.007, .004), (.010, .006), (.012, .007)], grey, 2.6,
           4), -.985, -.500, turn=107)
    at(bar('server', [(0, 0, .004), (.012, 0, .0035), (.060, 0, .0030), (.080, 0, .0055), (.110, 0, .0070)],
           [(.022, .0015), (.030, .0016), (.030, .0016), (.008, .0025), (.0035, .0025)], cream, 2.6,
           4), -1.125, -.300, turn=112)
    at(bar('server_grip', [(0, 0, .0085), (.012, 0, .0085), (.080, 0, .0085), (.100, 0, .0085)],
           [(.006, .005), (.010, .008), (.011, .008), (.006, .005)], orange, 2.6, 4), -1.168, -.192, turn=118)
    for i, (x, y, r, h) in enumerate(((-1.150, -.372, .064, .062), (-1.245, -.510, .078, .068))):
        at(K.revolve(f'cream_{i}',
                     [(0, 0), (r*.50, 0), (r*.80, h*.34), (r, h-.001), (r-.0015, h), (r-.004, h-.0005), (r*.76, h*.38), (r*.47, .005), (0, .005)],
                     cream, 48), x, y)
    for i, x in enumerate((-1.077, -1.205)):
        at(K.box(f'plate_{i}', (x-.036, -.6498, .066), (x+.036, -.6440, .184), white, .001, 1), 0, 0, 0)
        at(K.box(f'socket_{i}', (x-.015, -.6438, .092), (x+.015, -.6420, .158), cream), 0, 0, 0)
    return p
