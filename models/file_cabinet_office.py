"""DROID: GuptaLab's office with the filing cabinets (May 2023). Measured in the two room cameras and the wrist's."""
from math import cos, pi, sin

import numpy as np

from models import kit as K
from models.kitchen_robot_stand import _strips
from models.room import lamps


def _strap(name, y0, y1, z, out, mat, high=.011, thick=.003, r=.010, step=.005):
    """Pull of bent flat steel in front of a face at x = 0: two legs of length `out`, bar between them. A ring of points every 5 mm, for the engine feels points only."""
    x = -out+thick/2
    a = [(0., y0), (x+r, y0)]+[(x+r-r*sin(t), y0+r-r*cos(t)) for t in np.linspace(.3, pi/2, 5)]
    b = [(p, y1-(q-y0)) for p, q in a[::-1]]
    n = round((b[0][1]-a[-1][1])/step)
    way = a+[(x, a[-1][1]+(b[0][1]-a[-1][1])*i/n) for i in range(1, n)]+b
    s = K.rounded_rect((-high/2, -thick/2), (high/2, thick/2), .0013, 2)
    return K.sweep(name, [(p, q, z) for p, q in way], s, mat, (0, 0, 1))


@K.model
def file_cabinet(moving=True, wide=.3865, deep=.70, high=.787):
    """Beige steel filing cabinet with two drawers, flat bent pulls, a label frame and a knob on each. The origin is the lower left corner of its front (seen from there), x runs into it, y to its left.
    The lower drawer moves; the upper is shut."""
    beige, light = K.material('cabinet_beige', (.61, .59, .475), .42, .15), K.material('cabinet_beige_edge', (.80, .78, .66), .35, .1)
    dark, chrome = K.material('cabinet_inside', (.10, .10, .095), .7), K.material('cabinet_chrome', (.80, .80, .82), .22, .85)
    paper, ink = K.material('cabinet_paper', (.72, .84, .86), .8), K.material('cabinet_ink', (.12, .14, .20), .8)
    w, t = wide, .015
    p = [K.box('side_l', (.002, -t, .0), (deep, 0, high-.024), beige, .002, 1), K.box('side_r', (.002, -w, 0), (deep, -w+t, high-.024), beige, .002, 1),
         K.box('back', (deep-.012, -w+t+.0004, .0), (deep-.0004, -t-.0004, high-.0244), beige),
         K.box('cap', (-.003, -w-.001, high-.0236), (deep+.001, .001, high), beige, .003, 2),
         K.box('foot', (-.002, -w, .0), (.0016, 0, .037), beige, .001, 1),
         K.box('foot_edge', (-.0021, -w+.0002, .0373), (.0016, -.0002, .0395), light, .0008, 1),
         K.box('plinth', (.0008, -w+t+.0004, .0398), (.0159, -t-.0004, .1150), beige, .001, 1),
         K.box('plinth_edge', (-.0004, -w+t+.0004, .1153), (.0159, -t-.0004, .1212), light, .0015, 2),
         K.box('floor', (.0164, -w+t+.0004, .10), (deep-.0125, -t-.0004, .1215), dark),
         K.box('bar', (.004, -w+t+.0004, .4365), (.030, -t-.0004, .4435), beige),
         K.box('shelf', (.0304, -w+t+.0004, .4375), (deep-.0125, -t-.0004, .4425), dark),
         K.box('tag', (-.0042, -w/2-.060, high-.019), (-.0032, -w/2+.075, high-.005), paper)]

    def front(tag, z0, z1, label, pull):
        o = [K.box(f'{tag}_front', (0, -w+t+.002, z0), (.018, -t-.002, z1), beige, .0025, 2)]
        y0, y1 = -.149, -.237
        for i, (a, b) in enumerate((((y1, label-.0075), (y0, label)), ((y1, label-.061), (y0, label-.0535)))):
            o.append(K.box(f'{tag}_frame_{i}', (-.004, a[0], a[1]), (.0005, b[0], b[1]), chrome, .001, 1))
        for i, y in enumerate((y1, y0-.004)):
            o.append(K.box(f'{tag}_post_{i}', (-.003, y, label-.054), (.0005, y+.004, label-.007), chrome))
        o.append(_strap(f'{tag}_pull', -.244, -.142, pull, .044, chrome))
        o.append(K.move(K.revolve(f'{tag}_knob', [(0, -.001), (.004, -.001), (.004, .008), (.0075, .009), (.0075, .016), (0, .017)], chrome, 24),
                        (0, -.124, pull+.002), (0, -90, 0)))
        return o
    p += front('up', .4450, .7615, .6935, .5375)
    p += [K.box('card', (-.0052, -.231, .622), (-.0042, -.156, .688), paper)]
    p += [K.box(f'line_{i}', (-.0056, -.222+.006*(i % 2), .672-.014*i), (-.0053, -.166, .6745-.014*i), ink) for i in range(4)]
    d = front('low', .1245, .4345, .3680, .2235)
    a, b, back = -w+t+.012, -t-.012, .62                     # the drawer's box
    beige2 = beige
    d += [K.box('d_floor', (.0175, a, .1445), (back, b, .1505), dark),
          K.box('d_left', (.0175, b-.004, .150), (back, b, .300), beige2),
          K.box('d_right', (.0175, a, .150), (back, a+.004, .300), beige2),
          K.box('d_back', (back-.005, a+.001, .150), (back, b-.001, .36), beige2),
          K.box('d_rod_l', (.0175, b-.004, .392), (back, b, .404), chrome),
          K.box('d_rod_r', (.0175, a, .392), (back, a+.004, .404), chrome),
          K.box('d_stay_l', (back-.005, b-.03, .355), (back, b-.0005, .395), beige2),
          K.box('d_stay_r', (back-.005, a+.0005, .355), (back, a+.03, .395), beige2),
          K.box('d_rail_l', (.03, b-.002, .185), (back, b+.007, .205), chrome), K.box('d_rail_r', (.03, a-.007, .185), (back, a+.002, .205), chrome)]
    # what lies in it, fixed: an orange coil of webbing, a black tripod, papers in a plastic pocket
    orange, black = K.material('cabinet_webbing', (.86, .20, .05), .6), K.material('cabinet_black', (.05, .05, .055), .4)
    film, card = K.material('cabinet_film', (.60, .61, .60), .25), K.material('cabinet_card', (.62, .46, .24), .7)
    d += [K.move(K.revolve('coil', [(0, 0), (.055, 0), (.062, .012), (.062, .060), (.050, .070), (0, .066)], orange, 40), (.24, -.27, .1495)),
          K.move(K.revolve('coil_core', [(0, 0), (.026, 0), (.026, .010), (0, .010)], black, 32), (.24, -.27, .2135)),
          K.move(K.box('leg_a', (-.010, -.010, 0), (.010, .010, .21), black, .002, 1), (.10, -.30, .149), (4, 6, 0)),
          K.move(K.box('leg_b', (-.010, -.010, 0), (.010, .010, .19), black, .002, 1), (.125, -.24, .149), (-8, 3, 0)),
          K.box('carton', (.04, -.21, .149), (.16, -.08, .20), card, .002, 1),
          K.box('pocket', (.05, -.075, .149), (.42, -.045, .36), film, .004, 1),
          K.box('case', (.34, -.33, .149), (.56, -.10, .23), black, .004, 1)]
    o = d[0]
    for x in d[1:]:
        o = K.join(o, x)
    o.name = 'drawer'
    return K.cut_up(p)+[o], {'drawer': dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .52], q0=0.)}


@K.model
def file_office(top=.1298, floor=-.77):
    """The office around it, in the arm's frame: wooden counter on white cupboards, steel sink bench beside it, wall cupboards, whiteboard, a desk and a yellow door on the left, windows with blinds on the right."""
    wood = K.material('cabinet_wood', rough=.42, image=_strips(K.TEX/'cabinet_wood.jpg', [.86, .73, .47], [.77, .62, .36], 5, 1, 21, 1.1))
    white, grey = K.material('cabinet_white', (.80, .80, .81), .45), K.material('cabinet_edge', (.70, .70, .74), .4)
    wall = K.material('cabinet_wall', (.56, .57, .56), .85)
    carpet, oak = K.material('cabinet_carpet', (.30, .31, .31), .95), K.material('cabinet_oak', (.62, .40, .13), .5)
    dark = K.material('cabinet_dark', (.07, .07, .08), .6)
    steel, sink = K.material('cabinet_steel', (.16, .16, .165), .35, .5), K.material('cabinet_sink', (.60, .57, .54), .3, .7)
    chrome = K.material('cabinet_chrome', (.80, .80, .82), .22, .85)
    board, sky = K.material('cabinet_board', (.66, .69, .68), .35), K.material('cabinet_sky', (.62, .74, .95), .3, emit=2.)
    blind, lid = K.material('cabinet_blind', (.34, .40, .55), .7), K.material('cabinet_ceiling', (.70, .71, .70), .9)
    red = K.material('cabinet_red', (.80, .07, .04), .5)
    yaw, z = -1.46, top                                      # the counter's front edge runs from (.673, .439) to (.703, -.737)

    def turn(parts):
        return [K.move(o, (.673, .439, 0), (0, 0, -yaw)) for o in parts]
    p = turn([K.slab('counter', (0, -1.176, z-.030), (.725, 0, z), wood, .8, .002, 1),
              K.box('counter_edge', (-.003, -1.177, z-.0305), (-.0003, .001, z-.0008), grey),
              K.box('under', (.015, -1.170, floor+.09), (.72, -.006, z-.0304), white, .002, 1),
              K.box('kick', (.07, -1.165, floor+.001), (.70, -.01, floor+.0896), dark)]
             + [K.box(f'door_{i}', (.0015, a, b), (.0146, c,
                                    d), white, .002, 1) for i, (a, b, c, d) in enumerate(((-.500, z-.145, -.008, z-.036),
                                    (-.500, floor+.10, -.008, z-.149), (-.835, floor+.10, -.504, z-.036),
                                    (-1.168, floor+.10, -.839, z-.036)))]
             + [K.sweep('pull_a',
                        [(-.0005, -.30, z-.088), (-.028, -.30, z-.088), (-.028, -.20, z-.088), (-.0005, -.20, z-.088)],
                        K.circle(.005, 10), chrome, (0, 0, 1)),
                K.sweep('pull_b',
                        [(-.0005, -.46, z-.30), (-.028, -.46, z-.30), (-.028, -.46, z-.20), (-.0005, -.46, z-.20)],
                        K.circle(.005, 10), chrome, (0, 1, 0))])
    # sink bench on the right: dark steel top with a basin
    s = z-.035
    p += [K.box('bench_front', (.80, -2.10, s-.045), (.90, -.752, s), steel, .003, 1),
          K.box('bench_back', (1.32, -2.10, s-.045), (1.52, -.752, s), steel, .003, 1),
          K.box('bench_side', (.9004, -.86, s-.045), (1.3196, -.752, s), steel, .003, 1),
          K.box('bench_far', (.9004, -2.10, s-.045), (1.3196, -1.45, s), steel, .003, 1),
          K.box('basin_floor', (.9004, -1.4496, s-.20), (1.3196, -.8604, s-.18), sink),
          K.box('basin_a', (.9004, -1.4496, s-.1798), (.910, -.8604, s-.001), sink),
          K.box('basin_b', (1.310, -1.4496, s-.1798), (1.3196, -.8604, s-.001), sink),
          K.box('basin_c', (.9104, -.870, s-.1798), (1.3096, -.8604, s-.001), sink),
          K.box('basin_d', (.9104, -1.4496, s-.1798), (1.3096, -1.440, s-.001), sink),
          K.box('bench_box', (.84, -2.08, floor+.001), (1.50, -1.47, s-.0454), dark),
          K.box('carton', (1.36, -1.24, s+.0004), (1.50, -1.00, s+.05), white, .002, 1),
          K.box('carton_red', (1.352, -1.242, s+.0004), (1.3596, -.998, s+.035), red)]
    # cart with a wooden top far on the right
    p += [K.slab('cart_top', (.62, -1.86, .010), (1.02, -1.40, .045), wood, .8, .002),
          K.box('cart', (.65, -1.84, floor+.05), (1.00, -1.42, .0096), white, .002, 1),
          K.box('cart_box', (.80, -1.62, .0454), (.93, -1.48, .10), red, .004, 1)]
    # walls, wall cupboards, whiteboard
    X0, X1, Y0, Y1, H = -2.3, 1.80, -3.1, 2.45, 1.95
    p += [K.box('floor', (X0-.1, Y0-.1, floor-.08), (X1+.1, Y1+.1, floor), carpet),
          K.box('wall_far', (X1, Y0, floor), (X1+.1, Y1, H), wall),
          K.box('wall_near', (X0-.1, Y0, floor), (X0, Y1, H), wall),
          K.box('wall_left', (X0, Y1, floor), (X1, Y1+.1, H), wall),
          K.box('wall_right', (X0, Y0-.1, floor), (X1, Y0, H), wall),
          K.box('ceiling', (X0-.1, Y0-.1, H), (X1+.1, Y1+.1, H+.08), lid),
          K.box('ledge', (1.42, -.752, z-.09), (1.7996, .46, z-.03), wall)]
    p += [K.box('cup_l', (1.46, -.390, .60), (1.7996, 0., 1.42), white, .003, 1), K.box('cup_m', (1.46, -1.00, .60), (1.7996, -.394, 1.42), white, .003, 1)]
    p += [K.box('board', (1.785, .62, .16), (1.7996, 2.0, 1.44), board), *[K.box(f'frame_{i}', a, b, oak, .002, 1) for i, (a, b) in enumerate((((1.775,
            .583, .12), (1.7996, .6196, 1.48)), ((1.775, 2.0004, .12), (1.7996, 2.037, 1.48)), ((1.775, .62,
            1.4404), (1.7996, 2.0, 1.48)), ((1.775, .62, .12), (1.7996, 2.0, .1596))))]]
    p += [K.box('door_leaf', (.35, Y1-.03, floor+.005), (1.30, Y1-.0004, 1.25), K.material('cabinet_door', (.80, .52,
            .10), .5)), *[K.box(f'door_frame_{i}', a, b, dark) for i, (a, b) in enumerate((((.28, Y1-.04, floor+.001), (.3496, Y1-.0004, 1.32)),
            ((1.3004, Y1-.04, floor+.001), (1.37, Y1-.0004, 1.32)), ((.35, Y1-.04, 1.2504), (1.30, Y1-.0004, 1.32))))]]
    p += [K.box('desk', (.95, .95, -.075), (1.78, 2.40, -.045), white, .004, 1), *[K.box(f'desk_leg_{i}',
                         (x, y, floor+.001), (x+.05, y+.05, -.0754),
                         white) for i, (x, y) in enumerate(((1.0, 1.0), (1.0, 2.3), (1.70, 1.0), (1.70, 2.3)))],
          K.box('pc', (1.25, .97, -.0446), (1.60, 1.13, .28), dark, .004, 1),
          K.box('keys', (1.05, 1.45, -.0446), (1.25, 1.85, -.022), dark, .003, 1),
          K.box('drill', (1.40, 1.55, -.0446), (1.55, 1.70, .06), red, .008, 1)]
    # windows with blinds on the right, chairs in front
    p += [K.box('window', (-.2, Y0+.0004, .25), (1.70, Y0+.012, 1.70), sky)]+[K.box(f'slat_{i}',
                (-.2, Y0+.0124, .25+.085*i), (1.70, Y0+.016, .305+.085*i), blind) for i in range(17)]
    for i, (x, y) in enumerate(((-.05, -2.25), (1.1, -2.45), (-.6, 1.9))):
        p += [K.box(f'seat_{i}', (x-.24, y-.24, -.32), (x+.24, y+.24, -.25), dark, .03, 2),
              K.box(f'rest_{i}', (x-.22, y-.29, -.18), (x+.22, y-.245, .28), dark, .015, 2),
              K.box(f'post_{i}', (x-.03, y-.03, floor+.08), (x+.03, y+.03, -.3204), dark),
              K.box(f'star_{i}a', (x-.30, y-.025, floor+.03), (x+.30, y+.025, floor+.0796), dark, .004, 1),
              K.box(f'star_{i}b', (x-.025, y+.0254, floor+.03), (x+.025, y+.30, floor+.0796), dark, .004, 1),
              K.box(f'star_{i}c', (x-.025, y-.30, floor+.03), (x+.025, y-.0254, floor+.0796), dark, .004, 1)]
    return K.cut_up(p+lamps(((.2, .3), (.2, -1.5), (-1.3, -.4)), H))
