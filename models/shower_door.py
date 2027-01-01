"""The shower corner of the flat of DROID's ILIAD 5e938e3b recordings (19 July 2023)."""
from math import cos, pi, sin

import numpy as np

from models import kit as K


@K.model
def white_shower(width=.768, end=1.513, bar=.0110, handle=(.678, .1325, .3355), off=.0457, base=-.7065, top=1.12, h=1.55):
    """Shower corner in a white bathroom: a glass door with a round steel handle that goes through it, beside it a fixed pane in a steel channel at the wall, a steel rail above both, the shower's
    white walls behind. There is no glass here: door and pane are pale and solid.
    The origin is on the door's hinge line, z = 0 is what the arm stands on; x runs to the door's free edge, y out of the shower, to the arm. The door opens towards y by turning about z.
    width: hinge to free edge; end: hinge to the wall; bar: radius of the handle; handle: its x, lower and upper arm; off: how far its bars stand from the middle of the door."""
    glass, edge = K.material('corner_glass', (.80, .825, .815), .10), K.material('corner_glass_edge', (.30, .40, .37), .2)
    steel, wall = K.material('corner_brushed', (.62, .61, .58), .30, .9), K.material('corner_wall', (.80, .785, .74), .9)
    shiny, floor = K.material('corner_wet_wall', (.86, .87, .87), .15), K.material('corner_wood_floor', (.27, .15, .09), .5)
    lo, t = base+.030, .005
    parts = [K.slab('floor', (-1.70, .0701, base-.08), (end+.1, 2.75, base), floor, 1., 0),
             K.box('shower_floor', (-.95, -1.05, base-.08), (end+.1, .0700, base+.004), shiny),
             K.box('wall_side', (end+.0002, -.95, base+.0002), (end+.1, 2.65, h), wall),
             K.box('wall_wet', (-.95, -1.05, base+.0045), (end+.1, -.9502, h), shiny),
             K.box('wall_hinge', (-1.70, -.050, base+.0045), (-.0140, .050, h), wall),
             K.box('wall_wet_2', (-.95, -.9500, base+.0045), (-.85, -.0502, h), shiny),
             K.box('wall_right', (-1.80, -.050, base+.0002), (-1.7002, 2.75, h), wall),
             K.box('wall_back', (-1.7000, 2.6502, base+.0002), (end+.1, 2.75, h), wall),
             K.box('ceiling', (-1.80, -1.05, h+.0002), (end+.1, 2.75, h+.08), K.material('corner_ceiling', (.80, .78, .73), .9)),
             K.box('curb', (-.0138, -.040, base+.0045), (end, .040, lo-.006), shiny, .004, 2)]
    x1 = width+.006
    parts += [K.box('pane', (x1+.0052, -t, lo-.0055), (end-.0202, t, top-.0002), glass, .001, 1),
              K.box('pane_edge', (x1, -t, lo-.0055), (x1+.0050, t, top-.0002), edge, .001, 1),
              K.box('channel', (end-.0200, -.012, lo-.0055), (end-.0002, .012, top-.0002), steel, .002, 2),
              K.box('rail', (-.0138, -.014, top), (end-.0002, .014, top+.030), steel, .003, 2)]
    zb, xb, ya, yb = .328, end-.068, .414, 1.60          # towel bar at the wall
    parts.append(K.sweep('towel_bar', [(xb, ya, zb), (xb, yb, zb)], K.circle(.0125, 28), steel, (0, 0, 1)))
    for i, y in enumerate((ya+.045, yb-.045)):
        parts.append(K.move(K.revolve(f'post_{i}', [(0, 0), (.026, 0), (.026, .006), (.008, .0065), (.008, .056), (0, .056)], steel, 28),
                            (end, y, zb), (0, -90, 0)))
    parts += _towel_chair((1.09, .37), 250, base)
    lamp = K.material('corner_lamp', (1., .97, .92), .5, emit=20.)
    parts += [K.box(f'lamp_{i}', a, b, lamp) for i, (a, b) in enumerate((((.1, .8, h-.03), (.6, 1.3, h)), ((-1.2, 1.7, h-.03), (-.8, 2.1, h))))]
    x, a, b = handle
    sheet = [K.box('door', (.0002, -t, lo), (width-.0049, t, top-.006), glass, .001, 1),
             K.box('door_edge', (width-.0050, -t, lo), (width, t, top-.006), edge, .001, 1)]
    r = .024                                             # of the handle's bends
    halves = []
    for s in (1, -1):                                    # one D on each side, its ends in the door
        q = [(x, s*.0030, b)]+[(x, s*(off-r+r*sin(pi/2*j/8)), b-r*(1-cos(pi/2*j/8))) for j in range(9)]+[(x,
              s*(off-r+r*sin(pi/2*j/8)), a+r*(1-cos(pi/2*j/8))) for j in range(8, -1, -1)]+[(x, s*.0030, a)]
        halves.append(K.sweep(f'handle_{s}', q, K.circle(bar, 28), steel, (1, 0, 0)))
        halves += [K.move(K.revolve(f'disc_{s}_{z:.2f}', [(0, .0030), (.0165, .0030), (.0165, .0095), (.0140, .0115), (.0140, .0145), (0, .0145)], steel, 32),
                          (x, 0, z), (-90*s, 0, 0)) for z in (a, b)]
    door = sheet[0]
    for p in sheet[1:]+halves:
        door = K.join(door, p)
    return K.cut_up(parts)+[door], {'door': dict(joint='hinge', axis=[0., 0., 1.], limits=[0., 1.75], q0=0.)}


def _towel_chair(at, turn, ground):
    """Black office chair with arms, a yellow towel on its seat and a brown one over its back; it stands beside the way."""
    black, net = K.material('corner_chair', (.045, .045, .05), .5), K.material('corner_chair_net', (.06, .06, .065), .85)
    yellow, brown = K.material('corner_towel_yellow', (.68, .52, .27), .95), K.material('corner_towel_brown', (.20, .145, .12), .95)
    parts = [K.box('corner_seat', (-.24, -.24, .430), (.24, .22, .485), net, .022, 4),
             K.box('corner_post', (-.028, -.028, .110), (.028, .028, .4298), black, .008, 2),
             K.box('corner_spine', (-.03, .2302, .400), (.03, .2580, .640), black, .008, 2)]
    for i in range(7):                                   # a back of slats, bent backwards
        z = .600+.042*i
        parts.append(K.box(f'corner_slat_{i}', (-.215, .205+.010*i, z), (.215, .228+.010*i, z+.030), net, .008, 2))
    parts += [K.move(K.box(f'corner_back_{s}', (-.013, -.013, .0), (.013, .013, .306), black, .006, 2), (s*.229, .218, .590), (-13.2, 0, 0)) for s in (-1, 1)]
    for s in (-1, 1):
        parts += [K.box(f'corner_arm_{s}', (s*.285-.016, -.02, .400), (s*.285+.016, .05, .6298), black, .008, 2),
                  K.box(f'corner_pad_{s}', (s*.285-.042, -.13, .630), (s*.285+.042, .13, .660), black, .012, 3),
                  K.box(f'corner_under_{s}', (min(s*.0285, s*.268), .000, .400), (max(s*.0285, s*.268), .04, .4298), black, .006, 2)]
    for k in range(5):
        parts.append(K.move(K.box(f'corner_star_{k}', (.030, -.020, .040), (.300, .020, .085), black, .008, 2), (0, 0, 0), (0, 0, 72*k+17)))
        parts.append(K.move(K.box(f'corner_wheel_{k}', (.262, -.012, .0002), (.312, .012, .0398), black, .008, 2), (0, 0, 0), (0, 0, 72*k+17)))
    def heap(name, mat, rows, n=40, seed=3):
        g = np.random.default_rng(seed)
        w = [g.uniform(-1, 1, 3) for _ in range(3)]
        return K.loft(name, [[(rx*cos(u)*(1+.07*sin(3*u+4*w[0][0]+5*z)+.04*sin(5*u+9*z)),
                               y+ry*sin(u)*(1+.07*sin(4*u+3*z+w[1][1])),
                               z) for u in (2*pi*j/n for j in range(n))] for z, y, rx, ry in rows], mat)
    parts.append(heap('corner_yellow', yellow, K.smooth([(.4855, -.02, .19, .17), (.505, -.02, .235, .20),
            (.545, -.02, .225, .185), (.575, .00, .17, .14), (.592, .01, .09, .07)], 3)))
    parts.append(heap('corner_brown', brown, K.smooth([(.8800, .280, .085, .050), (.891, .280, .100, .060),
            (.926, .278, .095, .058), (.956, .276, .060, .040), (.968, .275, .025, .018)], 3), seed=5))
    parts.append(K.box('corner_brown_hang', (-.10, .160, .640), (.085, .1995, .8795), brown, .015, 4))
    for p in parts:
        K.move(p, (at[0], at[1], ground), (0, 0, turn))
    return parts
