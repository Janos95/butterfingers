"""A white desk before a bright curtain, DROID's TRI recordings of 30 January 2024: a small oven with its door open, a kitchen roll, bottles, paper napkins.

Frame of the room: z = 0 is the table top, the origin its corner at the left wall on the arm's side, x along that edge to the window, the table towards -y. Both room cameras saw the table's edges, the oven and the
wall's rail at the same places within 1 to 3 cm; the left wall stands at 48 degrees to the table (a bay window)."""
from math import sin

import numpy as np

from models import kit as K
from models.lab_tableware import Heap

WIDE, LONG, GROUND = .820, 1.205, -.755


@K.model
def white_bay_room(day=14., light=1.2):
    """Room and white desk in one."""
    g, h = GROUND, 1.60
    paint, white = K.material('bay_paint', (.42, .43, .42), .9), K.material('bay_white', (.56, .57, .56), .5)
    top = K.material('bay_desk', (.82, .83, .83), .35)
    black, dark = K.material('bay_black', (.035, .035, .04), .5), K.material('bay_sofa', (.16, .16, .17), .95)
    carpet, red = K.material('bay_carpet', (.20, .185, .17), .97), K.material('bay_cushion', (.22, .05, .04), .9)
    sun, veil = K.material('bay_day', (.95, .97, 1.), .6, emit=day), K.material('bay_veil', (.90, .92, .94), .9, emit=day*.45)
    x0, y0, y1 = -3.2, -4.2, 3.6
    parts = [K.box('floor', (x0-.1, y0-.1, g-.05), (2.2, y1+.1, g), carpet),
             K.box('ceiling', (x0-.1, y0-.1, h), (2.2, y1+.1, h+.05), white),
             K.box('lamp', (-2.6, -1.6, h-.012), (-1.4, .2, h-.0004), K.material('bay_lamp', (1., .98, .95), .5, emit=light*4))]
    # The desk: rounded corners, a frame of two black feet.
    parts += [K.extrude('desk', K.rounded_rect((0, -LONG), (WIDE, 0), .065, 8), -.025, 0, top, .003, 2)]
    for i, y in enumerate((-.22, -LONG+.22)):
        parts += [K.box(f'column_{i}', (.35, y-.035, g+.0452), (.43, y+.035, -.0602), black, .003, 1),
                  K.box(f'foot_{i}', (.06, y-.035, g+.0002), (.72, y+.035, g+.045), black, .004, 1),
                  K.box(f'arm_{i}', (.08, y-.03, -.060), (.70, y+.03, -.0254), black, .002, 1)]
    # Left wall with wainscot and rail, from the window corner away from the desk.
    a = 131.8
    wall = [K.box('wall_left', (0, -.10, .1402), (4.6, 0, h-.0002), paint),
            K.box('panel_left', (0, -.10, g+.0002), (4.6, 0, .140), white),
            K.box('rail_left', (0, .0002, .142), (4.6, .022, .172), white, .006, 2),
            K.box('skirt', (0, .0002, g+.0002), (4.6, .014, g+.11), white, .003, 1),
            K.box('socket', (1.32, .0002, -.40), (1.39, .006, -.285), K.material('bay_socket', (.55, .53, .47), .5), .002, 1)]
    wall += [K.box(f'groove_{i}', (x-.0015, .0001, g+.12), (x+.0015, .0009, .135),
                   K.material('bay_groove', (.52, .53, .52), .7)) for i, x in enumerate(np.arange(.05, 4.5, .09))]
    parts += [K.move(p, (.930, .040, 0), (0, 0, a)) for p in wall]
    # Window wall: casing, bright panes, a white veil in folds before them, a sill.
    parts += [K.box('under_window', (.905, -2.40, g+.0002), (1.02, .035, -.0402), white),
              K.box('sill', (.870, -2.30, -.040), (1.02, .035, -.012), white, .003, 1),
              K.box('casing', (.935, -.085, -.0118), (1.02, .035, h-.0002), white, .003, 1),
              K.box('wall_right', (.935, y0, g+.0002), (1.02, -2.4004, h-.0002), paint),
              K.box('casing_right', (.935, -2.40, -.0118), (1.02, -2.28, h-.0002), white, .003, 1),
              K.box('over', (.935, -2.2798, 1.45), (1.02, -.0852, h-.0002), white)]
    parts += [K.box(f'pane_{i}', (.985, y-.35, .02), (.995, y+.35, 1.44), sun) for i, y in enumerate((-.45, -1.18, -1.91))]
    ys = np.linspace(-.10, -2.26, 150)
    front = [(.930+.012*sin(41*y)+.006*sin(97*y+1), y) for y in ys]
    parts += [K.extrude('veil', front+[(x+.0025, y) for x, y in front[::-1]], -.0110, 1.44, veil)]
    parts += [K.box('wall_far', (x0, y0-.1, g+.0002), (2.2, y0, h-.0002), paint), K.box('wall_behind', (x0-.1, y0, g+.0002), (x0, y1, h-.0002), paint)]
    # A dark sofa and a lamp's black pole on the right.
    parts += [K.box('sofa', (-.02, -3.2, g+.03), (.86, -1.62, -.38), dark, .05, 3),
              K.box('sofa_back', (.60, -3.2, -.3798), (.88, -1.62, -.02), dark, .06, 3),
              K.box('cushion', (.40, -2.6, -.3796), (.58, -2.0, -.06), red, .05, 3),
              K.revolve('pole', [(0, g+.0004), (.012, g+.0004), (.012, .85), (0, .85)], black, 16)]
    K.move(parts[-1], (.66, -1.52, 0))
    return parts


@K.model
def small_oven(wide=.344, deep=.205, high=.203):
    """Black toaster oven with its glass door open flat before it, two white-ringed knobs on the right. Origin on the table under the middle of its front, which looks along -x."""
    black, rim = K.material('oven_black_counter', (.030, .031, .033), .42), K.material('oven_edge_counter', (.075, .076, .08), .35)
    glass, wire = K.material('oven_glass_counter', (.42, .43, .42), .12), K.material('oven_wire_counter', (.45, .45, .44), .3, .8)
    grey = K.material('oven_ring_counter', (.72, .72, .72), .35)
    w, t, foot, panel = wide/2, .012, .018, .080               # the panel with the knobs is at -y: right for who looks at it
    parts = [K.box(f'foot_{i}', (x-.012, y-.012, 0), (x+.012, y+.012, foot-.0002),
                   black) for i, (x, y) in enumerate(((.03, w-.03), (.03, -w+.03), (deep-.03, w-.03), (deep-.03, -w+.03)))]
    parts += [K.box('bottom', (0, -w, foot), (deep, w, foot+t), black, .002, 1),
              K.box('top', (0, -w, high-t), (deep, w, high), black, .004, 2),
              K.box('left', (0, w-t, foot+t+.0002), (deep, w, high-t-.0002), black),
              K.box('right', (0, -w, foot+t+.0002), (deep, -w+panel, high-t-.0002), black),
              K.box('back', (deep-t, -w+panel+.0002, foot+t+.0002), (deep, w-t-.0002, high-t-.0002), rim)]
    a, b = -w+panel+.0004, w-t-.0004
    parts += [K.box(f'bar_{i}', (.012, a+.002, foot+.075+.0), (.016, b-.002, foot+.079),
                    wire) for i in range(1)]+[K.box(f'wire_{i}', (.0162, y-.001, foot+.0755),
                    (deep-t-.002, y+.001, foot+.0775), wire) for i, y in enumerate(np.linspace(a+.012, b-.012, 13))]
    z = foot+.004
    parts += [K.box('door_l', (-.172, b-.022, z), (-.004, b, z+.012), rim, .002, 1),
              K.box('door_r', (-.172, a, z), (-.004, a+.022, z+.012), rim, .002, 1),
              K.box('door_f', (-.172, a+.0222, z), (-.146, b-.0222, z+.012), rim, .002, 1),
              K.box('door_b', (-.026, a+.0222, z), (-.004, b-.0222, z+.012), rim, .002, 1),
              K.box('door_glass', (-.1458, a+.0222, z+.003), (-.0262, b-.0222, z+.008), glass)]
    for i, q in enumerate((.062, .147)):
        parts += [K.move(K.revolve(f'knob_{i}', [(0, 0), (.0195, 0), (.0195, .012), (.0165, .016), (.0165, .017)]+[(0, .017)], grey, 32),
                         (-.0002, -w+panel/2, q),
                         (0, -90, 0)), K.move(K.revolve(f'dial_{i}', [(0, .0172), (.0150, .0172), (.0145, .021), (0, .021)], black, 32),
                         (-.0002, -w+panel/2, q), (0, -90, 0))]
    return parts


@K.model
def black_paper_roll(r=.0640, height=.279):
    """Kitchen roll on a stand of black wire."""
    paper, wire = K.material('kitchen_paper', (.90, .90, .89), .95), K.material('bay_black', (.035, .035, .04), .5)
    parts = [K.revolve('foot', [(0, 0), (.066, 0), (.067, .001), (.067, .004), (.066, .005), (0, .005)], wire,
                       56), K.revolve('roll',
                       [(.019, .0052), (r-.002, .0052), (r, .008), (r, height-.003), (r-.002, height), (.019, height)],
                       paper, 72), K.revolve('core', [(0, .0052), (.0188, .0052), (.0188, height-.012), (0, height-.012)],
                       K.material('roll_core_counter', (.30, .24, .18), .9), 32)]
    return parts+[K.box(f'wire_{i}', (r+.0030, y-.0017, .0052), (r+.0064, y+.0017, height*.72), wire, .0010,
                        1) for i, y in enumerate((-.007, .007))]+[K.box('wire_top', (r+.0030, -.0087, height*.72+.0002),
                        (r+.0064, .0087, height*.72+.0036), wire, .0010, 1)]


@K.model
def napkins(outline, thick=.0012):
    """Paper napkins lying flat."""
    return [K.extrude('napkins', [tuple(p) for p in outline], .0002, .0002+thick, K.material('napkin_counter', (.86, .87, .90), .9))]


@K.model
def sweet_red():
    """A sweet in red foil."""
    return [K.icosphere('sweet', .008, K.material('foil_red_counter', (.62, .03, .03), .3)) if hasattr(K,
                        'icosphere') else K.revolve('sweet', [(0, 0), (.007, .001), (.010, .007), (.007, .013), (0, .014)],
                        K.material('foil_red_counter', (.62, .03, .03), .3), 20)]


@K.model
def small_toy_car():
    """A small blue and red toy car with big black wheels, along x."""
    blue, red = K.material('car_blue_counter', (.03, .12, .50), .3), K.material('car_red_counter', (.55, .03, .04), .3)
    tyre = K.material('car_tyre_counter', (.02, .02, .022), .8)
    parts = [K.box('body', (-.034, -.014, .012), (.034, .014, .022), red, .003, 2), K.box('cab', (-.020, -.012, .0222), (.016, .012, .036), blue, .004, 2)]
    for i, (x, y) in enumerate(((-.025, -.021), (.025, -.021), (-.025, .021), (.025, .021))):
        parts.append(K.move(K.revolve(f'wheel_{i}', [(0, -.0065), (.011, -.0065), (.013, -.004), (.013, .004), (.011, .0065), (0, .0065)], tyre, 24),
                            (x, y, .0132), (90, 0, 0)))
    return parts


@K.model
def green_cloth(outline, mid=(0., 0.), h=.08, seed=2):
    """Dark green cloth in a heap."""
    from models.dining_corner import Towel
    return [Towel(outline, mid, h, seed, 7, 160).mesh('cloth', K.material('cloth_green_counter', (.200, .250, .100), .97), 26)]


@K.model
def crisps_bag():
    """A folded orange crisps bag, lying."""
    return [K.box('bag', (-.075, -.045, .0002), (.075, .045, .026), K.material('bag_orange_counter', (.70, .24, .03), .35), .011, 3),
            K.box('label', (-.070, -.030, .0262), (-.020, .030, .0268), K.material('bay_white', (.80, .81, .80), .5))]
