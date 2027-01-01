"""Things of the small old house of DROID's TRI recordings (52ca9b6a, November 2023): the white sink under the window with its chrome wall tap, the light table by the window with a mug.
Heights are those of the recordings: z = 0 is where the arm stands, unless a model says otherwise."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, textures as T
from models.kitchen_robot_stand import _oak_floor



def _square_tiles(path, base=(.86, .86, .80), grout=(.60, .59, .53)):
    """Four glazed tiles, each a little different."""
    n = 512
    img = T._mix(np.array(base)*.97, np.array(base), T._noise(n, n, (6, 6), 71))
    for i in range(2):
        for j in range(2):
            img[i*n//2:(i+1)*n//2, j*n//2:(j+1)*n//2] *= 1-.018*((i*2+j*3) % 4)
    for k in (0, n//2):
        img[k:k+5], img[:, k:k+5] = grout, grout
    return T._save(path, img)


def _maple(path):
    """Yellowish laminate with a quiet grain along u."""
    n = 1024
    t = .5*T._noise(n, n, (60, 2), 4)+.5*T._noise(n, n, (9, 1), 3)
    return T._save(path, T._mix([.80, .60, .38], [.70, .50, .29], np.clip(1.6*t-.3, 0, 1)))


def tiled(ob, pitch, at=(0, 0, 0)):
    """Square tiles of this pitch (m) with a joint through the point `at`."""
    ob = K.box_uv(K.move(ob, [-a for a in at]), 2*pitch)
    return K.move(ob, at)


CHROME = dict(rgb=(.80, .81, .82), rough=.13, metal=.95)


def _tap_handle(name, mat, yaw=0., n=24):
    """The lever of an old wall tap with its round cap: flat oval, thicker to its end, a small ball there. It points to +y at yaw 0; origin: the middle of the cap."""
    line = [(-.0010, .0040), (.0130, .0042), (.0135, .0058), (.0155, .0060)]+K.densify([(.0158, .0056), (.0600, .0107)],
            .004)+[(.0625, .0098), (.0640, .0060), (.0650, .0036), (.0662, .0036)]
    line += [(.0705+.0050*sin(a), .0050*cos(a)) for a in np.linspace(-1.0, 1.35, 8)]
    flat = lambda y: float(np.interp(y, (.0150, .0600, .0640), (.66, .54, 1.)))
    loops = [[(r*cos(2*pi*k/n), y, r*flat(y)*sin(2*pi*k/n)) for k in range(n)] for y, r in line]
    lever = K.loft(name, loops, mat)
    K.join(lever, K.revolve('cap', [(0, -.0105), (.0062, -.0105), (.0066, -.0085), (.0092, -.0050), (.0098, 0),
                                    (.0090, .0042), (.0062, .0078), (.0030, .0092), (0, .0095)], mat, 32))
    return K.move(lever, rot=(0, 0, yaw)) if yaw else lever


@K.model
def wall_tap_sink(ground=-.72, turn=1.7, sill=.357, lip=-.012, blind=True, two=False):
    """White enamel sink in a tiled counter with yellow edge tiles, under a window with blinds; on the tiled wall a chrome tap with two levers and a swivel spout.
    Origin: on the wall, x points into it, y to the left as the arm stands. The left lever turns on the joint `lever` (counter-clockwise from above, towards the arm); at 0 it lies along the wall.
    sill, lip: height and front of the window sill; blind=False: the blind is up, one sees the sash, its bottom rail and a fence outside.
    two: the right lever turns as well, as in a mirror (`right_lever`, clockwise from above)."""
    white, sky = K.material('sink_enamel', (.90, .91, .92), .16), K.material('window_light', (.95, .97, 1.), .3, emit=1.6)
    tile, chrome = K.material('old_tile', rough=.25, image=_square_tiles(K.TEX/'counter_old_tile.jpg')), K.material('tap_chrome', **CHROME)
    yellow, cream = K.material('yellow_tile', (.80, .70, .34), .25), K.material('kitchen_cream', (.80, .76, .60), .8)
    paint = K.material('kitchen_paint', (.74, .73, .58), .5)
    slat, knob = K.material('blind_white', (.90, .91, .95), .5, emit=.25), K.material('knob_dark', (.20, .17, .13), .4, .6)
    y0, y1, front, top = -1.10, 1.05, -.552, .055
    a, b, near, far = -.432, .205, -.490, -.030                                  # the opening of the sink
    # Wall: tiles, window with its yellow sill, cream above.
    wall = tiled(K.box('wall_tiles', (0, y0, .0002), (.10, y1, sill-.022), tile), .0925, (0, .030, .157))
    parts = [wall, K.box('sill', (lip, -.530, sill-.0218), (.10, .335, sill), yellow, .005, 2),
             K.box('wall_low', (0, y0, ground), (.10, y1, -.0002), cream),
             K.box('wall_a', (0, .3352, sill-.0218), (.10, y1, 1.75), cream),
             K.box('wall_b', (0, y0, sill-.0218), (.10, -.5302, 1.75), cream),
             K.box('wall_top', (0, -.530, 1.2502), (.10, .335, 1.75), cream)]
    if blind:
        parts.append(K.box('window', (.075, -.525, sill+.0005), (.0998, .330, 1.25), sky))
        parts += [K.box(f'blind_{i}', (.030, -.518, z), (.046, .323, z+.017), slat, .002, 1) for i, z in enumerate(np.arange(.425, 1.24, .0225))]
    else:
        fence, rail = K.material('fence_day', (.62, .55, .50), .8, emit=1.1), K.material('sash_rail', (.16, .17, .20), .5)
        bright = K.material('sill_day', (.93, .92, .84), .3)
        parts += [K.box('sill_top', (lip+.0145, -.5295, sill+.0002), (.0800, .3345, sill+.0012), bright),
                  K.box('window', (.0988, -.5250, sill+.0005), (.0998, .330, 1.25), sky),
                  K.box('rail_low', (.0802, -.5290, sill+.0004), (.0986, .3340, sill+.0080), rail),
                  K.box('sash', (.060, -.5290, sill+.205), (.0986, .3340, sill+.275), paint, .004, 2),
                  K.box('sash_high', (.070, -.5290, sill+.46), (.0986, .3340, sill+.485), paint, .003, 1)]
        parts += [K.box(f'plank_{i}', (.0975, y, sill+.0085), (.0986, y+.083, sill+.2045), fence) for i, y in enumerate(np.arange(-.525, .24, .0865))]
        parts += [K.box(f'blind_{i}', (.030, -.518, z), (.046, .323, z+.017), slat, .002, 1) for i, z in enumerate(np.arange(1.05, 1.24, .0225))]
    # Counter: a tiled slab with the opening, yellow edges, cupboards below.
    slab_ = K.box('counter', (front+.062, y0, -.030), (-.0004, y1, top-.004), tile)
    K.cut(slab_, K.box('hole', (near-.02, a-.02, -.1), (far+.006, b+.02, .2), tile))
    parts.append(tiled(slab_, .150, (near, .10, 0)))
    parts.append(K.box('edge_front', (front, y0, -.028), (near-.0002, y1, top), yellow, .012, 3))
    for i, (lo, hi) in enumerate((((far+.0002, a-.022, top-.030), (-.0006, b+.022, top-.002)),
                                  ((near+.0002, a-.022, top-.030), (far, a, top)),
                                  ((near+.0002, b, top-.030), (far, b+.022, top)))):
        parts.append(K.box(f'edge_{i}', lo, hi, yellow, .005, 2))
    # The sink: walls that lean a little, round corners, a steel drain.
    ring = lambda d, z, r: [(*p, z) for p in K.rounded_rect((near+d, a+d), (far-d, b-d), r, 8)]
    sink = K.loft('sink', [ring(.0003, -.150, .045), ring(.0003, top-.006, .045), ring(.012, top-.004, .042),
                           ring(.030, -.085, .050), ring(.045, -.108, .055), ring(.075, -.117, .050),
                           ring(.200, -.119, .02)], white)
    parts.append(sink)
    parts.append(K.move(K.revolve('drain',
                                  [(0, .0006), (.024, .0006), (.026, .0030), (.040, .0032), (.043, .0004), (0, .0004)],
                                  K.material('drain_steel', (.55, .55, .54), .3, .9), 40), (-.245, .103, -.1186)))
    parts.append(K.box('cupboards', (front+.030, y0, ground+.09), (-.0004, y1, -.1510), paint))
    parts.append(K.box('cupboard_rail', (front+.030, y0, -.1508), (front+.055, y1, -.0302), paint))
    for i, y in enumerate((-.95, -.57, -.19, .19, .57)):
        parts.append(K.box(f'door_{i}', (front+.012, y+.008, ground+.12), (front+.0298, y+.372, -.045), paint, .004, 2))
        parts.append(K.move(K.revolve(f'knob_{i}', [(0, 0), (.006, 0), (.006, .012), (.014, .018), (.012, .026), (0, .029)], knob, 20),
                            (front+.0118, y+.05, -.12), (0, -90, 0)))
    parts += [K.box('wall_cupboard', (-.325, .42, .395), (-.0004, y1, 1.40), paint, .004, 2),
              K.box('floor_edge', (front+.09, y0, ground), (-.0004, y1, ground+.0898), knob)]
    # The tap. Its two valves stand 87 mm before the wall and 204 mm apart.
    X, Z, A, B = -.0867, .2515, -.0055, -.2100
    M = (A+B)/2
    body = [(0, -.0815), (.0060, -.0805), (.0115, -.0755), (.0142, -.0660), (.0145, -.0440), (.0138, -.0432),
            (.0145, -.0424), (.0145, -.0240), (.0125, -.0195), (.0070, -.0180), (.0066, -.0145), (0, -.0145)]
    tap = K.move(K.revolve('tap', body, chrome, 40), (X, A, Z))
    K.join(tap, K.move(K.revolve('valve_b', body, chrome, 40), (X, B, Z)))
    dome = [(0, .0004), (.0310, .0004), (.0315, .0040), (.0295, .0160), (.0240, .0300), (.0165, .0400), (.0130, .0430),
            (.0130, .0520), (.0108, .0530), (.0106, .0880), (0, .0880)]
    for y in (A, B):
        K.join(tap, K.move(K.revolve('flange', dome, chrome, 40), (0, y, .1870), (0, -90, 0)))
    pipe = K.smooth([(X, A-.004, .197), (X, A-.022, .191), (X, A-.045, .193), (X, A-.070, .204), (X, M, .208),
                     (X, B+.070, .204), (X, B+.045, .193), (X, B+.022, .191), (X, B+.004, .197)], 5)
    K.join(tap, K.sweep('pipe', pipe, [(.0068*x/1., .0068*y/1.) for x, y in K.circle(1., 20)], chrome, (1, 0, 0)))
    K.join(tap, K.move(K.revolve('hub', [(0, -.012), (.0125, -.012), (.0145, -.006), (.0145, .010), (.0115, .016), (.0110, .024), (0, .024)], chrome, 32),
                       (X, M, .208)))
    way = K.smooth([(X, M, .226), (X-.012, M-.004, .2370), (X-.040, M-.012, .2430), (X-.080, M-.023, .2480),
                    (X-.115, M-.033, .2475), (X-.135, M-.038, .2400), (X-.143, M-.0405, .2260),
                    (X-.1445, M-.041, .2140)], 5)
    R = [float(np.interp(i/(len(way)-1), (0, .5, .8, 1), (.0100, .0088, .0098, .0112))) for i in range(len(way))]
    P, loops = [np.array(p[:]) for p in way], []
    side = np.array([.28, -.96, 0])/np.hypot(.28, .96)
    for i, p in enumerate(P):
        d = P[min(i+1, len(P)-1)]-P[max(i-1, 0)]
        d /= np.linalg.norm(d)
        u = side-d*(side@d)
        u /= np.linalg.norm(u)
        loops.append([tuple(p+R[i]*(cos(2*pi*k/24)*u+sin(2*pi*k/24)*np.cross(d, u))) for k in range(24)])
    K.join(tap, K.loft('spout', loops, chrome))
    if not two:
        K.join(tap, K.move(_tap_handle('lever_b', chrome, 178.), (X, B, Z)))
    parts.append(tap)
    lever = _tap_handle('lever', chrome)
    lever.location = X, A, Z
    parts.append(lever)
    if two:
        right = _tap_handle('right_lever', chrome, 180.)
        right.location = X, B, Z
        parts.append(right)
    # Room: floor, ceiling, the other walls.
    floor = K.material('oak_boards', rough=.35, image=_oak_floor(K.TEX/'oak.jpg'))
    parts += [K.slab('floor', (-3.0, -2.4, ground-.08), (.10, 2.2, ground-.0002), floor, 1.15, 0),
              K.box('ceiling', (-3.0, -2.4, 1.7502), (.10, 2.2, 1.83), cream),
              K.box('wall_behind', (-3.1, -2.4, ground), (-3.0002, 2.2, 1.75), cream),
              K.box('wall_right', (-3.0, -2.5, ground), (.10, -2.4002, 1.75), cream),
              K.box('wall_left', (-3.0, 2.2002, ground), (.10, 2.3, 1.75), cream),
              K.box('wall_more_a', (0, y1+.0002, ground), (.10, 2.2, 1.75), cream), K.box('wall_more_b', (0, -2.4, ground), (.10, y0-.0002, 1.75), cream),
              K.box('lamp', (-1.9, -.6, 1.70), (-1.3, .6, 1.7498), K.material('tube', (1., .985, .95), .5, emit=14.), .008, 2)]
    return parts, {n: dict(joint='hinge', axis=[0., 0., a], limits=[radians(-2), radians(100)],
                           q0=radians(turn)) for n, a in (('lever', 1.), ('right_lever', -1.))[:1+two]}


@K.model
def wall_sink_things():
    """What stands round that sink, not to be moved: hand soap and lotion in the corner, a black dish rack with a grey bin on the right, a water bottle before a dark cloth on the left. Origin as wall_tap_sink."""
    z = .0553
    orange, white = K.material('soap_orange', (.78, .30, .12), .4), K.material('soap_white', (.88, .88, .84), .4)
    black, grey = K.material('rack_black', (.05, .05, .055), .45), K.material('bin_grey', (.42, .43, .45), .4)
    navy, clear = K.material('towel_navy', (.045, .05, .085), .95), K.material('bottle_pale', (.72, .76, .78), .15)
    parts = [K.move(K.revolve('soap', [(0, 0), (.031, 0), (.034, .003), (.034, .085), (.031, .092), (0, .092)], orange, 40), (-.062, -.505, z)),
             K.move(K.revolve('soap_top', [(0, .0922), (.031, .0922), (.031, .112), (.026, .128), (.012, .133), (.012, .145), (0, .145)], white, 32),
                    (-.062, -.505, z)),
             K.move(K.revolve('lotion', [(0, 0), (.030, 0), (.032, .004), (.032, .130), (.024, .150), (.010, .156), (.010, .180), (0, .180)], white, 32),
                    (-.055, -.600, z))]
    pump = K.move(K.revolve('pump', [(0, .1452), (.009, .1452), (.009, .165), (.004, .166), (.004, .180), (0, .180)], black, 20), (-.062, -.505, z))
    K.join(pump, K.box('nose', (-.105, -.512, z+.176), (-.055, -.498, z+.186), black, .003, 2))
    parts.append(pump)
    tray = K.box('rack', (-.475, -.900, z), (-.140, -.500, z+.095), black, .012, 2)
    K.cut(tray, K.box('in', (-.463, -.888, z+.012), (-.142, -.497, z+.3), black))
    parts.append(tray)
    tub = K.box('bin', (-.445, -.870, z+.0122), (-.170, -.530, z+.140), grey, .015, 2)
    K.cut(tub, K.box('in', (-.437, -.862, z+.02), (-.168, -.528, z+.3), grey))
    parts.append(tub)
    parts.append(K.move(K.revolve('water', [(0, 0), (.029, 0), (.032, .004), (.032, .120), (.027, .145), (.013, .165), (.013, .180), (0, .180)], clear, 32),
                        (-.445, .365, z)))
    parts.append(K.move(K.extrude('towel', K.rounded_rect((-.13, -.10), (.13, .10), .04, 6), 0, .062, navy, .026, 3), (-.40, .62, z)))
    return parts


@K.model
def stanchion(height=.90):
    """Yellow barrier post on a black foot; origin on the floor."""
    yellow, black = K.material('post_yellow', (.86, .66, .02), .35), K.material('post_black', (.04, .04, .045), .5)
    post = K.revolve('post', [(0, .0180), (.0318, .0180), (.0318, height-.050), (0, height-.050)], yellow, 40)
    head = K.revolve('head', [(0, height-.0498), (.0340, height-.0498), (.0345, height-.006), (.0310, height), (0, height)], black, 40)
    return [K.revolve('foot', [(0, 0), (.165, 0), (.165, .010), (.060, .0178), (0, .0178)], black, 48), post,
            K.join(head, K.box('clip', (-.012, .030, height-.115), (.012, .046, height-.030), black, .003, 2))]


def heap(name, outline, mat, height, n=72, rings=9, foot=.0002):
    """Something crumpled that lies flat: a closed body over this outline (star-shaped about its middle), height(x, y, share from the rim to the middle) above the ground."""
    o = np.array(outline, float)
    c = o.mean(0)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(np.r_[o, o[:1]], axis=0).T))]
    t = np.linspace(0, d[-1], n, endpoint=False)
    q = np.c_[np.interp(t, d, np.r_[o[:, 0], o[0, 0]]), np.interp(t, d, np.r_[o[:, 1], o[0, 1]])]
    ring = lambda s: c+(q-c)*(1-s)
    S = np.linspace(0, .97, rings)
    return K.loft(name, [[(x, y, foot) for x, y in q]]+[[(x, y, foot+.0015+height(x, y, s)) for x, y in ring(s)] for s in S], mat)


@K.model
def wall_white_mug(r=.0392, height=.100, wall=.0050):
    """White stoneware mug with straight sides, a round foot and a handle towards +x; mesh points every 5 mm down from the rim, where the jaws hold it."""
    white = K.material('mug_white', (.88, .88, .87), .22)
    out = [(0, .0012), (.0265, .0012), (.0275, 0), (.0300, 0), (.0335, .0040), (.0362, .0100), (.0380, .0190),
           (r-.0004, .0320), (r, .0450)]+[(r, z) for z in np.arange(.0550, height-.004, .005)]+[(r, height-.0016),
           (r-.0012, height)]
    i = r-wall
    ins = [(i+.0012, height), (i, height-.0016)]+[(i, z) for z in np.arange(height-.005, .050, -.005)]+[(i, .0450),
           (i-.0004, .0320), (.0380-wall-.0010, .0190), (.0290, .0110), (.0240, .0072), (0, .0065)]
    ob = K.revolve('mug', out+ins, white, 72)
    way = K.smooth([(r-.0020, 0, .0790), (r+.0110, 0, .0800), (r+.0205, 0, .0690), (r+.0225, 0, .0520), (r+.0150, 0, .0330), (r-.0022, 0, .0250)], 6)
    ob = K.join(ob, K.sweep('handle', way, [(.0070*a, .0044*b) for a, b in K.circle(1., 16)], white, up=(0, 1, 0)))
    ob.name = 'mug'
    return [ob]


@K.model
def wooden_window_table(L=.95, W=.84, ground=-.6685):
    """Light wooden table in the corner of a room, blinds before the windows along its right side, a white door behind the yellow posts.
    Origin: the middle of the table's top; x runs along its long side away from the door, y to the side of the arm."""
    maple = K.material('table_maple', rough=.38, image=_maple(K.TEX/'counter_maple.jpg'))
    white, wall = K.material('door_white', (.84, .83, .76), .5), K.material('room_cream', (.80, .77, .66), .8)
    sky = K.material('window_light', (.95, .97, 1.), .3, emit=1.6)
    blind, door = K.material('blind_white', (.90, .91, .95), .5, emit=.25), K.material('door_blue_white', (.76, .81, .90), .45)
    dark = K.material('post_black', (.04, .04, .045), .5)
    x0, x1, y0, y1, z0, z1 = -L/2-1.15, L/2+1.0, -W/2-.105, 2.4, ground, 1.65
    parts = [K.slab('table', (-L/2, -W/2, -.026), (L/2, W/2, 0), maple, .9, .004)]
    parts += [K.box(f'leg_{i}', (x-.025, y-.025, z0), (x+.025, y+.025, -.0262), maple, .003,
                    2) for i, (x, y) in enumerate((a, b) for a in (-L/2+.05, L/2-.05) for b in (-W/2+.05, W/2-.05))]
    parts += [K.box(f'apron_{i}', (-L/2+.0752, y-.010, -.095), (L/2-.0752, y+.010, -.0262), maple) for i, y in enumerate((-W/2+.05, W/2-.05))]
    # The long wall with its windows, wooden boards below, slats before the glass.
    a, b, sill = -L/2-.12, x1-.12, .012
    parts += [K.box('wall_low', (x0, y0-.10, z0), (x1, y0, sill), white),
              K.box('wall_a', (x0, y0-.10, sill+.0002), (a, y0, z1), white, .002, 1),
              K.box('wall_b', (b, y0-.10, sill+.0002), (x1, y0, z1), white, .002, 1),
              K.box('window', (a+.0002, y0-.09, sill+.0002), (b-.0002, y0-.06, z1), sky),
              K.box('sill', (a+.002, y0-.0598, sill+.0002), (b-.002, y0+.012, sill+.020), white, .003, 2)]
    parts += [K.box(f'blind_{i}', (a+.012, y0-.030, z), (b-.012, y0-.006, z+.019), blind, .002, 1) for i, z in enumerate(np.arange(sill+.045, z1-.03, .0265))]
    # The wall behind with the door, half in the light, and the two posts with their tape.
    parts += [K.box('wall_door_a', (x0-.10, y0-.10, z0), (x0-.0002, y0+.16, z1), white),
              K.box('gap', (x0-.10, y0+.1602, z0), (x0-.05, y0+.40, z1), sky),
              K.box('wall_door_b', (x0-.10, y0+1.0, z0), (x0-.0002, y1, z1), wall)]
    leaf = K.box('door', (x0-.0498, y0+.4002, z0+.01), (x0-.010, y0+.9998, z1), door)
    for i, (lo, hi) in enumerate(((.47, .66), (.74, .93))):
        for j, (c, d) in enumerate(((z0+.15, z0+.75), (z0+.90, z0+1.70))):
            K.cut(leaf, K.box('panel', (x0-.018, y0+lo, c), (x0+.02, y0+hi, d), door))
    parts.append(leaf)
    parts += [K.box('wall_far', (x1+.0002, y0-.10, z0), (x1+.10, y1, z1), wall), K.box('wall_left', (x0-.10, y1+.0002, z0), (x1+.10, y1+.10, z1), wall)]
    # Orange armchair on the other side of the room.
    orange = K.material('chair_orange', (.62, .15, .05), .8)
    parts += [K.box('seat', (.10, 1.05, z0+.12), (.90, 1.75, z0+.42), orange, .05, 3),
              K.box('back', (.10, 1.7502, z0+.12), (.90, 1.95, z0+.85), orange, .06, 3),
              K.box('arm_a', (-.06, 1.05, z0+.0002), (.0998, 1.95, z0+.60), orange, .05, 3),
              K.box('arm_b', (.9002, 1.05, z0+.0002), (1.06, 1.95, z0+.60), orange, .05, 3)]
    floor = K.material('oak_boards', rough=.35, image=_oak_floor(K.TEX/'oak.jpg'))
    parts += [K.slab('floor', (x0-.10, y0-.10, z0-.08), (x1+.10, y1+.10, z0-.0002), floor, 1.15, 0),
              K.box('ceiling', (x0-.10, y0-.10, z1+.0002), (x1+.10, y1+.10, z1+.08), wall),
              K.box('lamp', (-.6, .5, z1-.05), (.6, 1.1, z1-.0002), K.material('tube', (1., .985, .95), .5, emit=14.), .008, 2)]
    return parts


def _ground(a, b, z=0.):
    return (a[0], a[1], z), (b[0], b[1], z)


@K.model
def window_table_things():
    """What lies on that table and stays there: crumpled napkin, a black bar, a black holder with a blue scoop, fork, spoon and knife, a yellow pouch of letter tiles, stapler, lint roller, round chips, napkin stand, a cloth and a white colander.
    x and y are the arm's, z = 0 is the table."""
    from models.kitchen_island import fork, lay, table_knife
    paper, black = K.material('napkin_white', (.90, .90, .92), .9), K.material('holder_black', (.030, .030, .036), .5)
    blue = K.material('scoop_blue', (.17, .52, .62), .4)
    steel, bar = K.material('bright_steel', (.70, .70, .70), .25, .95), K.material('bar_dark', (.10, .10, .11), .35, .5)
    yellow, tile = K.material('pouch_yellow', (.86, .66, .06), .75), K.material('letter_tile', (.86, .74, .52), .5)
    cloth = K.material('cloth_pale', (.80, .80, .86), .9)
    mug = np.array([.5912, -.1714])
    folds = lambda x, y: .55+.25*sin(71*x+38*y)+.20*sin(-47*x+83*y+1.3)+.12*sin(140*x-60*y)
    def high(x, y, s):
        free = np.hypot(x-mug[0], y-mug[1])-.050
        return max(0., min(.046*s**.55, .55*free))*folds(x, y)
    parts = [heap('napkin', [(.7395, -.0307), (.6138, .0575), (.5400, -.0620), (.5380, -.1130), (.5920, -.1130),
                             (.6420, -.1500), (.6580, -.2060), (.7315, -.2175), (.7680, -.1650)], paper, high)]
    parts += lay([K.box('bar', (0, -.0060, 0), (.090, .0060, .010), bar, .0015, 2)], *_ground((.7285, -.2320), (.6890, -.3130), .0002))
    # Holder and scoop: the scoop's flat handle sticks in the holder's side.
    hold = K.box('holder', (0, -.0170, 0), (.086, .0170, .012), black, .0015, 2)
    K.join(hold, K.box('holder_top', (.014, -.0165, .0100), (.074, .0140, .046), black, .002, 2))
    parts += lay([hold], *_ground((.4150, -.1660), (.4600, -.0960), .0002))
    bowl = K.revolve('scoop', [(0, 0), (.012, .0006), (.024, .0060), (.0320, .0170), (.0350, .0290), (.0335, .0292),
                               (.0305, .0178), (.0225, .0076), (.011, .0024), (0, .0020)], blue, 48)
    K.move(bowl, (.3596, -.0735, .0002))
    d = np.array([.4240, -.1240])-(.3596, -.0735)
    grip = K.move(K.box('scoop_grip', (.0325, -.0085, .0260), (np.hypot(*d)-.0195, .0085, .0290), blue, .001, 2),
                  rot=(0, 0, np.degrees(np.arctan2(d[1], d[0]))))
    parts.append(K.join(bowl, K.move(grip, (.3596, -.0735, .0002))))
    # Cutlery.
    parts += lay(fork('fork', .200, .0100, .0125), *_ground((.4427, .1446), (.6140, .0430), .0002))
    parts += lay(table_knife('knife'), *_ground((.3853, .0560), (.5520, -.0250), .0045))
    spoon = K.loft('spoon', [[(x, y, z+h*sin(a)) for y, h, a in ((w*cos(a), t, a) for a in np.linspace(0, 2*pi, 14, endpoint=False))] for x, w, t, z in
                             ((0, .006, .0010, .0022), (.012, .0095, .0012, .0022), (.050, .0070, .0014, .0060),
                              (.100, .0035, .0018, .0100), (.118, .0050, .0014, .0085), (.130, .0140, .0009, .0050),
                              (.148, .0190, .0008, .0032), (.166, .0150, .0009, .0040),
                              (.176, .0050, .0008, .0060))], steel)
    parts += lay([spoon], *_ground((.3644, .1304), (.4900, .0420), .0002))
    # Yellow pouch with tiles.
    m, q = np.array([.5600, .1960]), radians(-14)
    turn = lambda x, y: (m[0]+x*cos(q)-y*sin(q), m[1]+x*sin(q)+y*cos(q))
    ring = lambda k, z: [(*turn(.100*k*cos(a), .042*k*sin(a)), z+.012*abs(cos(a))**3) for a in np.linspace(0, 2*pi, 40, endpoint=False)]
    parts.append(K.loft('pouch',
                        [ring(.62, .0002), ring(.88, .012), ring(1., .030), ring(.99, .038), ring(.93, .038), ring(.90, .028), ring(.70, .014)],
                        yellow))
    for i, (x, y, w) in enumerate(((-.045, .004, 20), (-.022, -.010, 65), (-.018, .012, 5), (.004, -.002, 40),
                                   (.028, .008, 80), (.030, -.012, 12), (.050, .002, 33))):
        parts.append(K.move(K.box(f'tile_{i}', (-.009, -.009, 0), (.009, .009, .0042), tile, .0006, 1), (*turn(x, y), .0290), (0, 0, w)))
    parts += [K.move(K.box(f'letter_{i}', (-.009, -.009, .0002), (.009, .009, .0044), tile, .0006, 1), (x, y, 0),
                     (0, 0, w)) for i, (x, y, w) in enumerate(((.7167, .0655, 25), (.655, .152, 60)))]
    # Farther off: stapler, scraper, roller, chips, napkin stand, cloth, colander.
    grey, shovel = K.material('stapler_grey', (.28, .27, .25), .45), K.material('scraper_grey', (.10, .11, .13), .6)
    wood = K.material('roller_wood', (.50, .26, .12), .5)
    parts += lay([K.box('stapler', (0, -.018, 0), (.150, .018, .030), grey, .006, 3)], *_ground((.8300, .0900), (.8850, -.0480), .0002))
    parts += lay([K.box('scraper', (0, -.032, 0), (.105, .032, .012), shovel, .005, 2)], *_ground((.7780, -.0010), (.8200, -.0970), .0002))
    parts += lay([K.box('block', (0, -.022, 0), (.070, .022, .034), black, .003, 2)], *_ground((.9080, -.0700), (.9330, -.1350), .0002))
    parts.append(K.move(K.revolve('roller', [(0, 0), (.021, 0), (.022, .001), (.022, .099), (.021, .100), (0, .100)], wood, 36),
                        (1.0050, .0000, .0224), (90, 0, 26)))
    chips = dict(red=(.72, .08, .03), gold=(.86, .62, .03), black=(.03, .03, .03))
    for i, (x, y, c) in enumerate(((.9215, .1175, 'black'), (.9650, .1470, 'black'), (.9769, .1020, 'gold'),
                                   (.9900, .1860, 'red'), (1.0260, .1480, 'gold'), (1.0290, .1000, 'red'))):
        parts.append(K.move(K.revolve(f'chip_{i}',
                                      [(0, .0002), (.0185, .0002), (.0190, .0008), (.0190, .0032), (.0185, .0038), (0, .0038)],
                                      K.material(f'chip_{c}', chips[c], .4), 32), (x, y, 0)))
    parts += lay([K.box('napkin_stand', (0, -.030, 0), (.165, .030, .150), paper, .006, 2)], *_ground((1.0680, .0450), (1.1410, .1930), .0002))
    parts.append(heap('cloth', [(.9563, .2300), (1.0400, .1900), (1.0800, .2700), (1.0400, .3700), (.9700, .3500)], cloth,
                      lambda x, y, s: .045*s**.6*folds(.6*x, .8*y)))
    parts.append(K.move(K.revolve('colander', [(0, .001), (.060, .001), (.062, 0), (.068, 0), (.072, .010), (.110, .080),
            (.130, .100), (.130, .103), (.118, .103), (.105, .082), (.066, .012),
            (0, .008)], cloth, 56), (.7600, .5300, .0002)))
    return parts
