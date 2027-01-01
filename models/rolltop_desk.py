"""Things and rooms of DROID's TRI recordings of 24 to 26 October 2023, all in one old family house: the kitchen with white tiled counters, the dining room with the shoe rack,
the roll-top desk. World: the arm's base, as in the recordings; places were clicked in both room cameras."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, textures as T

TILE = .1128                                             # pitch of the counter's tiles


def _tile(path, face, grout, joint=.018):
    n = 512
    y, x = np.mgrid[0:n, 0:n]/n
    d = np.minimum(np.minimum(x, 1-x), np.minimum(y, 1-y))
    t = np.clip((d-joint)/.012, 0, 1)
    return T._save(path, T._mix(grout, np.asarray(face), t)*(.985+.03*T._noise(n, n, (3, 3), 71))[..., None])


def _counter_tile():
    return K.material('rolltop_tile', rough=.16, image=_tile(K.TEX/'rolltop_tile.jpg', (.93, .92, .88), (.60, .56, .49), .010))


def _wall_tile():
    return K.material('rolltop_wall_tile', rough=.22, image=_tile(K.TEX/'rolltop_wall_tile.jpg', (.90, .89, .86), (.80, .79, .76), .008))


def _paint():
    return K.material('rolltop_paint', (.90, .89, .86), .35)


def _knob(name, at, turn, m):
    """Mushroom knob whose shaft points along -x before turning (degrees about z)."""
    k = K.revolve(name, [(0, 0), (.0055, 0), (.0050, .0185), (.0150, .0200), (.0160, .0222), (.0125, .0268), (0, .0290)], m, 24)
    K.move(k, rot=(0, -90, 0))
    return K.move(k, at, (0, 0, turn))


def _door(name, lo, hi, m, r=.004):
    """Painted cupboard door in the yz plane, its front at x = lo[0], with a raised field."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    parts = [K.box(name, lo, hi, m, r, 2)]
    if min(y1-y0, z1-z0) > .16:
        parts.append(K.box(f'{name}_field', (x0-.0035, y0+.055, z0+.055), (x0+.002, y1-.055, z1-.055), m, .003, 2))
    return parts


@K.model
def rolltop_kitchen(ground=-.897):
    """Kitchen corner with a tiled counter. z = 0 is the tiled counter; the origin is a crossing of its joints, x into the counter (its front edge at -.047), y along it.
    The counter ends at y = -.59; upper cupboards in front of the wall; at the far end (y > 1.05) the counter turns the corner to the sink under a window."""
    tile, wall, paint = _counter_tile(), _wall_tile(), _paint()
    chrome = K.material('rolltop_chrome', (.72, .72, .73), .18, .9)
    plaster = K.material('rolltop_plaster', (.80, .76, .68), .85)
    floor = K.material('rolltop_vinyl', rough=.45, image=_tile(K.TEX/'rolltop_vinyl.jpg', (.62, .55, .46), (.54, .47, .39), .006))
    parts = []
    top = K.box('counter', (0, -.545, -.040), (.6498, 1.72, 0), tile)
    K.box_uv(top, TILE)
    edge = K.extrude('counter_edge', [(-.047, -.040), (0, -.040), (0, 0), (-.020, 0), (-.036, -.005), (-.045, -.016)],
                     -.592, 1.05, K.material('rolltop_tile_edge', (.92, .91, .87), .14), axes='xzy')
    side = K.box('counter_side', (0, -.592, -.040), (.6498, -.5452, -.0002), K.material('rolltop_tile_edge', (.92, .91, .87), .14), .010, 3)
    parts += [top, edge, side]
    parts.append(K.box('base', (-.012, -.575, ground+.10), (.6498, 1.05, -.0402), paint, .002, 1))
    parts.append(K.box('plinth', (.05, -.565, ground+.0002), (.6498, 1.05, ground+.0998), K.material('rolltop_plinth', (.35, .33, .30), .7)))
    for i, y in enumerate((-.555, -.155, .245, .645)):
        parts += _door(f'drawer_{i}', (-.030, y, -.205), (-.0122, y+.385, -.058), paint)
        parts += _door(f'door_{i}', (-.030, y, ground+.12), (-.0122, y+.385, -.220), paint)
        parts += [_knob(f'drawer_knob_{i}', (-.0300, y+.19, -.13), 0, chrome),
                  _knob(f'door_knob_{i}', (-.0300, y+(.34 if i % 2 else .045), -.275), 0, chrome)]
    # wall with tiles between the counter and the cupboards
    parts.append(K.box('wall', (.6615, -1.05, ground), (.74, 1.80, 1.50), plaster))
    parts.append(K.box_uv(K.box('wall_tiles', (.6500, -.535, .0002), (.6613, 1.72, .66), wall), TILE))
    parts.append(K.box('outlet', (.6450, -.262, .115), (.6498, -.186, .235), K.material('rolltop_outlet', (.86, .86, .84), .4), .002, 2))
    # upper cupboards
    parts.append(K.box('upper', (.288, -.480, .475), (.6499, 1.72, 1.30), paint, .002, 1))
    parts.append(K.box('upper_rail', (.330, -.470, .435), (.360, 1.72, .4748), paint, .002, 1))
    for i, y in enumerate((-.477, -.1555, .250, .645, 1.040)):
        w = (.3185, .4005, .385, .385, .385)[i]
        parts += _door(f'upper_door_{i}', (.268, y, .480), (.2878, y+w, 1.29), paint)
        parts.append(_knob(f'upper_knob_{i}', (.2680, (-.1923, -.1159, .590, .690, 1.380)[i], .5175), 0, chrome))
    # the sink's counter around the corner and the window above it
    parts.append(K.box_uv(K.box('sink_top', (-1.60, 1.052, -.040), (-.0002, 1.72, 0), tile), TILE))
    parts.append(K.box('sink_base', (-1.60, 1.085, ground+.0002), (-.0302, 1.72, -.0402), paint, .002, 1))
    parts.append(K.box('sink_rim', (-.80, 1.12, .0002), (-.14, 1.56, .014), K.material('rolltop_sink', (.95, .94, .91), .12), .006, 3))
    parts.append(K.box('sink_bowl', (-.75, 1.16, .0142), (-.19, 1.50, .0152), K.material('rolltop_sink_deep', (.70, .69, .66), .2)))
    parts.append(K.sweep('faucet',
                         K.smooth([(-.46, 1.60, .0002), (-.46, 1.60, .14), (-.46, 1.58, .20), (-.46, 1.50, .215), (-.46, 1.44, .18)], 5),
                         K.circle(.013, 14), chrome))
    parts.append(K.box('window_wall', (-1.70, 1.74, ground), (.6613, 1.80, 1.50), plaster))
    parts.append(K.box('window', (-1.10, 1.726, .42), (.02, 1.7398, 1.30), K.material('rolltop_window', (.70, .84, .92), .3, emit=2.5)))
    curtain = K.material('rolltop_curtain', (.80, .70, .66), .9)
    parts.append(K.box('curtain', (-1.12, 1.700, .25), (.04, 1.7258, .72), curtain, .004, 2))
    # floor and the room behind the arm
    parts.append(K.box_uv(K.box('floor', (-2.40, -2.40, ground-.05), (1.60, 1.80, ground), floor), .305))
    parts.append(K.box('back_wall', (-2.48, -2.40, ground), (-2.40, 1.80, 1.50), plaster))
    parts.append(K.box('hall_wall', (-2.40, -2.48, ground), (1.60, -2.40, 1.50), K.material('rolltop_hall', (.45, .50, .62), .9)))
    parts.append(K.box('ceiling', (-2.48, -2.48, 1.50), (1.60, 1.80, 1.55), plaster))
    lamp = K.material('panel_light', (1., .98, .95), .5, emit=9.)
    parts += [K.box(f'lamp_{i}', (x, y, 1.47), (x+.60, y+.60, 1.4998),
                    lamp) for i, (x, y) in enumerate(((-.45, -.35), (-.45, .75), (-1.55, -.35), (-.45, -1.60)))]
    parts.append(K.box('far_base', (-2.399, -1.45, ground+.0002), (-1.80, 1.05, -.0402), paint, .004, 2))
    parts.append(K.box_uv(K.box('far_top', (-2.399, -1.47, -.040), (-1.78, 1.05, 0), tile), TILE))
    return K.cut_up(parts)


@K.model
def steel_spoon(L=.160, a=.0215, b=.0150):
    """Steel spoon with a slim handle, bowl up. The handle's end at 0, the bowl along +x."""
    from models.kitchen_island import bar, bowl
    m = K.material('rolltop_steel', (.62, .61, .58), .20, .9)
    depth = .0085
    line = [(0, 0, .0020), (.006, 0, .0024), (.030, 0, .0060), (.060, 0, .0095), (.090, 0, .0110), (.106, 0, .0110),
            (L-2*a-.002, 0, .0105), (L-2*a+.006, 0, .0088), (L-2*a+.012, 0, .0060)]
    half = [(.0040, .0011), (.0062, .0015), (.0066, .0016), (.0052, .0017), (.0034, .0019), (.0030, .0020), (.0034, .0016), (.0050, .0012), (.0060, .0010)]
    ob = K.join(bowl('rolltop_spoon_bowl', L-a, a, b, depth, .0013, m, .0097), bar('steel_spoon', line, half, m, 2.6, 4))
    ob.name = 'steel_spoon'
    return [ob]


@K.model
def white_hanger(r=.00425, bridge=True):
    """White plastic coat hanger lying flat, z = 0 its underside: a bar of 43 cm along x at y = -.004, shoulders, the hook towards +y (up to .240), open towards -x."""
    m = K.material('white_hanger', (.90, .89, .85), .30)
    ring = K.circle(r, 8)
    half = [(0, -.004), (.100, -.004), (.190, -.004), (.206, -.001), (.213, .010), (.208, .024), (.190, .036), (.098, .082), (.050, .108), (.022, .119)]
    right = K.smooth([(x, y, r) for x, y in half], 3)
    path = [tuple(p) for p in right]+[(-p.x, p.y, p.z) for p in right[-1:0:-1]]+[(.004, -.004, r)]      # its ends overlap in the bar
    path = [q for a, b in zip(path, path[1:]) for n in [max(1, int(np.ceil(np.hypot(b[0]-a[0], b[1]-a[1])/.0055))) if a[0] > 0 and a[1] > .05 else 1]
            for q in [tuple(a[k]+(b[k]-a[k])*i/n for k in range(3)) for i in range(n)]]+[path[-1]]      # points every 5 mm on the shoulder that the jaws take
    ob = K.sweep('white_hanger', path, ring, m, (0, 0, 1))
    hook = K.smooth([(x, y, r) for x, y in ((-.022, .119), (.004, .131), (.018, .148), (.024, .180), (.022, .206),
                      (.013, .228), (-.001, .2365), (-.016, .232), (-.025, .216))], 3)
    parts = [ob, K.sweep('hook', hook, K.circle(r*.985, 8), m, (0, 0, 1))]
    parts.append(K.extrude('web', [(-.040, .1115), (-.012, .1035), (0, .100), (.012, .1035), (.040, .1115), (.010, .132)], r-.0012, r+.0012, m))
    if bridge:
        parts += [K.sweep(f'bridge_{i}', [(s*.170, -.004, r), (s*.172, .046, r)], K.circle(.0018, 8), m, (0, 0, 1)) for i, s in enumerate((-1, 1))]
    return parts


@K.model
def rolltop_counter_things():
    """What stands on the counter around the hangers and is not touched; x, y as in the arm's frame, z = 0 the counter: a black pot on two foil boxes, paper towels, a clock radio, a plate,
    a red measuring tub, a black spoon, a red bowl, green packets, two clear tubs."""
    from models.kitchen_island import bar
    paper, black = K.material('rolltop_towel', (.93, .93, .94), .9), K.material('rolltop_black', (.05, .05, .055), .4)
    blue, green = K.material('rolltop_foil_blue', (.11, .16, .55), .35), K.material('rolltop_packet', (.10, .45, .24), .45)
    red, dial = K.material('rolltop_red', (.68, .09, .07), .35), K.material('rolltop_dial', (.58, .56, .50), .5)
    china, orange = K.material('rolltop_china', (.90, .90, .90), .15), K.material('rolltop_foil_orange', (.80, .25, .08), .4)
    steel, clear = K.material('rolltop_steel', (.62, .61, .58), .20, .9), K.material('rolltop_tub_clear', (.80, .79, .74), .25)
    parts = [K.box('foil_box', (.695, -.246, .0002), (.753, .060, .054), blue, .001, 1),
             K.box('foil_end', (.695, -.2475, .001), (.753, -.2458, .053), orange, .0004, 1),
             K.box('foil_print', (.6938, -.225, .012), (.6952, -.185, .044), paper, .0004, 1),
             K.box('foil_top', (.700, -.243, .0538), (.748, -.170, .0548), orange, .0004, 1)]
    pot = K.revolve('pot',
                    [(0, .0555), (.080, .0555), (.0905, .063), (.0935, .1410), (.0940, .1425), (.0925, .1425), (.0885, .066), (.078, .0590), (0, .0590)],
                    black, 64)
    parts.append(K.move(pot, (.7044, -.1026, 0)))
    grip = bar('pot_handle', [(0, 0, .122), (.026, 0, .128), (.066, 0, .148), (.108, 0, .163), (.148, 0, .172), (.180, 0, .172)],
               [(.008, .004), (.009, .006), (.012, .009), (.013, .010), (.013, .010), (.010, .007)], black)
    parts.append(K.move(grip, (.6995, -.194, 0), (0, 0, -101.6)))
    parts.append(K.move(K.revolve('towels', [(.022, 0), (.078, 0), (.080, .004), (.080, .287), (.078, .291), (.022, .291)], paper, 56),
                        (.8485, -.047, .0002)))
    parts += [K.move(K.box('radio', (-.028, -.090, .0002), (.028, .090, .165), black, .024, 4), (.946, .102, 0), (0, 0, 3)),
              K.move(K.revolve('radio_dial', [(0, 0), (.056, 0), (.056, .002), (0, .0035)], dial, 40), (.9172, .100, .085), (0, -90, 3))]
    plate = [(0, 0), (.070, 0), (.078, .003), (.118, .016), (.120, .018), (.117, .0190), (.076, .0065), (.068, .0040), (0, .0040)]
    parts.append(K.move(K.revolve('plate', plate, china, 72), (.752, .294, .0002)))
    tub = [(0, 0), (.055, 0), (.0585, .004), (.0610, .063), (.0625, .0640), (.0605, .0645), (.0590, .063), (.0560, .007), (.053, .0035), (0, .0035)]
    parts.append(K.move(K.revolve('red_tub', tub, red, 56), (.5237, .1606, .0002)))
    parts.append(K.move(K.revolve('red_bowl', [(0, 0), (.032, 0), (.036, .006), (.052, .045), (.066, .052), (.067, .0535),
            (.051, .0475), (.033, .009), (.030, .004), (0, .0035)], red, 48), (.505, .4377, .0002)))
    ladle = bar('black_spoon',
                [(0, 0, .006), (.030, 0, .010), (.080, 0, .015), (.140, 0, .016), (.180, 0, .014), (.215, 0, .010), (.250, 0, .008), (.284, 0, .009)],
                [(.010, .003), (.009, .004), (.006, .004), (.005, .004), (.010, .003), (.027, .003), (.029, .003), (.012, .002)], black)
    parts.append(K.move(ladle, (.602, .018, 0), (0, 0, 142)))
    for i, (x, y, a, b, turn) in enumerate(((.898, .372, .055, .050, 20.), (.880, .190, .045, .030, 5.))):
        parts.append(K.move(K.box(f'packet_{i}', (-b, -a, .0003), (b, a, .012), green, .005, 3), (x, y, 0), (0, 0, turn)))
    parts.append(K.move(K.revolve('jar', [(0, 0), (.022, 0), (.024, .004), (.024, .026), (0, .028)], steel, 32), (.790, .128, .0002)))
    lid = [(0, 0), (.055, 0), (.068, .010), (.072, .052), (.070, .058), (.050, .070), (0, .074)]
    parts += [K.move(K.revolve(f'tub_{i}', lid, clear, 48), (x, y, .0002)) for i, (x, y) in enumerate(((.915, -.300), (.905, -.462)))]
    return parts


def _pine(name='rolltop_pine', light=(.77, .52, .24), dark=(.67, .42, .17), rough=.45):
    path, n = K.TEX/f'{name}.jpg', 1024
    if not path.exists():
        v = np.linspace(0, 1, n, endpoint=False)[:, None]+.05*T._noise(n, n, (5, 2), 4)
        t = .5*(.5+.5*np.sin(2*np.pi*13*v+4*T._noise(n, n, (4, 1), 3)))+.4*T._noise(n, n, (70, 3), 4)
        T._save(path, T._mix(light, np.asarray(dark), np.clip(t, 0, 1))*(.97+.06*T._noise(n, n, (3, 2), 3))[..., None])
    return K.material(name, rough=rough, image=path)


POSTS = .447, .241, .112, -.139, -.284, -.4955              # middles of the cubbies' uprights
FRONT = .768                                                # of the cubbies


def _black_knob(name, at, m, r=.013):
    """Turned knob that stands out along -x."""
    k = K.revolve(name, [(0, 0), (.006, 0), (.005, .010), (r*.8, .015), (r, .020), (r*.75, .025), (0, .026)], m, 20)
    K.move(k, rot=(0, -90, 0))
    return K.move(k, at)


@K.model
def roll_desk(ground=-.745, q0=.109):
    """Pine roll-top desk with its cubbies, the roll pushed up. z = 0 is the writing surface, x goes into the desk (its front edge at .407), y along it.
    drawer: the upper right little drawer, 0 is shut, positive open; it runs a little askew and downwards, as the open one stood in the recording."""
    pine, edge = _pine(), _pine('rolltop_pine_light', (.83, .60, .31), (.74, .50, .23))
    deep = _pine('rolltop_pine_deep', (.55, .33, .14), (.44, .25, .10), .6)
    black, brass = K.material('rolltop_black', (.05, .05, .055), .4), K.material('rolltop_brass', (.55, .48, .32), .22, 1.)
    y0, y1, back = -.620, .535, 1.0
    parts = [K.box_uv(K.box('top', (.407, y0, -.025), (1.02, y1, 0), pine, .004, 2), .6)]
    arc = [(.4665, .0002), (.4367, .030), (.4204, .0745), (.4294, .1144), (.4418, .1526), (.4671, .2068), (.4948, .2584),
           (.5356, .3066), (.5737, .3337), (.612, .352), (.655, .373), (.690, .4018)]
    arc = [(p.x, p.z) for p in K.smooth([(x, 0, z) for x, z in arc], 3)]
    for i, (a, b) in enumerate(((y0, -.595), (.510, y1))):
        parts.append(K.box_uv(K.extrude(f'cheek_{i}', arc+[(1.02, .4018), (1.02, .0002)], a, b, pine, axes='xzy'), .7))
    # the roll, pushed up under the top board
    for i in range(3):
        parts.append(K.box_uv(K.box(f'slat_{i}', (.683+.006*i, -.5948, .325+.0255*i), (.80, .5098, .3498+.0255*i), edge, .005, 2), .6))
    parts.append(K.box_uv(K.box('roof', (.655, -.635, .4022), (1.04, .550, .424), edge, .006, 3), .6))
    parts.append(K.box_uv(K.box('back', (back+.0002, -.5948, .0002), (1.0198, .5098, .4018), deep), .6))
    # cubbies
    lo, hi = POSTS[-1]-.007, POSTS[0]+.007
    parts.append(K.box_uv(K.box('ceiling', (FRONT, lo, .309), (back, hi, .3246), edge), .6))
    parts.append(K.box_uv(K.box('floor_board', (FRONT, lo, .143), (back, hi, .1588), edge, .002, 1), .6))
    for i, y in enumerate(POSTS):
        parts.append(K.box_uv(K.box(f'post_{i}', (FRONT, y-.007, .159), (back, y+.007, .3088), edge, .001, 1), .5))
    for i, (a, b, z) in enumerate(((1, 0, .2325), (3, 2, .2265), (5, 4, .2325))):
        parts.append(K.box_uv(K.box(f'shelf_{i}', (FRONT+.001, POSTS[a]+.0072, z), (back, POSTS[b]-.0072, z+.012), edge, .001, 1), .5))
    wave = [(FRONT+.004, .1592), (FRONT+.004, .192), (FRONT+.020, .214), (FRONT+.050, .240), (FRONT+.052, .262),
            (FRONT+.034, .280), (FRONT+.004, .288), (FRONT+.004, .3086)]
    wave = [(p.x, p.z) for p in K.smooth([(x, 0, z) for x, z in wave], 4)]
    for i, y in enumerate(((POSTS[1]+POSTS[2])/2, (POSTS[3]+POSTS[4])/2)):
        parts.append(K.extrude(f'wave_{i}', wave+[(back, .3086), (back, .1592)], y-.004, y+.004, edge, axes='xzy'))
    # step under the cubbies, its right end rounded
    r = [(.905-.090*sin(radians(a)), -.350-.090*cos(radians(a))) for a in range(0, 91, 10)]
    parts.append(K.box_uv(K.extrude('step', r+[(.815, .5096), (back, .5096), (back, -.440)], .0002, .045, pine, .004, 2), .6))
    # left little drawer, shut
    parts.append(K.box_uv(K.box('left_front', (.746, POSTS[1]+.003, .143), (.7638, POSTS[0]+.002, .2285), pine, .003, 2), .5))
    parts.append(_brass_knob('left_knob', (.746, .344, .186), brass))
    # pedestals with drawers, the kneehole between them
    for j, (a, b) in enumerate(((y0+.02, -.22), (.17, y1-.02))):
        parts.append(K.box_uv(K.box(f'pedestal_{j}', (.450, a, ground+.0002), (1.00, b, -.0252), deep), .6))
        for i, (c, d) in enumerate(((-.165, -.035), (-.345, -.180), (-.700, -.360))):
            parts.append(K.box_uv(K.box(f'front_{j}{i}', (.430, a+.012, c), (.4498, b-.012, d), pine, .004, 2), .5))
            parts += [_black_knob(f'pull_{j}{i}{s}', (.430, (a+b)/2+s*.085, (c+d)/2), black) for s in (-1, 1)]
    parts.append(K.box_uv(K.box('middle_front', (.440, -.2198, -.105), (.458, .1698, -.0252), pine), .5))
    # drawer, built shut
    dy, w, wood = -.3965, .2075, K.material('rolltop_drawer_inside', (.80, .72, .58), .6)
    a, b, x0, x1, z0, z1 = dy-.084, dy+.088, .7618, .955, .1605, .218
    e = .0003                                            # no two parts share an edge
    box = [K.box_uv(K.box('drawer', (.744, dy-w/2, .1430), (.762, dy+w/2, .2318), pine, .0035, 2), .5),
           K.box('drawer_bottom', (x0, a+e, z0), (x1-e, b-e, z0+.005), wood), K.box('drawer_left', (x0-e, b-.008, z0+e), (x1-2*e, b, z1), wood),
           K.box('drawer_right', (x0-e, a, z0+e), (x1-2*e, a+.008, z1), wood), K.box('drawer_back', (x1-.008, a+2*e, z0+2*e), (x1, b-2*e, z1-e), wood),
           _brass_knob('drawer_knob', (.7442, -.3905, .1850), brass)]
    d = K.gather('drawer', box)
    v = np.array([-.109, -.012, -.0085])
    v /= np.linalg.norm(v)
    return K.cut_up(parts)+[d], {'drawer': dict(joint='slide', axis=[float(x) for x in v], limits=[-.004, .150], q0=q0)}


def _brass_knob(name, at, m, r=.0092, out=.0225):
    k = K.revolve(name, [(0, -.004), (.0045, -.004), (.0042, .0085), (r*.85, .0115), (r, .0155), (r*.85, out-.0025), (r*.45, out), (0, out)], m, 28)
    K.move(k, rot=(0, -90, 0))
    return K.move(k, at)


@K.model
def wide_tape(R=.0585, r=.0395, w=.048):
    """Roll of wide orange masking tape on a grey-green cardboard core, lying flat; the origin is the middle of its underside."""
    orange, paper = K.material('rolltop_tape_orange', (.90, .50, .06), .45), K.material('rolltop_tape_side', (.80, .66, .50), .7)
    core = K.material('rolltop_tape_core', (.42, .43, .36), .6)
    c = .0010
    up = [float(z) for z in np.linspace(c, w-c, 12)]      # points every 4 mm where the jaws touch
    ob = K.revolve('wide_tape', [(r+c, 0), (R-c, 0), *((R, z) for z in up), (R-c, w), (r+c, w), *((r, z) for z in up[::-1]), (r+c, 0)], orange, 84)
    K.paint(ob, paper, lambda p, n: abs(n.z) > .8)
    K.paint(ob, core, lambda p, n: n.x*p.x+n.y*p.y < 0 and abs(n.z) < .8 or p.x*p.x+p.y*p.y < (r+.0015)**2)
    return [ob]


@K.model
def red_band(r=.0625, t=.0022, h=.016, turn=130.):
    """Red plastic strip bent to an arc, standing on its edge; the origin is the arc's middle, its opening towards +x."""
    m = K.material('rolltop_red_band', (.86, .08, .05), .3)
    a = [radians(180-turn/2+turn*i/20) for i in range(21)]
    line = [((r+t)*cos(b), (r+t)*sin(b)) for b in a]+[(r*cos(b), r*sin(b)) for b in reversed(a)]
    return [K.extrude('red_band', line, 0, h, m)]


@K.model
def orange_toy_car():
    """Chubby orange plastic racing car, its nose towards +x, about 11 cm long."""
    o, y, d, b, g = (K.material(f'rolltop_car_{n}', c, .4) for n, c in (('orange', (.88, .33, .05)),
                                ('yellow', (.92, .66, .12)), ('dark', (.12, .07, .05)), ('blue', (.12, .42, .62)),
                                ('lime', (.70, .74, .22))))
    body = K.loft('orange_toy_car', [[(x, y_*s, z+dz) for y_, dz in K.rounded_rect((-.030, 0), (.030, h), .010, 4)] for x, s, z, h in
                                 ((-.052, .75, .014, .022), (-.044, .95, .010, .034), (-.020, 1., .008, .036),
                                  (.010, 1., .008, .034), (.035, .92, .010, .026), (.050, .70, .013, .016))], o)
    parts = [body, K.box('seat', (-.030, -.019, .040), (-.004, .019, .0445), y, .002, 2),
             K.box('screen', (-.002, -.015, .038), (.012, .015, .050), b, .003, 2),
             K.box('wing', (-.055, -.030, .040), (-.043, .030, .046), o, .002, 2), K.box('lip', (.040, -.024, .008), (.056, .024, .014), g, .002, 2),
             K.move(K.revolve('head', [(0, 0), (.007, .001), (.0095, .008), (.007, .015), (0, .017)], y, 20), (-.018, 0, .044))]
    for i, (x, s) in enumerate(((-.030, -1), (-.030, 1), (.028, -1), (.028, 1))):
        w = K.revolve(f'wheel_{i}', [(0, 0), (.009, 0), (.0125, .002), (.0125, .010), (0, .010)], d, 24)
        K.paint(w, o, lambda p, n: p.x*p.x+p.y*p.y < .0095**2 and n.z > .5)
        parts.append(K.move(w, (x, s*.027, .0125), (-90*s, 0, 0)))
    return [K.gather('orange_toy_car', parts)]


def _towel(path):
    """White tea towel, thin red double stripes and one broad red field; one repeat is 32 cm."""
    n = 1024
    y, x = np.mgrid[0:n, 0:n]*.32/n
    ribs = .93+.07*np.sin(2*pi*x/.008)
    red = ((y % .032) < .0035) | ((y % .032 > .0055) & (y % .032 < .0080))
    red = np.where(red, .75, 0)
    red = np.maximum(red, np.where((y > .250) & (y < .300), .85, 0))
    c = T._mix((.88, .87, .85), np.array((.66, .26, .27)), red)*ribs[..., None]
    return T._save(path, c*(.96+.06*T._noise(n, n, (40, 40), 5))[..., None])


TOWEL = (([(.735, -.028), (.63, -.010), (.560, .020), (.605, .14), (.598, .30), (.615, .44), (.70, .47), (.765, .44), (.767, .24), (.760, .14), (.742, .05)],
          (.68, .20), .060, 4),)


@K.model
def rolltop_desk_things():
    """What lies on the roll-top desk and in it and is not touched, in the desk's frame."""
    white, black = K.material('rolltop_sheet', (.90, .92, .95), .8), K.material('rolltop_black', (.05, .05, .055), .4)
    cream = K.material('rolltop_pages', (.86, .82, .70), .9)
    cover, dark = K.material('rolltop_cover', (.84, .80, .72), .6), K.material('rolltop_cover_dark', (.09, .09, .11), .5)
    purple = K.material('rolltop_spine', (.36, .22, .50), .5)
    grey, lime = K.material('rolltop_remote', (.13, .13, .16), .4), K.material('rolltop_ball', (.66, .80, .16), .9)
    straw, green = K.material('rolltop_straw', (.76, .62, .34), .9), K.material('rolltop_crayons', (.06, .45, .28), .6)
    parts = [K.extrude('sheet', [(.4071, -.2584), (.4744, -.458), (.736, -.396), (.665, -.193)], .0002, .0010, white)]
    # paperback, the remote on the sheet's corner
    parts.append(K.extrude('book', [(.578, -.114), (.562, -.190), (.741, -.229), (.770, -.130)], .0002, .0150, cream))
    parts.append(K.extrude('book_cover', [(.578, -.114), (.562, -.190), (.741, -.229), (.770, -.130)], .0152, .0158, cover))
    parts.append(K.extrude('book_print', [(.652, -.143), (.645, -.190), (.735, -.212), (.750, -.150)], .0160, .0163,
                           K.material('rolltop_print', (.58, .42, .36), .7)))
    parts.append(K.extrude('book_picture', [(.602, -.135), (.594, -.172), (.632, -.181), (.640, -.143)], .0160, .0163,
                           K.material('rolltop_picture', (.32, .17, .13), .7)))
    parts.append(K.extrude('remote', [(.507, -.172), (.6388, -.3165), (.6738, -.2915), (.541, -.119)], .0165, .0290, grey, .004, 2))
    for i in range(5):
        for j in range(3):
            f, s = .15+.15*i, .25+.25*j
            p = np.array([.507, -.172])*(1-f)*(1-s)+np.array([.6388, -.3165])*f*(1-s)+np.array([.6738, -.2915])*f*s+np.array([.541, -.119])*(1-f)*s
            parts.append(K.move(K.revolve(f'key_{i}{j}', [(0, 0), (.004, 0), (.0036, .0012), (0, .0014)], K.material('rolltop_key', (.48, .49, .56), .5), 12),
                                (*p, .0291)))
    # fat paperback on the middle cubby's floor, ball on the right shelf
    parts.append(K.box('fat_book', (.752, -.118, .1592), (.890, .040, .1950), cream))
    parts.append(K.box('fat_cover', (.750, -.119, .1952), (.892, .041, .1962), dark))
    parts.append(K.box('fat_spine', (.752, .0402, .1592), (.890, .0412, .1950), purple))
    parts.append(K.move(K.revolve('ball', [(0, -.0321)]+[(.0321*cos(radians(a)), .0321*sin(radians(a))) for a in range(-75, 76, 15)]+[(0, .0321)], lime, 32),
                        (.822, -.360, .2768)))
    # the striped towel, thrown down
    from models.lab_tableware import Heap
    linen = K.material('rolltop_towel', rough=.95, image=_towel(K.TEX/'rolltop_towel.jpg'))
    for i, (outline, mid, h, seed) in enumerate(TOWEL):
        ob = Heap(outline, mid, h, seed, 6).mesh(f'towel_{i}', linen)
        K.fit_uv(ob, (.2, -.1), (.52, .22))
        parts.append(ob)
    # on the roof: crayons, hat, lamp's foot, keyboard
    parts.append(K.box('crayons', (.80, .000, .4242), (.86, .075, .530), green, .001, 1))
    parts.append(K.box('crayons_front', (.7985, .008, .432), (.7998, .067, .500), K.material('rolltop_crayon_label', (.92, .74, .10), .6)))
    parts.append(K.move(K.revolve('hat', [(0, .110), (.060, .108), (.082, .090), (.088, .030), (.095, .026), (.165, .034),
            (.168, .030), (.095, .010), (.080, .0002), (0, .0002)], straw, 48), (.850, -.250, .4242)))
    parts.append(K.box('keyboard', (.88, -.570, .4242), (1.02, -.425, .446), black, .003, 2))
    parts.append(K.move(K.revolve('lamp_foot', [(0, 0), (.090, 0), (.090, .018), (.070, .034), (0, .040)], black, 40), (.935, .120, .4242)))
    parts.append(K.sweep('lamp_neck', K.smooth([(.935, .120, .4644), (.940, .110, .62), (.930, .160, .74), (.900, .240, .77)], 6), K.circle(.006, 10), black))
    return parts


@K.model
def white_study(ground=-.745):
    """Room around the roll-top desk: white walls, grey carpet, a lamp shade, a framed picture, a striped bed behind the arm."""
    wall, carpet = K.material('rolltop_study_wall', (.80, .80, .79), .9), K.material('rolltop_carpet', (.34, .32, .31), .95)
    parts = [K.box('floor', (-2.2, -2.3, ground-.05), (1.30, 2.0, ground), carpet),
             K.box('wall_desk', (1.125, -2.3, ground+.0002), (1.20, 2.0, 1.55), wall),
             K.box('wall_left', (-2.2, 1.90, ground+.0002), (1.1248, 2.0, 1.55), wall),
             K.box('wall_right', (-2.2, -2.3, ground+.0002), (1.1248, -2.2, 1.55), wall),
             K.box('wall_back', (-2.28, -2.3, ground+.0002), (-2.2002, 2.0, 1.55), wall),
             K.box('ceiling', (-2.28, -2.3, 1.5502), (1.20, 2.0, 1.60), wall)]
    lamp = K.material('panel_light', (1., .98, .95), .5, emit=9.)
    parts += [K.box(f'lamp_{i}', (x, y, 1.52), (x+.60, y+.60, 1.5500),
                    lamp) for i, (x, y) in enumerate(((-.25, -.40), (-.45, .75), (-1.55, -.35), (-.45, -1.60)))]
    frame = K.material('rolltop_frame', (.50, .51, .54), .5)
    parts += [K.box('frame', (1.100, -1.18, .60), (1.1248, -.40, 1.25), frame, .004, 2),
              K.box('mat', (1.0985, -1.12, .66), (1.0998, -.46, 1.19), K.material('rolltop_mat', (.80, .82, .82), .9)),
              K.box('art', (1.097, -1.00, .76), (1.0983, -.58, 1.09), K.material('rolltop_art', (.52, .60, .72), .9))]
    parts.append(K.move(K.revolve('shade', [(.150, 0), (.190, 0), (.150, .30), (.110, .30)], K.material('rolltop_shade', (.93, .93, .92), .9), 40),
                        (.86, -.86, .20)))
    parts.append(K.move(K.revolve('shade_pole', [(0, 0), (.14, 0), (.14, .02), (.012, .03), (.012, .95), (0, .95)],
                                  K.material('rolltop_black', (.05, .05, .055), .4), 24), (.86, -.86, ground+.0002)))
    stripe = K.material('rolltop_blanket', (.38, .45, .54), .95)
    parts += [K.box('bed', (-.60, -2.10, ground+.0002), (.62, -1.20, ground+.42), stripe, .04, 3),
              K.box('pillow', (-.30, -1.95, ground+.4202), (.20, -1.45, ground+.55), K.material('rolltop_pillow', (.78, .62, .10), .9), .05, 3)]
    return parts
