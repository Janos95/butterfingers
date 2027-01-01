"""Things of DROID's TRI recordings 52ca9b6a of 13 to 15 November 2023: the white corner kitchen with walnut drawers beside the fridge."""
from math import cos, pi, sin

import numpy as np

from models import kit as K
from models import textures as T
from models.tableware import _walnut


from math import ceil

def _fine(line, step=.004):
    out = [line[0]]
    for a, b in zip(line, line[1:]):
        n = max(1, ceil(((b[0]-a[0])**2+(b[1]-a[1])**2)**.5/step-1e-6))
        out += [(a[0]+(b[0]-a[0])*k/n, a[1]+(b[1]-a[1])*k/n) for k in range(1, n+1)]
    return out

def _grid(ob, step=.0045, axes='xyz'):
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for i in ('xyz'.index(c) for c in axes):
        lo, hi = (f(v.co[i] for v in bm.verts) for f in (min, max))
        n = ceil((hi-lo)/step)
        for k in range(1, n):
            at, normal = [0, 0, 0], [0, 0, 0]
            at[i], normal[i] = lo+(hi-lo)*k/n, 1
            bmesh.ops.bisect_plane(bm, geom=[*bm.verts, *bm.edges, *bm.faces], dist=1e-5, plane_co=at, plane_no=normal)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


def _handle(name, y0, y1, z, mat, back=.033, thick=.008, tall=.012, leg=.026):
    """Flat black bow: two legs and a bar, in front (-x) of the plane x = 0, one closed solid. Its bar has mesh points every 5 mm."""
    out = [(0, y0), (0, y0+leg), (-back, y0+leg), (-back, y1-leg), (0, y1-leg), (0, y1), (-back-thick, y1), (-back-thick, y0)]
    return K.extrude(name, out[::-1], z-tall/2, z+tall/2, mat, .0008, 1)


@K.model
def cup_kitchen(beside=0.):
    """White L-shaped counter with a microwave, walnut fronts with black bows, the grey side of the fridge at its right end. The counter's top is z = 0, its front corner beside the fridge the origin;
    x points to the wall behind, y along the front edge to the inner corner. The top drawer beside the inner corner slides out along -x by up to .36 m; everything else is fixed.
    `beside`: how far the next drawer stands open."""
    white, front, black, box, dark = (K.material('nook_quartz', (.90, .90, .905), .28),
            K.material('nook_walnut', rough=.5, image=_walnut(K.TEX/'nook_walnut.jpg')),
            K.material('nook_bow', (.035, .033, .035), .35),
                                      K.material('nook_drawer', (.88, .88, .87), .45), K.material('nook_carcass', (.20, .13, .10), .6))
    grey, steel = K.material('nook_fridge', (.36, .37, .40), .45), K.material('nook_steel', (.62, .61, .60), .32, .8)
    glass, rail = K.material('nook_glass', (.03, .03, .032), .12), K.material('nook_rail', (.06, .06, .065), .4, .5)
    wall, plug = K.material('nook_wall', (.86, .86, .87), .8), K.material('nook_plug', (.93, .93, .93), .4)
    d, inner, end, low = .610, 1.164, 1.784, -.90
    parts = [K.extrude('counter', [(0, 0), (d-.0002, 0), (d-.0002, end-.0002), (-1.60, end-.0002), (-1.60, inner), (0, inner)], -.042, 0, white, .0015, 2),
             K.box('splash_x', (d-.013, .0002, .0001), (d-.0003, end-.0134, .095), white, .001, 1),
             K.box('splash_y', (-1.60, end-.013, .0001), (d-.0003, end-.0003, .095), white, .001, 1)]
    skin = lambda n, lo, hi: K.box_uv(K.box(n, lo, hi, front, .0008, 1), .60)
    # the drawer beside the corner runs in its own hole
    body = K.box('carcass', (.0185, .004, low+.10), (d-.002, inner+.018, -.0425), dark)
    K.cut(body, K.box('hole', (.0, .764, -.180), (.575, 1.112, -.050), dark))
    K.cut(body, K.box('hole_2', (.0, .386, -.180), (.575, .729, -.050), dark))
    parts += [body, K.box('carcass_left', (-1.59, inner+.0185, low+.10), (d-.002, end-.002, -.0425), dark),
              K.box('toe', (.06, .004, low+.0002), (d-.002, inner+.05, low+.0998), dark),
              K.box('toe_left', (-1.59, inner+.06, low+.0002), (.0598, end-.002, low+.0998), dark)]
    for i, (z0, z1, at) in enumerate(((-.187, -.046, -.112), (-.342, -.190, -.267), (-.492, -.345, -.414), (low+.105, -.495, -.570))):
        parts += [skin(f'front_{i+1}', (0, .006, z0), (.0183, .367, z1)), K.move(_handle(f'bow_{i+1}', .090, .300, at, black), (-.0002, 0, 0))]
    for i, (a, b) in enumerate(((.370, .745), (.748, 1.128))):
        parts.append(skin(f'door_{i}', (0, a, low+.105), (.0183, b, -.190)))
        parts.append(K.move(_handle(f'door_bow_{i}', -.105, .105, 0, black), (-.0002, .697 if i == 0 else .798, -.345), (90, 0, 0)))
    parts += [skin('filler', (0, 1.131, low+.105), (.0183, inner+.018, -.046))]
    # the other leg: a drawer over a door, the dishwasher
    parts += [skin('left_filler', (-.024, inner, low+.105), (-.0005, inner+.0183, -.046)),
              skin('left_front', (-.402, inner, -.187), (-.027, inner+.0183, -.046)),
              skin('left_door', (-.402, inner, low+.105), (-.027, inner+.0183, -.190)),
              K.move(_handle('left_bow', -.105, .105, 0, black), (-.250, inner-.0002, -.112), (0, 0, 90)),
              K.box('washer', (-1.005, inner-.012, low+.10), (-.405, inner+.0183, -.046), glass, .004, 2),
              skin('left_front_2', (-1.59, inner, low+.105), (-1.008, inner+.0183, -.046))]
    # on the counter: a turntable with two lids, a box, a plant, a paper roll
    paper, green = K.material('nook_paper', (.90, .90, .89), .75), K.material('nook_plant', (.12, .30, .10), .7)
    parts += [K.move(K.revolve('turntable',
                               [(0, .0002), (.10, .0002), (.10, .010), (.225, .012), (.233, .016), (.233, .026), (.228, .028), (0, .028)],
                               paper, 64), (-.710, 1.545, 0)), K.move(K.revolve('turntable_mat',
                               [(0, .0282), (.214, .0282), (.214, .0300), (0, .0300)], black, 64), (-.710, 1.545, 0))]
    parts += [K.move(K.revolve(f'cup_lid_{i}',
                               [(0, .0302), (.046, .0302), (.047, .033), (.043, .037), (.041, .046), (.036, .046), (.035, .041), (0, .041)],
                               paper, 40), (x, y, 0)) for i, (x, y) in enumerate(((-.651, 1.557), (-.692, 1.444)))]
    parts += [K.move(K.box('napkin_box', (-.085, -.105, .0002), (.085, .105, .130), paper, .003, 2), (-.165, 1.600, 0), (0, 0, 25)),
              K.move(K.revolve('paper_roll', [(0, .0002), (.052, .0002), (.052, .260), (.020, .260), (.020, .250), (0, .250)], paper, 40), (.130, 1.390, 0)),
              K.move(K.revolve('plant_pot', [(0, .0002), (.030, .0002), (.040, .075), (.035, .075), (.034, .065), (0, .065)], paper, 32), (.190, 1.580, 0))]
    for i in range(26):
        w, h = 2.4*i, .20+.05*((i*7) % 5)/4
        lean = .010+.045*((i*3) % 7)/6
        parts.append(K.move(K.extrude(f'leaf_{i}',
                                      [(0, .0655), (.003, .0655), (.0035+lean*.5, .15), (.001+lean, h), (lean*.5, .15)][::1],
                                      -.0012, .0012, green, axes='xzy'), (.190+.012*cos(w), 1.580+.012*sin(w), 0), (0, 0,
                                      w*180/pi)))
    # microwave
    parts += [K.box('oven', (.268, .045, .014), (.568, .646, .288), K.material('nook_oven', (.13, .125, .12), .4, .4), .003, 2),
              K.box('oven_front', (.254, .043, .015), (.2678, .648, .288), steel, .002, 2),
              K.box('oven_window', (.2525, .195, .055), (.2538, .625, .245), glass), K.box('oven_keys', (.2525, .055, .075), (.2538, .165, .245), glass)]
    parts += [K.revolve(f'oven_foot_{i}', [(0, .0001), (.012, .0001), (.012, .0138), (0, .0138)], black, 16) for i in range(4)]
    for p, (x, y) in zip(parts[-4:], ((.29, .08), (.29, .61), (.54, .08), (.54, .61))):
        K.move(p, (x, y, 0))
    # fridge: its grey side stands against the counter's end
    parts += [K.box('fridge', (-.277, -.93, low+.03), (d-.02, -.006, .92), grey, .004, 2),
              K.box('fridge_low', (-.345, -.93, low+.05), (-.2772, -.008, -.215), steel, .006, 2),
              K.box('fridge_high', (-.345, -.93, -.205), (-.2772, -.008, .92), steel, .006, 2)]
    parts += [K.box('fridge_base', (-.22, -.90, low+.0002), (d-.05, -.03, low+.0298), black)]
    parts += [K.box('socket', (d-.0062, .665, .115), (d-.0002, .745, .235), plug, .001, 1),
              K.box('socket_2', (d-.0062, 1.247, .118), (d-.0002, 1.322, .238), plug, .001, 1)]
    # room
    tile = K.material('nook_floor', rough=.45, image=T.concrete(K.TEX/'nook_floor.jpg'))
    x0, y0, top = -2.7, -2.4, 1.55
    parts += [K.box_uv(K.box('floor', (x0, y0, low-.08), (d+.1, end+.1, low), tile), 1.2),
              K.box('wall_x', (d, y0, low+.0002), (d+.1, end+.1, top), wall),
              K.box('wall_y', (x0, end, low+.0002), (d-.0002, end+.1, top), wall),
              K.box('wall_far', (x0-.1, y0, low-.08), (x0-.0002, end+.1, top), wall),
              K.box('wall_right', (x0, y0-.1, low-.08), (d+.1, y0-.0002, top), K.material('nook_hall', (.12, .12, .14), .7)),
              K.box('ceiling', (x0-.1, y0-.1, top+.0002), (d+.1, end+.1, top+.08), wall),
              K.box('window', (-1.45, end-.012, .150), (.250, end-.0002, 1.15), K.material('nook_window', (.93, .96, 1.), .3, emit=2.0)),
              K.box('window_low', (-1.50, end-.030, .118), (.30, end-.0002, .1498), white)]
    def drawer(name, y0, y1):
        """Drawn shut: one closed solid of panel, bow, box and black rails."""
        whole = skin(name, (0, y0, -.187), (.0183, y1, -.046))
        tray = K.box('tray', (.0181, y0+.024, -.172), (.470, y1-.024, -.088), box)
        K.cut(tray, K.box('hollow', (.0301, y0+.036, -.164), (.458, y1-.036, 0), box))
        rails = [K.box(f'rail_{i}', (.0181, a, -.176), (.470, a+.0064, -.156), rail) for i, a in enumerate((y0+.0178, y1-.0242))]
        for p in (_handle('bow', (y0+y1)/2-.105, (y0+y1)/2+.105, -.112, black), tray, *rails):
            whole = K.join(whole, p)
        whole.name = name
        return whole
    parts.append(K.move(drawer('unit', .370, .745), (-beside, 0, 0)))
    whole = drawer('drawer', .748, 1.128)
    return K.cut_up(parts)+[whole], dict(drawer=dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .36], q0=0.))


@K.model
def cup_bin(length=.260, depth=.122, r=.045, top=.2105):
    """Steel bin for coffee capsules with a flat dark lid; its middle is the origin, its front looks to +x. The lid turns on the back edge up to 108 degrees; its tab stands out 5 mm over the front, a finger lifts it there."""
    steel, dark, bag, line, paper = (K.material('nook_bin_steel', (.50, .49, .47), .30, .85),
            K.material('nook_bin_lid', (.17, .175, .19), .55), K.material('nook_bag', (.50, .62, .36), .6),
                                     K.material('nook_groove', (.05, .05, .05), .5), K.material('nook_label', (.80, .81, .78), .7))
    ring = lambda d, z, q=10: [(x, y, z) for x, y in K.rounded_rect((-depth/2+d, -length/2+d), (depth/2-d, length/2-d), r-d, q)]
    body = K.loft('bin',
                  [ring(.002, 0), ring(0, .002), ring(0, .162), ring(.0012, .1625), ring(.0012, .1650), ring(0, .1655), ring(0, top-.0008), ring(.0008, top)],
                  steel)
    K.cut(body, K.loft('inside', [ring(.0045, .006), ring(.0045, top+.01)], bag))
    hinge = (-.0605, 0, top+.0012)
    lid = K.extrude('lid', K.rounded_rect((-.0605, -length/2+.003), (.0570, length/2-.003), r-.003, 10), top+.0004, top+.0058, dark, .0008, 1)
    tab = _grid(K.box('tab', (.040, -.048, top+.0006), (.0665, .048, top+.0052), dark, .0010, 1), .005, 'xy')
    lid = K.move(K.join(lid, tab), tuple(-c for c in hinge))
    lid.name, lid.location = 'lid', hinge
    label = K.box('label', (.0612, -.075, .130), (.0616, .085, .146), paper)
    return [body, label, lid], dict(lid=dict(joint='hinge', axis=[0., -1., 0.], limits=[0., 1.885], q0=0.))


@K.model
def cup_nook(ground=-.70):
    """Bright counter under a window with a coffee machine, a stand of paper cups, a wire stand and capsules; the capsule bin's middle is the origin, z = 0 the counter. All fixed."""
    white, wall, steel, dark, black, wood = (K.material('nook_quartz', (.90, .90, .905), .28),
            K.material('nook_cream', (.80, .77, .70), .8), K.material('nook_steel', (.62, .61, .60), .32, .8),
            K.material('nook_machine', (.10, .10, .11), .45),
                                              K.material('nook_black', (.03, .03, .035), .4),
                                              K.material('nook_bamboo', rough=.45, image=T.wood(K.TEX/'nook_bamboo.jpg')))
    walnut = K.material('nook_walnut', rough=.5, image=_walnut(K.TEX/'nook_walnut.jpg'))
    floor = K.material('nook_floor', rough=.45, image=T.concrete(K.TEX/'nook_floor.jpg'))
    cup, sky = K.material('nook_cup', (.86, .85, .80), .6), K.material('nook_window', (.80, .86, .95), .3, emit=1.6)
    pod, green = K.material('nook_pod', (.45, .42, .38), .4), K.material('nook_plant', (.12, .30, .10), .7)
    orange = K.material('nook_snack', (.85, .35, .08), .5)
    front, back, y0, y1 = .410, -.690, -1.90, 1.95
    slab = K.box('counter', (back+.0002, y0+.0002, -.040), (front, y1-.0002, 0), white, .0015, 2)
    K.cut(slab, K.box('chute', (.089, -.146, -.1), (.243, .126, .1), black))
    parts = [slab, K.box('splash', (back+.0002, y0+.0002, .0001), (back+.013, y1-.0002, .100), white, .001, 1),
             K.box('counter_2', (front+.0002, y0+.0002, -.040), (2.2, -1.205, 0), white, .0015, 2),
             K.box('chute_floor', (.085, -.150, -.32), (.247, .130, -.30), black)]
    for n, a, b in (('a', (.077, -.158), (.0885, .138)), ('b', (.2435, -.158), (.255, .138)),
                    ('c', (.0887, -.158), (.2433, -.1465)), ('d', (.0887, .1265), (.2433, .138))):
        parts.append(K.box(f'chute_{n}', (*a, .0002), (*b, .0022), steel, .0006, 1))
    # dark cupboards below
    skin = lambda n, lo, hi: K.box_uv(K.box(n, lo, hi, walnut, .001, 1), .60)
    parts += [skin('cupboard', (.380, -1.20, ground+.09), (.398, y1-.001, -.042)),
              skin('cupboard_2', (.40, -1.245, ground+.09), (2.19, -1.227, -.042)),
              K.box('toe', (.330, -1.28, ground+.0002), (.345, y1-.001, -.0405), black),
              K.box('toe_2', (.346, -1.60, ground+.0002), (2.19, -1.285, -.0405), black)]
    # coffee machine
    parts += [K.box('machine', (-.150, .158, .0002), (.010, .365, .325), dark, .006, 2),
              K.extrude('machine_foot', [(.0102, .160), (.105, .160), (.140, .205), (.140, .318), (.105, .363), (.0102, .363)], .0002, .032, dark, .003, 2),
              K.extrude('machine_plate', [(.030, .175), (.098, .175), (.128, .212), (.128, .311), (.098, .348), (.030, .348)], .0322, .0345, steel),
              K.extrude('machine_head', K.rounded_rect((.0102, .168), (.125, .355), .035, 8), .175, .300, steel, .006, 2)]
    # paper cups in a stand of bamboo, turned
    a = [.045, -.318]
    u, v = np.array([-.47, .8827]), np.array([-.8827, -.47])
    at = lambda s, t: tuple(np.array(a)+u*s+v*t)
    W, D = .175, .210
    quad = lambda s0, s1, t0, t1: [at(s0, t0), at(s1, t0), at(s1, t1), at(s0, t1)]
    parts += [K.extrude('cups_base', quad(0, W, 0, D), .0002, .012, wood, .002, 1),
              K.extrude('cups_back', quad(W-.010, W, 0, D-.0102), .0122, .450, wood, .001, 1),
              K.extrude('cups_side', quad(0, W, D-.010, D), .0122, .450, wood, .001, 1),
              K.extrude('cups_front', quad(W/2-.035, W/2+.030, 0, .010), .0122, .435, wood, .001, 1),
              K.extrude('cups_front_2', quad(0, .010, D/2-.045, D/2+.035), .0122, .435, wood, .001, 1)]
    ridge = [(0, 0)]+[q for i in range(28) for q in ((.029, .0105*i), (.0385, .0105*i+.0095), (.0395, .0105*i+.010))]+[(.034, .37), (0, .37)]
    for i, (s, t) in enumerate(((.045, .050), (.125, .155), (.045, .155), (.125, .050))):
        parts.append(K.move(K.revolve(f'cups_{i}', ridge, cup, 32), (*at(s, t), .0125)))
    # wire stand for paper rolls
    parts.append(K.revolve('roll_ring', [(.068, .0002), (.078, .0002), (.078, .007), (.068, .007)], black, 40))
    parts.append(K.box('roll_cross', (-.0679, -.004, .0003), (.0679, .004, .006), black))
    parts.append(K.revolve('roll_rod', [(0, .0062), (.0045, .0062), (.0045, .345), (0, .349)], steel, 16))
    for p in parts[-3:]:
        K.move(p, (.058, -.620, 0))
    # capsules on a carousel
    parts.append(K.move(K.revolve('capsule_foot', [(0, .0002), (.075, .0002), (.075, .008), (.02, .014), (.010, .02), (.010, .300), (0, .300)], black, 32),
                        (.09, .490, 0)))
    for i in range(20):
        w, z = 2*pi*(i % 5)/5+.3*(i//5), .045+.062*(i//5)
        parts.append(K.move(K.revolve(f'capsule_{i}', [(0, 0), (.0185, 0), (.0235, .040), (.0255, .042), (0, .043)], pod if i % 3 else steel, 16),
                            (.09+.024*cos(w), .490+.024*sin(w), z), (0, 90, w*180/pi)))
    # far things: a rack of snacks, a plant
    parts += [K.box('snack_rack', (.55, -1.66, .0002), (.90, -1.44, .30), black, .004, 1),
              K.box('snacks', (.57, -1.4398, .03), (.88, -1.425, .27), orange),
              K.revolve('pot', [(0, .0002), (.03, .0002), (.036, .055), (0, .055)], cup, 24),
              K.revolve('leaves', [(0, .0552), (.045, .070), (.050, .100), (.03, .125), (0, .130)], green, 14)]
    for p in parts[-2:]:
        K.move(p, (-.094, -1.13, 0))
    # room
    x1, top = 3.0, 1.75
    parts += [K.box_uv(K.box('floor', (back-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), floor), 1.2),
              K.box('wall_window', (back-.1, y0, ground+.0002), (back, y1, top), wall),
              K.box('wall_a', (back-.1, y0-.1, ground+.0002), (x1, y0-.0002, top), wall),
              K.box('wall_b', (back-.1, y1+.0002, ground+.0002), (x1, y1+.1, top), wall),
              K.box('wall_c', (x1+.0002, y0-.1, ground+.0002), (x1+.1, y1+.1, top), wall),
              K.box('ceiling', (back-.1, y0-.1, top+.0002), (x1+.1, y1+.1, top+.08), wall),
              K.box('window', (back+.0002, -1.45, .135), (back+.010, .300, 1.40), sky)]
    return parts


@K.model
def white_red_mug(r=.041, height=.108):
    """White mug, red inside, with a red handle towards +x."""
    white, red = K.material('nook_mug', (.88, .88, .87), .3), K.material('nook_red', (.62, .05, .04), .35)
    body = K.revolve('mug', _fine([(0, 0), (r-.006, 0), (r-.003, .003), (r, height-.001), (r-.0015, height)],
                                  .008)+[(r-.0040, height-.001), (r-.0060, .010), (r-.012, .006), (0, .006)], white, 48)
    grip = K.sweep('grip', K.smooth([(r-.004, 0, height-.022), (r+.012, 0, height-.018), (r+.027, 0, height-.035),
            (r+.027, 0, .042), (r+.012, 0, .024), (r-.0055, 0, .030)], 5), [(.0045*cos(2*pi*k/12),
            .0060*sin(2*pi*k/12)) for k in range(12)], red, (0, 1, 0))
    whole = K.join(body, grip)
    whole.name = 'mug'
    lining = K.revolve('lining', [(0, .0062), (r-.0125, .0062), (r-.0062, .0104), (r-.0042, height-.0015),
                                  (r-.0055, height-.0015), (r-.0075, .0112), (r-.0132, .0074), (0, .0074)], red, 48)
    return [whole, lining]


@K.model
def cup_nook_paper(r=.045, foot=.030, height=.118):
    """Paper cup with a rolled rim."""
    paper = K.material('nook_cup', (.86, .85, .80), .6)
    return [K.revolve('paper_cup', [(0, .004), (foot-.002, .004), (foot-.002, 0), (foot, 0), (r-.002, height-.004),
                                    (r, height-.003), (r, height), (r-.003, height), (r-.004, height-.004),
                                    (foot-.0025, .006), (0, .006)], paper, 48)]


@K.model
def cup_tongs(length=.235, spread=.080):
    """Black kitchen tongs lying flat, open, their joint at the origin, the ends towards +x."""
    m = K.material('cup_tongs', (.035, .035, .04), .5)
    out = [(-.008, -.012), (.030, -.016), (length, -spread/2-.010), (length+.004, -spread/2+.004),
           (length-.006, -spread/2+.010), (.045, 0), (length-.006, spread/2-.010), (length+.004, spread/2-.004),
           (length, spread/2+.010), (.030, .016), (-.008, .012)]
    return [K.extrude('tongs', out, 0, .014, m, .002, 2)]
