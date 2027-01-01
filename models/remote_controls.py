"""Remote control with its battery cover off, AAA cells, screwdriver, a film booth."""
from math import cos, pi, sin

from models import kit as K

Y0, Y1, CELL, FLOOR, RIM = .0165, .0655, .0054, .0060, .0175    # compartment: its two end walls, middle of a cell from the middle line, floor and rim over the table
NUB, FREE = .0010, .0035                                 # contact plate with its dimple; coil between wall and cell when loaded


def _shell(name, dark, tin, half, low, high, wall=.0028):
    """Remote lying on its keys, compartment upwards at the +y end. Two coils on slides, two contact plates."""
    parts = [K.box('front', (-half, low, 0), (half, high, FLOOR), dark, .0015, 3),
             K.box('shut_half', (-half, low, FLOOR+.0001), (half, Y0-.0030, .0190), dark, .0030, 4),
             K.box('wall_low', (-half+.001, Y0-.0029, FLOOR+.0001), (half-.001, Y0, RIM-.0010), dark, .0004, 1),
             K.box('wall_high', (-half, Y1, FLOOR+.0001), (half, high, RIM), dark, .0008, 2)]
    for s in (-1, 1):
        a, b = sorted((s*half, s*(half-wall)))
        parts.append(K.box(f'side_{s+1}', (a, Y0+.0001, FLOOR+.0001), (b, Y1-.0001, RIM), dark, .0006, 2))
        c, d = sorted((s*(half-wall-.0001), s*(half-wall-.0024)))     # the ledge that keeps a cell from rolling away
        parts.append(K.box(f'ledge_{s+1}', (c, Y0+.004, FLOOR+.0001), (d, Y1-.004, FLOOR+.0030), dark, .0004, 1))
    for n, s, y, d in (('plate_right', 1, Y1, -1), ('plate_left', -1, Y0, 1)):
        a, b = sorted((y+d*.0001, y+d*.0004))
        parts.append(K.box(n, (s*CELL-.0030, a, FLOOR+.0002), (s*CELL+.0030, b, RIM-.0025), tin, .0001, 1))
        parts.append(K.move(K.revolve(n+'_dimple', [(0, 0), (.0016, 0), (.0012, NUB-.00055), (0, NUB-.00045)], tin, 16),
                            (s*CELL, y+d*.00045, FLOOR+.00525), (-90*d, 0, 0)))
    joints = {}
    for n, s, y, d in (('spring_right', 1, Y0, 1), ('spring_left', -1, Y1, -1)):
        turns = []
        for k in range(3):                               # the last turn touches the cell; those behind it go into the wall as it is pressed
            r = .00300+.00045*k
            turns.append(K.move(K.revolve(f'{n}_{k}', [(r+.00040*cos(a*pi/4), -.0004-.0011*k+.00040*sin(a*pi/4)) for a in range(8)], tin, 24),
                                (s*CELL, y+d*FREE, FLOOR+.00525), (-90*d, 0, 0)))
        parts.append(K.group(n, turns))
        joints[n] = dict(joint='slide', axis=[0., -1.*d, 0.], limits=[0., .0050], q0=.0020)
    return parts, joints


@K.model
def black_tv_remote():
    return _shell('black', K.material('espresso_remote', (.045, .045, .050), .45), K.material('nickel', (.62, .60, .56), .3, .85), .0180, -.0700, .0690)


@K.model
def remote_cell(rgb=(.93, .40, .05)):
    """AAA cell along y, its middle at the origin, button end towards +y: 10.5 x 44.5 mm."""
    wrap, end = K.material(f'espresso_wrap_{round(100*rgb[0])}', rgb, .35), K.material('espresso_cell_end', (.06, .06, .06), .4)
    steel = K.material('nickel', (.62, .60, .56), .3, .85)
    r = .00525
    c = K.revolve('cell', [(0, -.02225), (.0034, -.02225), (r-.0004, -.0220), (r, -.0216), (r, .0170), (r, .0209),
                           (r-.0004, .0213), (.0021, .02135), (.0019, .0220), (.0016, .02225), (0, .02225)], wrap, 28)
    K.paint(c, end, lambda m, n: m.z > .0165 and n.z < .8)
    K.paint(c, steel, lambda m, n: m.z < -.0217 or m.z > .0211)
    return [K.move(c, (0, 0, 0), (-90, 0, 0))]


@K.model
def remote_screwdriver(r=.0120, grip=.082, shaft=.078, wide=.0040, thin=.0006):
    """Slotted screwdriver along z, its tip at z = 0, the flat of the blade towards y; tip 4 x .6 mm."""
    yellow, black = K.material('espresso_yellow', (.92, .56, .03), .35), K.material('espresso_grip_end', (.05, .05, .055), .5)
    steel = K.material('espresso_steel', (.60, .60, .60), .3, 1.)
    def ring(z, a, b, n=16):
        return [(a*cos(2*pi*(k+.5)/n), b*sin(2*pi*(k+.5)/n), z) for k in range(n)]
    s = shaft
    blade = K.loft('blade', [[(x*wide/2, y*thin/2, 0) for x, y in ((-1, -1), (-.6, -1), (-.2, -1), (.2, -1), (.6, -1),
                               (1, -1), (1, -.3), (1, .3), (1, 1), (.6, 1), (.2, 1), (-.2, 1), (-.6, 1), (-1, 1), (-1, .3),
                               (-1, -.3))],
                             [(x*wide/2, y*.0011/2, .006) for x, y in ((-1, -1), (-.6, -1), (-.2, -1), (.2, -1), (.6, -1),
                               (1, -1), (1, -.3), (1, .3), (1, 1), (.6, 1), (.2, 1), (-.2, 1), (-.6, 1), (-1, 1), (-1, .3),
                               (-1, -.3))],
                             ], steel)
    rod = K.revolve('rod', [(0, .0061), (.0012, .0061), (.0020, .012), (.0020, s), (0, s)], steel, 16)
    neck = K.revolve('neck', [(0, s+.0001), (.0060, s+.0001), (.0075, s+.012), (.0078, s+.0165), (0, s+.0165)], black, 24)
    def hexa(z, a):                                      # six flats, one of them towards +x: the jaws find hold on them (on two edges the driver would turn in the jaws)
        return [(a*(1-.06*cos(6*2*pi*k/36))*cos(2*pi*k/36), a*(1-.06*cos(6*2*pi*k/36))*sin(2*pi*k/36), z) for k in range(36)]
    b = s+.0166
    grip_ = K.loft('grip', [hexa(b, .0085), hexa(b+.004, .0112), hexa(b+.012, r*.93), hexa(b+.030, r), hexa(b+.073, r),
                            hexa(b+grip-.006, r*.90), hexa(b+grip-.003, r*.70), hexa(b+grip, r*.35)], yellow)
    return [blade, rod, neck, grip_]


@K.model
def white_tv_remote():
    """A second remote with blue cells, all in one: it only lies there."""
    white, blue = K.material('espresso_remote_w', (.84, .84, .83), .4), K.material('espresso_wrap_blue', (.03, .22, .72), .35)
    grey = K.material('espresso_label', (.55, .55, .55), .7)
    parts = [K.box('body', (-.022, -.075, 0), (.022, .012, .021), white, .004, 4),
             K.box('front', (-.022, .0121, 0), (.022, .072, .006), white, .002, 2),
             K.box('end', (-.022, .066, .0061), (.022, .072, .0185), white, .001, 2)]
    parts += [K.box(f'side_{s+1}', (min(s*.022, s*.0135), .0122, .0061), (max(s*.022, s*.0135), .0659, .0185), white, .001, 2) for s in (-1, 1)]
    parts += [K.move(K.revolve(f'cell_{s+1}', [(0, -.0222), (.0052, -.0222), (.0052, .0213), (.0019, .0214), (.0019, .0222), (0, .0222)], blue, 24),
                     (s*.0055, .039, .0115), (-90, 0, 0)) for s in (-1, 1)]
    return parts+[K.box('label', (-.011, -.066, .0211), (.011, -.044, .0212), grey)]


@K.model
def grey_booth(glow=8.):
    """Bench with a grey stone top, white walls, a pink shelf with a mug, a blue mug, z = 0 the stone."""
    stone = K.material('espresso_stone', rough=.35, image=K.TEX/'table_stone.jpg')
    wall, rail = K.material('espresso_panel', (.80, .80, .84), .5), K.material('espresso_rail', (.55, .56, .57), .35, .8)
    lamp = K.material('espresso_lamp_e', (1., .98, .95), .8, emit=glow)
    pink, wood = K.material('espresso_pink', (.93, .47, .46), .4), K.material('espresso_post', (.72, .55, .36), .6)
    cup, tan = K.material('espresso_blue_mug', (.36, .60, .70), .3), K.material('espresso_tan_mug', (.55, .47, .36), .4)
    floor = K.material('espresso_floor_e', (.42, .43, .45), .7)
    top = K.box('stone', (-.50, -.36, -.02), (.50, .44, 0), stone, .002, 2)
    K.box_uv(top, .9)
    parts = [top, K.box('frame', (-.48, -.34, -.75), (.48, .42, -.0201), rail),
             K.box('floor', (-2., -2., -.80), (2., 2., -.7501), floor),
             K.box('back', (-.55, .4405, -.02), (.55, .455, .75), wall),
             K.box('ceiling', (-2., -2., 1.5), (2., 2., 1.55), wall)]
    parts += [K.box(f'room_{i}', a, b, wall) for i, (a, b) in enumerate((((-2.05, -2., -.8), (-2., 2., 1.5)),
            ((2., -2., -.8), (2.05, 2., 1.5)), ((-2., 2., -.8), (2., 2.05, 1.5)), ((-2., -2.05, -.8), (2., -2., 1.5))))]
    parts += [K.box(f'lamp_{i}', (x, y, 1.48), (x+.7, y+.4, 1.495), lamp) for i, (x, y) in enumerate(((-.9, -.7), (.3, -.7), (-.3, .3)))]
    x, y = .28, .28
    for i, z in enumerate((.0002, .095, .190)):
        parts.append(K.move(K.extrude(f'shelf_{i}', K.rounded_rect((-.15, -.062), (.15, .062), .060, 10), 0, .012, pink, .002, 2), (x, y, z), (0, 0, -24)))
        if i:
            parts += [K.move(K.revolve(f'post_{i}_{k}', [(0, 0), (.009, 0), (.009, .0825), (0, .0825)], wood, 20),
                             (x+s*.115*cos(-.419), y+s*.115*sin(-.419), .0123+.095*(i-1))) for k, s in enumerate((-1, 1))]
    def mug(n, m, r, h, x, y, z):
        return K.move(K.revolve(n, [(0, 0), (r-.002, 0), (r, .003), (r, h), (r-.003, h), (r-.004, .006), (0, .006)], m, 40), (x, y, z))
    return parts+[mug('blue_mug', cup, .036, .092, -.24, .10, .0002), mug('tan_mug', tan, .042, .085, .33, .255, .2023)]
