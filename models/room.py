"""Furniture and rooms. The tabletop is at z = 0, the floor below it."""
from math import cos, pi, sin

from models import kit as K, textures as T

GROUND = -.74


def ceiling(x0, x1, y0, y1, h):
    """Profiled steel: one folded sheet."""
    n, pitch = 28, (y1-y0)/28
    low, zig = [], [(0, 0), (.30, 0), (.38, .045), (.62, .045), (.70, 0)]
    for k in range(n):
        low += [(y0+(k+t)*pitch, h+z) for t, z in zig]
    low.append((y1, h))
    return K.extrude('ceiling', low+[(y1, h+.15), (y0, h+.15)], x0, x1, K.material('ceiling_steel', (.80, .82, .82), .6), axes='yzx')


def lamps(places, h):
    """Ceiling tubes, the light of the scene."""
    tube = K.material('light_tube', (1., .985, .95), .5, emit=22.)
    housing = K.material('light_housing', (.90, .90, .90), .5)
    parts = []
    for i, (x, y) in enumerate(places):
        parts += [K.box(f'housing_{i}', (x-.075, y-.62, h-.10), (x+.075, y+.62, h-.045), housing, .006, 2),
                  K.box(f'tube_{i}', (x-.055, y-.60, h-.112), (x+.055, y+.60, h-.0995), tube, .004, 2)]
    return parts


def shell(x0, x1, y0, y1, ground, h, wall, floor, t=.2, roof=True, floor_uv=0., wall_r=None, style='lab'):
    """Box room: floor, four walls, and optional flat ceiling (`style`: `'lab'`, `'tr'`, or `'plotter'`)."""
    fl = K.box('floor', (x0-t, y0-t, ground-.1), (x1+t, y1+t, ground), floor)
    parts = [K.box_uv(fl, floor_uv) if floor_uv else fl]
    if style == 'tr':
        walls = [('wall_f', (x1, y0, ground), (x1+t, y1, h), wall),
                 ('wall_b', (x0-t, y0, ground), (x0, y1, h), wall),
                 ('wall_l', (x0, y1, ground), (x1, y1+t, h), wall),
                 ('wall_r', (x0, y0-t, ground), (x1, y0, h), wall_r or wall)]
    elif style == 'plotter':
        walls = [('back', (x0, y1, ground), (x1, y1+t, h), wall),
                 ('near', (x0, y0-t, ground), (x1, y0, h), wall),
                 ('left', (x0-t, y0-t, ground), (x0, y1+t, h), wall),
                 ('right', (x1, y0-t, ground), (x1+t, y1+t, h), wall)]
    else:
        walls = [('wall_0', (x0-t, y0, ground), (x0, y1, h), wall),
                 ('wall_1', (x1, y0, ground), (x1+t, y1, h), wall),
                 ('wall_2', (x0-t, y0-t, ground), (x1+t, y0, h), wall),
                 ('wall_3', (x0-t, y1, ground), (x1+t, y1+t, h), wall)]
    parts += [K.box(n, lo, hi, m) for n, lo, hi, m in walls]
    if roof:
        parts.append(K.box('ceiling', (x0-t, y0-t, h), (x1+t, y1+t, h+.1), roof if roof is not True else wall))
    return parts


def box_room(x0, x1, y0, y1, g, h, floor, wall, light):
    """Floor (top at `g`), four walls, ceiling at `h` and two ceiling panels."""
    f, w = K.material('actuator_floor', floor, .9), K.material('actuator_wall', wall, .8)
    p = [K.box('floor', (x0-.1, y0-.1, g-.05), (x1+.1, y1+.1, g), f),
         K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.05), w),
         K.box('wall_n', (x0, y1, g+.0002), (x1, y1+.1, h-.0002), w),
         K.box('wall_s', (x0, y0-.1, g+.0002), (x1, y0, h-.0002), w),
         K.box('wall_e', (x1+.0002, y0-.1, g+.0002), (x1+.1, y1+.1, h-.0002), w),
         K.box('wall_w', (x0-.1, y0-.1, g+.0002), (x0-.0002, y1+.1, h-.0002), w)]
    lamp = K.material('actuator_lamp', (1., .98, .95), .5, emit=light)
    return p+[K.box(f'lamp_{i}', (x-.6, y-.6, h-.012), (x+.6, y+.6, h-.0004), lamp)
              for i, (x, y) in enumerate((((x0+x1)/2-.8, (y0+y1)/2-.4), ((x0+x1)/2+.8, (y0+y1)/2+.4)))]


def clothed_table(a, b, drop, cloth, corner_r=.020, leg_r=.015, leg_mat=None, ground=GROUND):
    """Rectangular table (`2a` by `2b`) under a draped tablecloth hanging `drop` m over the edge."""
    base = K.subdivide(K.rounded_rect((-a, -b), (a, b), corner_r, 6), .02)
    n, run, normal, along = len(base), 0., [], []
    for i, p in enumerate(base):
        q, s = base[i-1], base[(i+1) % n]
        l = ((s[0]-q[0])**2+(s[1]-q[1])**2)**.5
        normal.append(((s[1]-q[1])/l, -(s[0]-q[0])/l))
        along.append(run)
        run += ((s[0]-p[0])**2+(s[1]-p[1])**2)**.5
    waves, loops, flat = round(run/.15), [], []

    def ring(z, out, inset=0.):
        d = -z/drop
        w = [out-inset+d*(.008+.008*sin(2*pi*waves*s/run)) for s in along]
        loops.append([(p[0]+q[0]*k, p[1]+q[1]*k, z) for p, q, k in zip(base, normal, w)])
        flat.extend((p[0]+q[0]*(out-z), p[1]+q[1]*(out-z)) for p, q in zip(base, normal))
    steps = [-.0045-(drop-.0045)*k/6 for k in range(7)]
    ring(-.0018, -.0010)
    for z in steps:
        ring(z, .0040, .0016)
    for z in steps[::-1]:
        ring(z, .0040)
    ring(-.0012, .0030)
    ring(0, .0002)
    ob = K.loft('cloth', loops, cloth)
    uv = ob.data.uv_layers.new(name='UVMap').data
    for loop in ob.data.loops:
        x, y = flat[loop.vertex_index]
        uv[loop.index].uv = (x+a+drop)/(2*(a+drop)), (y+b+drop)/(2*(b+drop))
    white = K.material('table_white', (.82, .82, .81))
    parts = [ob, K.box('board', (-a+.004, -b+.004, -.026), (a-.004, b-.004, -.0019), white, .002, 2)]
    return parts+[K.box(f'leg_{i}{j}', (i*(a-.05)-leg_r, j*(b-.05)-leg_r, ground), (i*(a-.05)+leg_r, j*(b-.05)+leg_r, -.0261),
                        leg_mat or white, .003, 2) for i in (-1, 1) for j in (-1, 1)]


@K.model
def table(x0=-.44, x1=.46, y0=-.21, y1=.60, white=False):
    wood = K.material('birch', rough=.38, image=T.wood(K.TEX/'wood.jpg'))
    edge = K.material('abs_edge', (.80, .66, .48), .5)
    steel = K.material('leg_steel', (.33, .34, .35), .4, .6)
    if white:
        wood = edge = K.material('table_white', (.90, .92, .92), .32)
        steel = K.material('leg_white', (.88, .88, .87), .4)
    # Boat-shaped meeting table with softly bulging sides and rounded corners.
    cx, cy, hx, hy = (x0+x1)/2, (y0+y1)/2, (x1-x0)/2, (y1-y0)/2
    side = []
    for x, y in K.subdivide(K.rounded_rect((x0, y0), (x1, y1), .045, 8), .06):
        side.append((x+(x-cx)/hx*.016*(1-((y-cy)/hy)**2), y+(y-cy)/hy*.012*(1-((x-cx)/hx)**2)))
    top = K.extrude('table_top', side, -.025, 0, edge, .0015, 2)
    K.paint(top, wood, lambda c, n: n.z > .9)
    K.box_uv(top, .9)
    parts = [top]
    for i, (x, y) in enumerate(((x0+.09, y0+.09), (x1-.09, y0+.09), (x0+.09, y1-.09), (x1-.09, y1-.09))):
        parts.append(K.box(f'leg_{i}', (x-.02, y-.02, GROUND), (x+.02, y+.02, -.0251), steel, .003, 2))
    for i, y in enumerate((y0+.09, y1-.09)):
        parts.append(K.box(f'rail_{i}', (x0+.112, y-.012, -.07), (x1-.112, y+.012, -.0251), steel, .002, 2))
    return parts


@K.model
def round_table(r=.42):
    wood, edge = K.material('birch', rough=.38, image=T.wood(K.TEX/'wood.jpg')), K.material('abs_edge', (.80, .66, .48), .5)
    steel = K.material('leg_steel', (.33, .34, .35), .4, .6)
    top = K.extrude('table_top', K.circle(r, 128), -.025, 0, edge, .0015, 2)
    K.paint(top, wood, lambda c, n: n.z > .9)
    foot = [(0, GROUND), (.24, GROUND), (.24, GROUND+.006), (.20, GROUND+.012), (.034, GROUND+.022), (.030, GROUND+.030),
            (.030, -.040), (.034, -.032), (.13, -.0302), (.13, -.0251), (0, -.0251)]
    return [K.box_uv(top, .9), K.revolve('table_foot', foot, steel, 64)]


@K.model
def laid_table(x0=-.55, x1=.55, y0=-.37, y1=.37, drop=.17, runner=.08, flower=-.24):
    """A table under a checked cloth that hangs over its edge, with a printed runner along y at x = runner."""
    size = x1-x0+2*drop, y1-y0+2*drop
    cloth = K.material('tablecloth', rough=.9, image=T.tablecloth(K.TEX/'tablecloth.jpg', size, runner-x0+drop, flower-y0+drop))
    base = K.subdivide(K.rounded_rect((x0, y0), (x1, y1), .035, 6), .02)
    n, run, flat, loops = len(base), 0., [], []
    normal, along = [], []
    for i, p in enumerate(base):
        a, b = base[i-1], base[(i+1) % n]
        dx, dy = b[0]-a[0], b[1]-a[1]
        l = (dx*dx+dy*dy)**.5
        normal.append((dy/l, -dx/l))
        along.append(run)
        run += ((b[0]-p[0])**2+(b[1]-p[1])**2)**.5
    waves = round(run/.13)

    def ring(z, out, inset=0.):
        d = -z/drop                                      # folds grow towards the hem
        w = [out-inset+d*(.010+.011*sin(2*pi*waves*s/run)+.004*sin(2*pi*(waves//3)*s/run+1)) for s in along]
        loops.append([(p[0]+q[0]*k, p[1]+q[1]*k, z) for p, q, k in zip(base, normal, w)])
        flat.extend((p[0]+q[0]*(out-z), p[1]+q[1]*(out-z)) for p, q in zip(base, normal))
    steps = [-.0045-(drop-.0045)*k/7 for k in range(8)]
    ring(-.0018, -.0010)
    for z in steps:
        ring(z, .0040, .0016)
    for z in steps[::-1]:
        ring(z, .0040)
    ring(-.0012, .0030)
    ring(0, .0002)
    ob = K.loft('cloth', loops, cloth)
    uv = ob.data.uv_layers.new(name='UVMap').data
    for loop in ob.data.loops:
        x, y = flat[loop.vertex_index]
        uv[loop.index].uv = (x-x0+drop)/size[0], (y-y0+drop)/size[1]
    under = table(x0+.018, x1-.018, y0+.014, y1-.014, white=True)
    return [ob]+[K.move(p, (0, 0, -.0019)) for p in under]


@K.model
def railing(length=3.4, height=1.02):
    """Black steel railing along x, standing on z = 0."""
    black = K.material('railing', (.06, .06, .065), .4, .3)
    parts = [K.box(f'bar_{i}', (-length/2, -t, z-t), (length/2, t, z+t), black, .004,
                   2) for i, (z, t) in enumerate([(height, .028)]+[(.14+.19*k, .010) for k in range(5)])]
    n = round(length/.85)
    for k in range(n+1):                                 # posts stand in front of the bars
        x = -length/2+.03+(length-.06)*k/n
        parts.append(K.box(f'post_{k}', (x-.02, -.060, 0), (x+.02, -.0285, height+.02), black, .004, 2))
    return parts


@K.model
def chair():
    """Mesh-back office chair, origin on the floor, facing -y."""
    black = K.material('chair_plastic', (.055, .055, .06), .45)
    fab = K.material('chair_mesh', rough=.9, image=T.mesh_fabric(K.TEX/'mesh.png'))
    metal = K.material('chair_steel', (.45, .46, .47), .3, .8)

    def shell(name, w0, w1, z0, z1, t, mat, r, bend, lean, y):
        ob = K.extrude(name, K.rounded_rect((-w0, z0), (w0, z1), r, 8), -t/2, t/2, mat, axes='xzy')
        # Slice so the sheet can bend.
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        for k in range(1, 10):
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:]+bm.edges[:]+bm.faces[:], plane_co=(-w0+2*w0*k/10, 0, 0), plane_no=(1, 0, 0))
        for k in range(1, 8):
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:]+bm.edges[:]+bm.faces[:], plane_co=(0, 0, z0+(z1-z0)*k/8), plane_no=(0, 0, 1))
        for v in bm.verts:
            s = (v.co.z-z0)/(z1-z0)
            v.co.x *= 1+(w1/w0-1)*s
            v.co.y += y-bend*(v.co.x/w0)**2+lean*s+.035*sin(pi*s)
        bm.to_mesh(ob.data)
        bm.free()
        return ob
    parts = [shell('back', .21, .235, .56, 1.02, .012, fab, .06, .055, .09, .23),
             shell('headrest', .13, .14, 1.07, 1.19, .03, fab, .045, .03, .03, .315),
             K.box('spine', (-.03, .275, .43), (.03, .305, 1.10), black, .01, 3)]
    K.move(parts[-1], (0, 0, 0))
    seat = K.extrude('seat', K.rounded_rect((-.245, -.24), (.245, .23), .09, 8), .44, .505, fab, .022, 4)
    parts += [K.box_uv(seat, .06), K.box('tilt', (-.10, -.10, .395), (.10, .30, .4395), black, .012, 3),
              K.revolve('gas', [(0, .10), (.025, .10), (.025, .26), (.014, .262), (.014, .394), (0, .394)], metal, 24),
              K.revolve('hub', [(0, .06), (.045, .06), (.045, .11), (.03, .125), (0, .125)], black, 24)]
    for s in (-1, 1):
        arm = K.sweep(f'arm_{s}', K.smooth([(s*.20, .05, .42), (s*.29, .05, .45), (s*.30, .06, .60), (s*.30, .06, .665)], 5),
                      K.rounded_rect((-.028, -.011), (.028, .011), .009, 3), black, (0, 1, 0))
        parts += [arm, K.box(f'armpad_{s}', (s*.30-.045, -.10, .6655), (s*.30+.045, .16, .695), black, .012, 3)]
    for k in range(5):
        a = 2*pi*k/5+.3
        leg = K.box(f'star_{k}', (.03, -.022, .065), (.31, .022, .095), black, .008, 3)
        wheel = K.revolve(f'wheel_{k}', [(0, -.022), (.027, -.022), (.03, -.018), (.03, .018), (.027, .022), (0, .022)], black, 24)
        K.move(wheel, (.30, 0, .03), (90, 0, 0))
        parts += [K.move(leg, rot=(0, 0, a*180/pi)), K.move(wheel, rot=(0, 0, a*180/pi))]
    return parts


@K.model
def room(floor='concrete', rack=True):
    """Office with a window wall at +y, bricks at -x, lockers and a rack. Its floor is at z = -0.74."""
    wall = K.material('wall_paint', (.86, .865, .86), .85)
    X0, X1, Y0, Y1, H = -2.6, 3.0, -2.4, 3.0, 2.35
    ground_slab = K.box_uv(K.box('floor', (X0-.2, Y0-.2, GROUND-.1), (X1+.2, Y1+.2, GROUND),
                                 K.material(floor, rough=.45, image=getattr(T, floor)(K.TEX/f'{floor}.jpg'))), 2.4 if floor == 'concrete' else 1.45)
    bricks = K.box_uv(K.box('wall_brick', (X0-.2, Y0, GROUND), (X0, Y1, H), K.material('brick', rough=.9, image=T.brick(K.TEX/'brick.jpg'))), .92)
    parts = [ground_slab, bricks, K.box('wall_right', (X1, Y0, GROUND), (X1+.2, Y1, H), wall),
             K.box('wall_front', (X0, Y0-.2, GROUND), (X1, Y0, H), wall)]
    # Window wall: three bays with frosted blinds.
    back = K.box('wall_back', (X0, Y1, GROUND), (X1, Y1+.2, H), wall)
    frame = K.material('window_frame', (.12, .14, .15), .35)
    blind = K.material('blind', (.66, .74, .75), .7, emit=.35)
    glass = K.material('window_glass', (.16, .22, .24), .05)
    for i, xa in enumerate((-1.75, -.15, 1.45)):
        xb, za, zb = xa+1.4, -.05, 1.75
        K.cut(back, K.box('hole', (xa, Y1-.1, za), (xb, Y1+.11, zb), wall))
        fr = K.box(f'frame_{i}', (xa, Y1+.02, za), (xb, Y1+.07, zb), frame)
        mid = .42*xa+.58*xb
        for a, b, c, d in ((xa+.05, mid-.025, za+.05, 1.25), (mid+.025, xb-.05, za+.05, .55), (mid+.025, xb-.05, .60, 1.25), (xa+.05, xb-.05, 1.30, zb-.05)):
            K.cut(fr, K.box('pane', (a, Y1, c), (b, Y1+.1, d), frame))
        parts += [K.bevel(fr, .004, 2), K.box(f'glass_{i}', (xa+.04, Y1+.055, za+.04), (xb-.04, Y1+.062, zb-.04), glass),
                  K.box(f'blind_{i}', (xa+.055, Y1+.03, .12), (mid-.03, Y1+.036, 1.24), blind)]
    parts.append(K.bevel(back, .004, 2))
    parts += [ceiling(X0, X1, Y0, Y1, H)]+lamps(((-1.0, .55), (1.0, .95), (.0, -1.2)), H)
    # Storage: white lockers on the right, a tubular rack on the left.
    metal = K.material('locker', (.85, .86, .86), .35)
    for i in range(4):
        y = 1.0+i*.42
        parts.append(K.box(f'locker_{i}', (X1-.42, y, GROUND), (X1-.001, y+.41, 1.15), metal, .006, 2))
        parts.append(K.box(f'locker_handle_{i}', (X1-.435, y+.05, .30), (X1-.4195, y+.075, .42), frame, .003, 2))
    if rack:
        white = K.material('rack_white', (.88, .88, .87), .4)
        for i in range(4):
            x, y = -1.75+(i % 2)*.45, -1.1+(i//2)*.9
            parts.append(K.box(f'rack_post_{i}', (x-.014, y-.014, GROUND), (x+.014, y+.014, .62), white, .003, 2))
        for i, z in enumerate((-.62, -.20, .20, .58)):
            parts.append(K.box(f'rack_shelf_{i}', (-1.77, -1.12, z), (-1.28, -.18, z+.02), white, .004, 2))
        tones = [(.16, .24, .36), (.62, .50, .30), (.28, .30, .31), (.55, .20, .17), (.72, .72, .69), (.20, .34, .28)]
        for i in range(9):
            z, y = (-.60, -.18, .22)[i % 3], -1.03+.27*(i//3)
            h = .15+.05*((i*7) % 4)
            parts.append(K.box(f'crate_{i}', (-1.70, y, z+.0001), (-1.36, y+.23, z+h), K.material(f'crate_{i % 6}', tones[i % 6], .6), .008, 2))
    return parts


@K.model
def bin(r=.125, height=.27):
    """Steel waste bin with a black bag folded over its rim."""
    steel, bag = K.material('bin_steel', (.70, .71, .72), .28, .9), K.material('bag', (.03, .03, .035), .35)
    can = K.revolve('can', [(0, 0), (r-.006, 0), (r-.004, .004), (r-.004, .012), (r, .014), (r, height-.03), (0, height-.03)], steel, 64)
    n, loops = 72, []
    for i, (s, z) in enumerate([(.0012, height-.075), (.006, height-.07), (.008, height-.02), (.004, height+.008),
                                (-.010, height+.006), (-.022, height-.012), (-.030, height-.0295)]):
        loops.append([((r+s+w)*cos(a), (r+s+w)*sin(a), z+(2.2*w if i < 2 else 0)) for a in [2*pi*k/n for k in range(n)] for w in [(.0022+.0022*(i in (1,
                2, 3)))*(1+sin(17*a+i*.6)*.6+.4*sin(29*a))]])
    return [can, K.loft('bag', [[(x*(r+.0012)/(x*x+y*y)**.5, y*(r+.0012)/(x*x+y*y)**.5, z) for x, y, z in loops[0]]]+loops[1:], bag)]
