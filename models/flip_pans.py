"""Things to turn over in a frying pan with a spatula: a pancake (HD-EPIC P06-20240510-090328) and pieces of tofu (EPIC-KITCHENS P04_111), with their pans, spatulas and hobs."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K


def _spots(path, size, ground, spots, seed, rough=5):
    """A round or square food's face: a ground colour with soft clouds, and spots (number, smallest and largest radius in pixels, colour)."""
    from PIL import Image, ImageDraw, ImageFilter
    r = np.random.default_rng(seed)
    clouds = Image.fromarray((255*r.random((16, 16))).astype(np.uint8)).resize((size, size), Image.BICUBIC)
    a = np.asarray(clouds, float)[..., None]/255-.5
    im = Image.fromarray(np.clip(np.array(ground)*(1+a*rough/20), 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for n, lo, hi, rgb in spots:
        for _ in range(n):
            x, y, s = r.random()*size, r.random()*size, lo+(hi-lo)*r.random()
            t = np.linspace(0, 2*pi, 9)[:-1]+r.random()
            k = s*(.6+.6*r.random(8))
            d.polygon([(x+q*cos(b), y+q*sin(b)) for q, b in zip(k, t)], fill=tuple(int(c*(.85+.3*r.random())) for c in rgb))
    im.filter(ImageFilter.GaussianBlur(1.2)).save(path, quality=92)
    return path


@K.model
def dark_pan(r=.130, foot=.100, height=.050, wall=.003, base=.005, turn=215., wood=True, inside=(.27, .26, .25)):
    """Frying pan, dark non-stick, its inner floor `foot` in radius, the rim `height` over the table it stands on. The handle points to `turn` degrees: pale wood, or black with a pink ring.
    Origin: middle of its foot."""
    out_, inn_ = K.material('skillet_out', (.060, .055, .055), .40, .2), K.material('skillet_in', inside, .45, .1)
    lip = K.material('skillet_lip', (.55, .53, .50), .30, .5)
    h = height
    side = [tuple(p) for p in K.smooth([(foot+.004, .0004), (foot+.012, .006), (foot+(r-foot)*.62, h*.50), (r, h-.002)], 5)]
    inner = [tuple(p) for p in K.smooth([(r-wall, h-.0016), (foot+(r-foot)*.62-wall, h*.52), (foot+.008, .0110), (foot, base)], 5)]
    pan = K.revolve('pan', [(0, 0), (foot*.5, 0)]+side+[(r-.0006, h-.0004), (r-wall+.0006, h)]+inner+[(foot*.5, base), (0, base)], out_, 96)
    K.paint(pan, inn_, lambda c, n: (c.x*n.x+c.y*n.y < 0 or n.z > .5) and c.z > base-.001)
    K.paint(pan, lip, lambda c, n: c.z > h-.0012)
    # the handle: rises a little from the wall
    line = [(r-.006, h*.62, .012, .008), (r+.012, h*.66, .013, .010), (r+.045, h*.80, .015, .0125),
            (r+.100, h*1.02, .0155, .0125), (r+.165, h*1.28, .0165, .0125), (r+.185, h*1.35, .0140, .0100)]
    colours = (K.material('skillet_wood', (.80, .56, .33), .5),
               None) if wood else (K.material('skillet_black_grip', (.030, .030, .032), .45),
               K.material('skillet_pink', (.62, .36, .37), .40))
    P = np.array(K.smooth([(a, 0, z) for a, z, _, _ in line], 4))
    q = np.array(line)
    rings = []
    for a, _, z in P:
        w, t = (np.interp(a, q[:, 0], q[:, i]) for i in (2, 3))
        rings.append([(a, w*(1 if c > 0 else -1)*abs(c)**.8, z+t*(1 if s > 0 else -1)*abs(s)**.8) for c, s in K.circle(1., 20)])
    grip = K.loft('grip', rings, colours[0])
    if colours[1]:
        K.paint(grip, colours[1], lambda c, n: c.x < r+.040)
    K.move(grip, rot=(0, 0, turn))
    return [pan, grip]


def side_view(u, v):
    """From (along the handle to the blade, up) to the hand's frame: the handle points along the fingers (-z), up is +y."""
    return (0., v, -u)


@K.model
def black_turner(width=.082, length=.100, tip=.0011, back=.0026, bend=30., crank=(.026, .031), hold=.100, behind=.035, grip=(.020, .012), slots=5):
    """Slotted turner, black nylon blade on a steel handle, in the frame of the hand that holds it: origin where the jaws hold the handle, the handle along the fingers (-z), the blade's upper side towards +y.
    bend: angle between handle and blade; crank: how far the neck runs and rises from the blade's back to the handle; hold: from there along the handle to the jaws; behind: handle beyond them; it ends 2 mm in front of the palm, a real one is about 5 cm longer."""
    black, steel = K.material('skillet_nylon', (.030, .030, .033), .42), K.material('skillet_steel', (.60, .60, .60), .28, .9)
    b = radians(bend)
    # x: behind the blade's back edge, z: over its lower side, blade flat. In the hand: u along the fingers, v up
    def at(x, y, z):
        dx, dz = x-crank[0], z-crank[1]
        along, up = -dx*cos(b)-dz*sin(b), -dx*sin(b)+dz*cos(b)          # the handle rises backwards by `bend`
        p = side_view(hold+along, up)
        return (y, p[1], p[2])
    # blade: x from -length to 0, a wedge whose lower side is flat
    w, c = width/2, .008
    outline = [(-length, -w+c*.5), (-length, w-c*.5), (-length+c, w), (-.022, w), (0, .016), (0, -.016), (-.022, -w), (-length+c, -w)]
    thick = lambda x: tip+(back-tip)*min(1., (x+length)/.045)
    import bmesh
    blade = K.extrude('blade', [(p[0], p[1]) for p in outline][::-1], 0, .004, black)
    bm = bmesh.new()
    bm.from_mesh(blade.data)
    for x in (-length+.0225, -length+.045):
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:]+bm.edges[:]+bm.faces[:], plane_co=(x, 0, 0), plane_no=(1, 0, 0))
    for v in bm.verts:
        if v.co.z > .002:
            v.co.z = thick(v.co.x)
    bm.to_mesh(blade.data)
    bm.free()
    for i in range(slots):
        y = (i-(slots-1)/2)*width/(slots+.6)
        K.cut(blade, K.extrude('slot', K.rounded_rect((-length+.016, y-.0024), (-.026, y+.0024), .0022, 2), -.01, .02, black))
    for v in blade.data.vertices:
        v.co = at(*v.co)
    # neck and handle: one bar, buried a little in the blade
    line = [(-.012, .0016, .009, .0012), (.002, .0030, .009, .0022), (.012, .0120, .0065, .0030), crank+(.0065, .0034)]
    P = [np.array(at(x, 0, z)) for x, z, _, _ in line]+[np.array(side_view(u, 0)) for u in (hold-.020, .030)]
    W = [(p[2], p[3]) for p in line]+[(.0075, .0040), (grip[0]/2*.8, grip[1]/2*.8)]
    neck = K.loft('neck', [_ring(P, i, *W[i]) for i in range(len(P))], steel)
    u = [.032, .028]+list(np.arange(.025, -.0251, -.005))+[-behind+.003, -behind]
    s = [.80, .97]+[1.]*11+[.9, .5]
    bar = K.loft('handle',
                 [[(x*k, y*k, -q) for x, y in K.rounded_rect((-grip[0]/2, -grip[1]/2), (grip[0]/2, grip[1]/2), .0025, 1)] for q, k in zip(u, s)],
                 steel)
    return [blade, neck, bar]


def _ring(P, i, w, t):
    """A flat eight-cornered ring across the line P at point i; the line lies in the plane x = 0."""
    d = P[min(i+1, len(P)-1)]-P[max(i-1, 0)]
    d = d/np.linalg.norm(d)
    n = np.array([0, -d[2], d[1]])
    return [tuple(P[i]+np.array([w*a, 0, 0])+n*t*b) for a, b in ((-1, -.5), (-.6, -1), (.6, -1), (1, -.5), (1, .5), (.6, 1), (-.6, 1), (-1, .5))]


@K.model
def black_gas_hob(rest=.035, wall=.30, ground=-.90):
    """Black glass gas hob in a dark counter, one burner with its iron cross under the origin, which is on the glass; the iron's top is `rest` over it. Behind it, `wall` away, a wall. In the video hob and wall are black; lighter here, so that pan, pancake and turner can be told apart. Room and lamp too."""
    glass, iron, cap, counter = K.material('skillet_hob_grey', (.095, .097, .105), .22), K.material('skillet_iron', (.035, .035, .038), .6), K.material('skillet_cap', (.10, .10, .11), .4), K.material('skillet_counter', (.62, .61, .60), .5)
    paint, floor, lamp, knob = K.material('skillet_light_wall', (.66, .64, .60), .7), K.material('skillet_floor', (.46, .40, .34), .6), K.material('skillet_lamp', (1., .97, .92), .5, emit=14.), K.material('skillet_knob', (.62, .62, .63), .3, .7)
    front = -.27
    parts = [K.box('hob', (-.40, front, -.012), (.40, wall-.05, 0), glass, .002, 1),
             K.box('counter_l', (-1.15, front-.03, -.040), (-.4005, wall, -.0005), counter), K.box('counter_r', (.4005, front-.03, -.040), (1.15, wall, -.0005), counter),
             K.box('cupboard', (-1.15, front, ground), (1.15, wall, -.0405), K.material('skillet_front', (.72, .72, .71), .5)),
             K.box('wall', (-2.2, wall+.0005, ground), (2.2, wall+.10, 1.7), paint), K.box('floor', (-2.2, -2.6, ground-.1), (2.2, wall, ground-.0005), floor),
             K.box('lamp', (-.8, -1.4, 1.65), (.8, -.4, 1.69), lamp)]
    for k, (x, y, s) in enumerate(((0, 0, 1.), (-.13, .205, .6), (.24, .17, .8))):
        parts.append(K.move(K.revolve(f'burner{k}', [(0, .0004), (.040*s, .0004), (.040*s, .010), (.030*s, .016), (.028*s, .019), (0, .019)], cap, 32), (x, y, 0)))
        for j in range(4):
            q = radians(45+90*j)
            a = K.box(f'iron{k}{j}', (.045*s, -.003, rest-.008), (.098*s, .003, rest), iron)
            leg = K.box('leg', (.090*s, -.003, .0004), (.098*s, .003, rest-.004), iron)
            K.join(a, leg)
            parts.append(K.move(a, (x, y, 0), (0, 0, 45+90*j)))
    for k in range(4):
        parts.append(K.move(K.revolve(f'knob{k}', [(0, .0004), (.017, .0004), (.015, .022), (0, .022)], knob, 24), (.20+.045*k, front+.045, 0)))
    return parts


@K.model
def white_salad_plate(r=.120):
    """White plate with chopped onions, tomato and herbs, one fixed piece."""
    white = K.material('skillet_plate', (.83, .82, .84), .3)
    pic = K.material('skillet_salad', rough=.6, image=_spots(K.TEX/'skillet_salad.jpg', 700, (212, 209, 214), [(70, 10, 26, (120, 40, 82)), (70, 10, 26, (214, 74, 54)), (40, 6, 14, (70, 100, 46))], 5, 1))
    plate = K.revolve('plate', [(0, .0004), (r*.58, .0004), (r*.70, .006), (r, .019), (r-.001, .021), (r*.70, .0095), (r*.60, .0055), (0, .0055)], white, 64)
    heap = K.revolve('heap', [(0, .0050), (r*.50, .0050), (r*.40, .012), (0, .014)], pic, 32)
    K.fit_uv(heap, (-r*.5, -r*.5), (r*.5, r*.5))
    return [plate, heap]


@K.model
def flip_paper_roll(r=.058, h=.24):
    return [K.revolve('roll', [(0, .0004), (r, .0004), (r, h), (.022, h), (.022, h-.01), (0, h-.01)], K.material('skillet_paper', (.86, .85, .86), .9), 48)]


@K.model
def tofu_pan():
    return dark_pan(r=.140, foot=.115, turn=241., wood=False, inside=(.105, .095, .090))


@K.model
def flip_tofu(a=.030, b=.027, h=.0105, seed=1):
    """A piece of tofu fried on one side: its upper face brown, the lower one and the edges white. Straight cuts with a little chamfer. Origin: its middle."""
    white = K.material('skillet_tofu_white', rough=.6, image=_spots(K.TEX/'skillet_tofu_white.jpg', 256, (238, 232, 218), [(7, 2, 5, (120, 92, 60))], 7, 1))
    brown = K.material('skillet_tofu_brown', rough=.45, image=_spots(K.TEX/'skillet_tofu_brown.jpg', 256, (190, 120, 48),
            [(30, 8, 30, (208, 146, 72)), (26, 5, 18, (150, 80, 26)), (12, 2, 6, (70, 38, 16))], 8))
    edge = K.material('skillet_tofu_edge', (.86, .80, .67), .6)
    ob = K.box('tofu', (-a/2, -b/2, -h/2), (a/2, b/2, h/2), edge, .0010, 1)
    K.fit_uv(ob, (-a/2, -b/2), (a/2, b/2))
    K.paint(ob, brown, lambda c, n: n.z > .5)
    K.paint(ob, white, lambda c, n: n.z < -.5)
    return [ob]


@K.model
def spade(width=.053, length=.095, tip=.0010, back=.0032, bend=20., crank=(.018, .010), hold=.105, behind=.035, grip=(.018, .013)):
    """Turquoise silicone spatula, its front burnt dark, in the frame of the hand that holds it, as black_turner: the handle along the fingers (-z), the blade's upper side towards +y."""
    blue, burnt = K.material('skillet_silicone', (.030, .36, .46), .45), K.material('skillet_burnt', (.10, .13, .10), .5)
    b = radians(bend)
    def at(x, y, z):
        dx, dz = x-crank[0], z-crank[1]
        p = side_view(hold-dx*cos(b)-dz*sin(b), -dx*sin(b)+dz*cos(b))
        return (y, p[1], p[2])
    # blade and neck in one: cross sections from the front edge to the handle, lower side flat as far as the back edge
    line = [(-length, 0, width/2-.009, tip), (-length+.004, 0, width/2-.004, tip+.0002),
            (-length+.012, 0, width/2-.001, tip+.0006), (-length+.030, 0, width/2, tip+.0014),
            (-length*.45, 0, width/2, back), (-.022, 0, width/2-.002, back),
            (-.010, .0002, width/2-.010, back+.0010), (0, .0012, .0125, back+.0024)]
    loops = [[at(x, s*w, z) for s, z in ((-1, lo), (1, lo), (1, lo+t), (-1, lo+t))] for x, lo, w, t in line]
    n = lambda u, w, t: [(-w/2, -t/2, -u), (w/2, -t/2, -u), (w/2, t/2, -u), (-w/2, t/2, -u)]
    blade = K.loft('blade', loops+[n(hold-.006, .018, .008), n(.030, .015, .0105)], blue)
    K.paint(blade, burnt, lambda c, m: -c.z > hold+(crank[0]+length*.55)*cos(b))
    u = [.032, .028]+list(np.arange(.025, -.0251, -.005))+[-behind+.003, -behind]
    s = [.80, .97]+[1.]*11+[.95, .5]
    bar = K.loft('handle',
                 [[(x*k, y*k, -q) for x, y in K.rounded_rect((-grip[0]/2, -grip[1]/2), (grip[0]/2, grip[1]/2), .003, 1)] for q, k in zip(u, s)],
                 blue)
    return [blade, bar]


@K.model
def plate_hob(wall=.34, ground=-.90):
    """Black glass induction hob, granite counter beside it, wall behind, room and lamp. Origin on the glass, under the pan."""
    glass = K.material('skillet_hob_glass', (.030, .030, .034), .16)
    stone = K.material('skillet_granite', rough=.4,
                       image=_spots(K.TEX/'skillet_granite.jpg', 800, (120, 116, 112), [(900, 3, 12, (54, 52, 52)), (900, 3, 10, (176, 170, 160))], 9, 2))
    paint = K.material('skillet_pale_wall', (.70, .69, .66), .7)
    floor, lamp = K.material('skillet_floor', (.46, .40, .34), .6), K.material('skillet_lamp', (1., .97, .92), .5, emit=9.)
    ring = K.material('skillet_ring', (.30, .30, .31), .4)
    front = -.27
    parts = [K.box('hob', (-.29, front, -.012), (.31, wall-.07, 0), glass, .002, 1)]
    for n, lo, hi in (('l', (-1.15, front-.03), (-.2905, wall)), ('r', (.3105, front-.03), (1.15, wall)), ('b', (-.2903, wall-.0695), (.3103, wall))):
        c = K.box('counter_'+n, (*lo, -.040), (*hi, -.0005), stone)
        K.fit_uv(c, (-.5, -.5), (.5, .5))
        parts.append(c)
    parts += [K.box('cupboard', (-1.15, front, ground), (1.15, wall, -.0405), K.material('skillet_front', (.72, .72, .71), .5)),
              K.box('wall', (-2.2, wall+.0005, ground), (2.2, wall+.10, 1.7), paint),
              K.box('floor', (-2.2, -2.6, ground-.1), (2.2, wall, ground-.0005), floor),
              K.box('lamp', (-.5, -1.3, 1.65), (.5, -.5, 1.69), lamp)]
    return parts


@K.model
def sauce_jar(r=.038, h=.095):
    """Tall glass of brown sauce with a red and yellow label, open."""
    sauce, red = K.material('skillet_sauce', (.09, .045, .025), .15), K.material('skillet_label', (.70, .07, .05), .5)
    yellow = K.material('skillet_label2', (.80, .55, .06), .5)
    ob = K.revolve('jar',
                   [(0, .0004), (r-.003, .0004), (r, .004), (r, .050), (r, .060), (r, h-.012), (r-.004, h), (r-.007, h), (r-.007, h-.012), (0, h-.012)],
                   sauce, 40)
    K.paint(ob, red, lambda c, n: abs(n.z) < .3 and .004 < c.z < .050 and c.x*c.x+c.y*c.y > (r-.004)**2)
    K.paint(ob, yellow, lambda c, n: abs(n.z) < .3 and .050 < c.z < .060 and c.x*c.x+c.y*c.y > (r-.004)**2)
    return [ob]
