"""Stapler and grid. Sizes from the films named with each; no picture of a film is in here."""
from math import radians

from mathutils import Matrix
import numpy as np

from models import kit as K


def _bar(name, outline, stations, mat):
    """A bar along x with this outline in y, z and a ring of points at every station."""
    return K.loft(name, [[(x, y, z) for y, z in outline] for x in stations], mat)


def _steps(a, b, step=.005):
    n = max(1, round((b-a)/step))
    return [a+(b-a)*k/n for k in range(n+1)]


# The staples: 24/6 or 26/6, the usual ones: 12.9 wide outside, 6.6 high with the crown, a strip of 50 is 26.5 long.
WIDE, HIGH, LONG, WIRE = .0129, .0066, .0265, .0010
PLAY, RAIL, SEAT, WALL, HINGE = .0003, .0069, .0079, .0094, (-.046, .020)      # m, in the magazine: play beside a leg on either side; top of the rail; top of seated staples; top of the walls; the hinge


@K.model
def staples():
    """A strip of 50 staples glued together, legs down, crown up. Origin in the middle of its foot. Legs and crown are 1 mm thick, real ones .5 (thicker inwards only)."""
    m, n = K.material('stapler_wire', (.66, .67, .69), .30, .85), K.material('stapler_wire_dark', (.50, .51, .53), .4, .8)
    w, h, t, r = WIDE/2, HIGH, WIRE, .0003
    o = [(-w+r, 0), (-w+t-r, 0), (-w+t, r), (-w+t, h/2), (-w+t, h-t), (0, h-t), (w-t, h-t), (w-t, h/2), (w-t, r),
         (w-t+r, 0), (w-r, 0), (w, r), (w, h/3), (w, 2*h/3), (w, h-.0007), (w-.0002, h-.0002), (w-.0007, h),
         (w/3, h), (-w/3, h), (-w+.0007, h), (-w+.0002, h-.0002), (-w, h-.0007), (-w, 2*h/3), (-w, h/3), (-w, r)]
    x = _steps(-LONG/2, LONG/2, LONG/20)
    b = _bar('staples', o, x, m)
    K.paint(b, n, lambda c, q: int((c.x+LONG/2)/(LONG/20)) % 2 and abs(q.x) < .5)      # the strip looks banded
    return [b]


@K.model
def stapler(base=(-.068, .072), mag=(-.060, .058), cap=.118, slope=8., leaning=168.):
    """Beige office stapler for full strips, opened for loading. x to its mouth, z = 0 the table, origin below the middle of the foot. The magazine turns on the foot against a spring, the cover on the magazine.
    Channel 13.5 wide between its walls (12.9 + .3 on either side), in it the open rail that the staples ride on. Walls 1 mm, real ones .8."""
    beige, steel = K.material('stapler_beige', (.66, .62, .50), .45), K.material('stapler_steel', (.60, .61, .63), .25, .85)
    dark = K.material('stapler_dark', (.045, .045, .05), .4)
    inner, gold = K.material('stapler_inner', (.30, .30, .31), .35, .8), K.material('stapler_spring', (.75, .60, .45), .3, .8)
    # the foot
    o = [(-.0095, .0010), (-.0085, 0), (0, 0), (.0085, 0), (.0095, .0010), (.0100, .0060), (.0092, .0085), (.0080, .0095),
         (0, .0095), (-.0080, .0095), (-.0092, .0085), (-.0100, .0060)]
    rows, xs = [], _steps(*base, .008)
    for x in xs:
        e = min(1., .45+.55*max(0., 1-((x-base[1]+.010)/.010)**2)**.5) if x > base[1]-.010 else 1.
        rows.append([(x, y*e, z) for y, z in o])
    foot = K.loft('foot', rows, beige)
    parts = [foot, K.box('anvil', (.040, -.0070, .0094), (.064, .0070, .0106), steel, .0003, 1),
             K.box('groove', (.0525, -.0055, .01058), (.0545, .0055, .0108), dark)]
    hx, hz = HINGE
    for s in (-1, 1):
        parts.append(K.extrude(f'cheek_{s}', [(hx-.012, .0094), (hx+.014, .0094), (hx+.006, hz+.005), (hx-.006, hz+.005)],
                               s*.0100-.0006, s*.0100+.0006, beige, axes='xzy'))
    # the magazine, drawn level; its floor's under side is z0
    z0 = hz-.0045
    a, c = mag
    i, w = WIDE/2+PLAY, .0010
    f = .0003
    tub = [(-i-w, 0), (0, 0), (i+w, 0), (i+w, WALL/2), (i+w, WALL-f), (i+w-f, WALL), (i+f, WALL), (i, WALL-f), (i, WALL/2),
           (i, .0010), (0, .0010), (-i, .0010), (-i, WALL/2), (-i, WALL-f), (-i-f, WALL), (-i-w+f, WALL),
           (-i-w, WALL-f), (-i-w, WALL/2)]
    m = _bar('mag', tub, _steps(a, c, .005), steel)
    u = WIDE/2-WIRE-PLAY                                 # half the rail's width
    for s in (-1, 1):                                    # the rail: the two upright strips of an open U
        q = [(u-w, .0008), (u, .0008), (u, RAIL/2), (u, RAIL-f), (u-f, RAIL), (u-w+f, RAIL), (u-w, RAIL-f), (u-w, RAIL/2)]
        K.join(m, _bar('rail', [(s*y, z) for y, z in (q if s > 0 else q[::-1])], _steps(a+.002, c-.0005, .005), inner))
    K.join(m, K.box('front', (c-.0012, -i-w, 0), (c, i+w, WALL-.0002), steel, .0003, 1))
    for s in (-1, 1):                                    # the bracket at the back, that holds the cover's axle
        K.join(m, K.extrude('bracket', [(-.058, .0005), (-.012, .0005), (-.012, .0085), (-.030, .0130), (-.054, .0130)],
                            *sorted((s*(i+.0008), s*(i+.0018))), steel, axes='xzy'))
    K.join(m, K.box('pusher', (-.017, -i+.0002, RAIL-.0040), (-.004, i-.0002, WALL+.0012), dark, .0006, 1))
    K.join(m, K.box('pusher_back', (-.0215, -i+.0004, RAIL-.001), (-.0165, i-.0004, WALL+.0022), steel, .0004, 1))
    K.join(m, K.box('rod', (-.055, -.0012, .0030), (c-.0008, .0012, .0054), gold, .0003, 1))
    m.data.transform(Matrix.Translation((-hx, 0, z0-hz)))
    m.name, m.location = 'magazine', (hx, 0, hz)
    # the cover, drawn as it lies open: leaning backwards over the end of the foot
    px, pz = -.050, .0108                                # its axle in the magazine
    y, t, h = .0112, .0016, .0125
    k = [(-y, 0), (-y+t, 0), (-y+t, h-t), (0, h-t), (y-t, h-t), (y-t, 0), (y, 0), (y, h-.003), (y-.003, h), (0, h), (-y+.003, h), (-y, h-.003)]
    lid = _bar('cover', [(p, q-.0045) for p, q in k], _steps(-.004, cap, .008), beige)       # as it lies shut, from the axle forward
    K.join(lid, K.box('tip', (cap-.0020, -y+.0002, -.0044), (cap+.002, y-.0002, h-.0046), beige, .0008, 1))
    K.join(lid, K.box('back', (-.0058, -y+.0002, 0), (-.0025, y-.0002, h-.0046), beige, .0006, 1))
    for s in (-1, 1):
        K.join(lid, K.box('press', (.012, s*.0052-.0007, -.0005), (cap-.012, s*.0052+.0007, h-t-.0040), dark))
    K.join(lid, K.box('spring', (.030, -.0010, .0030), (cap-.012, .0010, .0072), gold))
    K.move(lid, rot=(0, -leaning, 0))
    lid.name, lid.location = 'cover', (px, 0, z0+pz)
    joints = dict(magazine=dict(joint='hinge', axis=[0., -1., 0.], limits=[radians(2.), radians(slope)], q0=radians(slope)),
                  cover=dict(joint='hinge', axis=[0., 1., 0.], limits=[0., radians(100.)], q0=0., on='magazine'))
    return parts+[m, lid], joints


@K.model
def stapler_white_desk(size=(1.6, .8), ground=-.74):
    """Plain white desk, z = 0 its top, origin the middle of the edge at the arm."""
    white, leg = K.material('stapler_white', (.84, .84, .85), .40), K.material('stapler_leg', (.60, .61, .62), .4, .5)
    w, d = size
    parts = [K.box('top', (0, -w/2, -.030), (d, w/2, 0), white, .002, 1)]
    parts += [K.box(f'leg_{i}', (x-.025, y-.025, ground), (x+.025, y+.025, -.0302), leg, .003,
                    1) for i, (x, y) in enumerate(((.06, -w/2+.06), (d-.06, -w/2+.06), (.06, w/2-.06), (d-.06, w/2-.06)))]
    return K.cut_up(parts)


# --- the grill grid on the hook: HD-EPIC P05-20240425-171455, 100.5 to 103.5 s. Read from pictures of 300 lines: the pan is taken for 28 cm, so the grid is 24 cm, its handle 15 cm, the loops 26 mm wide,
#     the hooks some 3 cm tall and 3.5 cm apart.
HOOK = dict(wire=.0015, R=.0070, drop=.0235, tip=.0090)   # wire's radius; radius of the bend's middle line; from the shelf down to the bend's middle; how high the tip rises over that


def _ring(name, R, r, mat, n=64, m=8):
    return K.revolve(name, [(R+p, q) for p, q in K.circle(r, m)], mat, n)


@K.model
def wire_grill(R=.118, pitch=.0115, bar=.0009, gap=.0070, end=.268, half=.0115, wire=.0016, sep=.0032):
    """Folding grill of steel wire, closed: two round grids with rims, 14 mm apart, and a handle of two long wire loops held together by a sheet clip. x to the end of the handle, z = 0 the middle, origin the middle of the grids.
    The wires of the grids are 1.8 mm square."""
    steel, rust = K.material('grill_steel', (.60, .60, .61), .3, .85), K.material('grill_rust', (.30, .24, .20), .55, .5)
    clip = K.material('grill_clip', (.62, .58, .50), .4, .6)
    parts = []
    for s in (-1, 1):
        parts.append(K.move(_ring(f'rim_{s}', R, .0018, rust), (0, 0, s*gap)))
        bars = []
        k = int(R/pitch)
        for i in range(-k, k+1):
            a = i*pitch
            h = (R*R-a*a)**.5
            if h < .02:
                continue
            bars += [K.box('b', (a-bar, -h, s*gap-bar), (a+bar, h, s*gap+bar), rust),
                     K.box('b', (-h, a-bar, s*(gap+.0014)-bar), (h, a+bar, s*(gap+.0014)+bar), rust)]
        parts.append(K.group(f'bars_{s}', bars))
        x1 = end-wire-half
        arc = [(x1+half*np.cos(t), half*np.sin(t)) for t in np.linspace(-np.pi/2, np.pi/2, 13)]
        line = [(.1165, -half)]+[(x, -half) for x in np.linspace(.13, x1-.008, 13)]+arc+[(x, half) for x in np.linspace(x1-.008, .13, 13)]+[(.1165, half)]
        z = lambda x: s*(sep if x > .135 else gap+(sep-gap)*(x-.1165)/(.135-.1165))
        parts.append(K.sweep(f'loop_{s}', [(x, y, z(x)) for x, y in line], K.circle(wire, 8), steel, up=(0, 0, 1)))
    parts.append(K.box('clip', (.134, -half-.0030, -.0066), (.156, half+.0030, .0066), clip, .0012, 2))
    parts += [K.move(K.revolve('pin', [(0, -.0068), (.003, -.0068), (.003, .0068), (0, .0068)], rust, 12), (-R-.0012, y, 0)) for y in (-.02, .02)]      # the hinge at the far side
    return parts


@K.model
def white_pan(R=.142, foot=.112, high=.042, wall=.0025):
    """White enamelled pan without its handle, 28.4 wide; origin on the table below its middle."""
    white = K.material('grill_enamel', (.80, .80, .79), .25)
    out = [(0, 0), (foot, 0), (foot+.004, .0015), (R-.004, high-.004), (R+.0015, high-.0008), (R+.0010, high+.0008), (R-.0012, high)]
    inn = [(foot+.0040-wall, wall+.0025), (foot-.002, wall), (0, wall)]
    return [K.revolve('pan', out+inn, white, 72)]


def _hook(name, x, y, top, deg, mat):
    """A bent wire hook: its shank comes out of the shelf, its tip points to `deg`."""
    r, R, d, t = HOOK['wire'], HOOK['R'], HOOK['drop'], HOOK['tip']
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    line = [(-R, .003), (-R, -d*.5), (-R, -d)]+[(-R*np.cos(a), -d-R*np.sin(a)) for a in np.linspace(0, np.pi, 11)[1:]]+[(R, -d+t*.5), (R+.0010, -d+t)]
    return K.sweep(name, [(x+c*u, y+s*u, top+z) for u, z in line], K.circle(r, 8), mat, up=(-s, c, 0))


@K.model
def wooden_shelf(front=.665, back=.915, left=.225, right=-.75, under=.600,
                 places=((.700, .188), (.713, .170), (.713, .151), (.700, .128), (.714, .114), (.702, .050)), deg=140.):
    """Wooden shelf on a white wall with a row of wire hooks under its front edge, a bracket, a white post behind the hooks and two pots on top. All in the frame of the counter's top (z = 0)."""
    wood, steel = K.material('grill_wood', (.52, .33, .22), .55), K.material('grill_hook', (.50, .50, .50), .3, .8)
    white, alu = K.material('grill_post', (.80, .82, .84), .5), K.material('grill_alu', (.62, .63, .64), .35, .8)
    wall = K.material('grill_wall', (.70, .71, .74), .85)
    parts = [K.box('board', (front, right, under), (back, left, under+.024), wood, .002, 1), K.extrude('bracket',
                   [(back-.20, under-.0002), (back-.0002, under-.0002), (back-.0002, under-.20), (back-.03, under-.20)],
                   -.055, -.030, wood, axes='xzy'),
             K.box('post', (back-.060, .070, .0002), (back-.0002, .150, under-.0004), white, .002, 1),
             K.box('wall', (back, -1.3, -.6), (back+.05, 1.0, 1.4), wall)]
    parts += [_hook(f'hook_{i}', row, y, under, deg, steel) for i, (row, y) in enumerate(places)]
    parts += [K.move(K.revolve('pot',
                               [(0, 0), (.095, 0), (.100, .004), (.102, .140), (.104, .142), (.100, .143), (.097, .140), (.095, .006), (0, .005)],
                               alu, 48), (back-.115, y, under+.0242)) for y in (.10, -.14)]
    return K.cut_up(parts)


@K.model
def grill_tool(kind='turner', eye=.0062, wire=.0013):
    """A kitchen tool that hangs from its eye: origin in the middle of the eye, the tool down along -z, flat across x. `turner`: slotted steel; `ladle`: black plastic; `peeler`: thin steel grip; `cup`: measuring cup of aluminium with a long wire eye, its bowl reaches to +x."""
    steel, black = K.material('grill_tool_steel', (.66, .67, .68), .28, .85), K.material('grill_black', (.05, .05, .055), .4)
    top = -eye-wire*.5
    if kind == 'cup':
        alu, h = K.material('grill_cup', (.68, .69, .71), .4, .7), .0085
        line = [(-h, -.028)]+[(-h, -.018), (-h, -.009),
                              (-h, 0)]+[(-h*np.cos(a), eye*np.sin(a)) for a in np.linspace(0, np.pi, 11)[1:-1]]+[(h, 0),
                              (h, -.009), (h, -.018), (h, -.028)]
        bowl = K.revolve('bowl', [(0, 0), (.026, 0), (.031, .003), (.036, .026), (.0385, .027), (.0385, .0285),
                                  (.0345, .0285), (.029, .005), (.025, .002), (0, .002)], alu, 40)
        return [K.sweep('eye', [(0, y, z) for y, z in line], K.circle(wire, 8), steel, up=(1, 0, 0)),
                K.box('grip', (-.0014, -.0100, -.095), (.0014, .0100, -.026), alu, .0005, 1),
                K.move(bowl, (.0292, 0, -.128), (0, -90, 0))]
    parts = [K.move(_ring('eye', eye, wire, steel, 32), (0, 0, 0), (0, 90, 0))]
    if kind == 'peeler':
        return parts+[K.revolve('grip', [(0, top-.095), (.0050, top-.095), (.0064, top-.091), (.0064, top-.004), (.0045, top), (0, top)], steel, 24),
                      K.box('blade', (-.0012, -.012, top-.165), (.0012, .012, top-.093), black, .0005, 1)]
    if kind == 'turner':
        parts += [K.revolve('grip', [(0, top-.110), (.0060, top-.110), (.0078, top-.106), (.0078, top-.004), (.0055, top), (0, top)], steel, 24),
                  K.box('neck', (-.0015, -.004, top-.205), (.0015, .004, top-.108), steel, .0005, 1)]
        blade = K.extrude('blade',
                          [(-.030, top-.200), (-.037, top-.215), (-.040, top-.300), (.040, top-.300), (.037, top-.215), (.030, top-.200)],
                          -.0010, .0010, steel, axes='yzx')
        for y in (-.024, -.012, 0, .012, .024):
            K.cut(blade, K.box('slot', (-.01, y-.003, top-.285), (.01, y+.003, top-.225), steel))
        parts.append(blade)
    else:
        parts += [K.box('grip', (-.004, -.0095, top-.190), (.004, .0095, top), black, .002, 2),
                  K.box('neck', (-.003, -.005, top-.245), (.003, .005, top-.189), black, .001, 1)]
        bowl = K.revolve('bowl',
                         [(0, -.026), (.020, -.022), (.034, -.010), (.040, .006), (.040, .008), (.037, .008), (.031, -.007), (.018, -.018), (0, -.022)],
                         black, 32)
        parts.append(K.move(bowl, (-.034, 0, top-.262), (0, 25, 0)))
    return parts


@K.model
def grill_counter(x0=.17, x1=.914, y0=-1.0, y1=.75, ground=-.90):
    """Speckled stone counter, its top z = 0."""
    stone, front = K.material('grill_stone', (.33, .28, .26), .3), K.material('grill_front', (.72, .71, .68), .5)
    return K.cut_up([K.box('top', (x0, y0, -.030), (x1, y1, 0), stone, .003, 2), K.box('front', (x0+.03, y0+.01, ground), (x1, y1-.01, -.0302), front)])


