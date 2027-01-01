"""Mains and data plugs."""
from math import cos, pi, sin

from models import kit as K

PITCH = .00635                     # half the distance between two flat blades


@K.model
def power_strip(outlets=3, step=.053, height=.036):
    """Outlets along +y, the first at the origin, resting on z = 0. A thick black plug fills the last one."""
    white = K.material('strip_white', (.93, .93, .91), .32)
    grey = K.material('strip_seam', (.66, .69, .71), .5)
    y1 = step*(outlets-1)+.075
    body = K.extrude('strip', K.rounded_rect((-.024, -.022), (.024, y1), .008, 6), 0, height, white, .003, 3)
    K.cut(body, K.box('seam', (-.03, -.03, .0118), (.03, -.0212, .0126), grey))
    for i in range(outlets):
        y = i*step
        ring = K.extrude('face', K.rounded_rect((-.019, y-.020), (.019, y+.020), .006, 5), height-.0012, height+.01, white, axes='xyz')
        K.cut(body, ring)
        for s in (-1, 1):
            K.cut(body, K.box('slot', (-.0036, y+s*PITCH-.0012, .010), (.0036, y+s*PITCH+.0012, height+.01), K.material('slot', (.06, .06, .065), .6)))
        if i:
            K.cut(body, K.box('earth', (.0085, y-.003, .014), (.0112, y+.003, height+.01), K.material('slot', (.06, .06, .065), .6)))
    parts = [body]
    red = K.material('rocker', (.78, .10, .07), .25)
    y = y1-.026
    K.cut(body, K.box('well', (-.0105, y-.0075, height-.006), (.0105, y+.0075, height+.01), white))
    rocker = K.extrude('rocker', [(-.0100, -.004), (.0100, -.004), (.0100, .0025), (0, .0008), (-.0100, .0032)], y-.007, y+.007, red, .0006, 2, axes='xzy')
    parts.append(K.move(rocker, (0, 0, height-.0015)))
    black = K.material('plug_black', (.05, .05, .055), .45)
    y = step*(outlets-1)
    plug = K.extrude('black_plug', K.rounded_rect((-.0085, y-.016), (.0085, y+.016), .007, 6), height+.0001, height+.027, black, .003, 3)
    neck = K.revolve('neck', [(0, 0), (.0052, 0), (.0050, .004), (.0040, .016), (0, .016)], black, 20)
    K.join(plug, K.move(neck, (0, y, height+.0265)))
    return parts+[plug]


@K.model
def charger(size=(.0178, .026, .032)):
    """Phone charger, blades down, the cable leaves at the top. The origin is the middle of its lower face."""
    white = K.material('charger_white', (.95, .95, .93), .22)
    metal = K.material('blade', (.80, .72, .50), .25, .9)
    x, y, z = size
    body = K.extrude('charger', K.rounded_rect((-x/2, -y/2), (x/2, y/2), .004, 6), 0, z, white, .0022, 3)
    boot = K.revolve('boot', [(0, 0), (.0046, 0), (.0046, .003), (.0034, .0045), (.0036, .0065), (.0029, .008),
                              (.0031, .0100), (.0025, .0115), (.0025, .013), (0, .013)], white, 24)
    K.join(body, K.move(boot, (0, 0, z-.0005)))
    parts = [body]
    for s in (-1, 1):
        parts.append(K.box(f'blade_{s}', (-.0032, s*PITCH-.00075, -.016), (.0032, s*PITCH+.00075, .0005), metal, .0004, 2))
    return parts


@K.model
def mains_plug():
    """Rubber plug at the end of a cord, blades down, the cord leaves at the top. The origin is the middle of its lower face."""
    black, metal = K.material('plug_black', (.05, .05, .055), .45), K.material('blade', (.80, .72, .50), .25, .9)
    keys = [(0, .0125, .0085), (.0015, .0135, .0095), (.014, .0135, .0095), (.024, .0105, .0085), (.030, .0072, .0068),
            (.034, .0066, .0066), (.050, .0048, .0048)]
    body = K.loft('plug', [[(b*x, a*y, z) for x, y in (lambda q: [(cos(t)*(abs(cos(t))**-.45 if abs(cos(t)) > 1e-6 else 0),
            sin(t)*(abs(sin(t))**-.45 if abs(sin(t)) > 1e-6 else 0)) for t in q])
                            ([2*pi*(k+.5)/32 for k in range(32)])] for z, a, b in K.smooth(keys, 3)], black)
    return [body]+[K.box(f'blade_{s}', (-.0032, s*PITCH-.00075, -.016), (.0032, s*PITCH+.00075, .0005), metal, .0004, 2) for s in (-1, 1)]


@K.model
def tv_stand(hook=(-.048, -.090, 1.20), top=1.235):
    """Television on a wheeled stand, seen from behind (-y). Its floor is z = 0, its posts stand at x = -.085 and .085, y = 0.
    hook: a cable hook, a rod that points at the viewer from the plate between the posts and turns up at its tip."""
    black = K.material('stand_black', (.085, .088, .095), .42, .1)
    shell = K.material('tv_back', (.055, .058, .065), .48)
    steel, rubber = K.material('bolt', (.72, .73, .75), .25, .9), K.material('castor', (.03, .03, .032), .7)
    parts = [K.revolve(f'post_{s}', [(0, .115), (.026, .115), (.026, top-.012), (.022, top-.003), (.014, top), (0, top)], black, 40) for s in (-1, 1)]
    for s, p in zip((-1, 1), parts):
        K.move(p, (s*.085, 0, 0))
    for s in (-1, 1):
        for z in (top-.045, .95, .70):
            parts.append(K.move(K.extrude(f'bolt_{s}_{z}', K.circle(.0075, 6), .0262, .0315, steel, .0008, 1), (s*.085, 0, z), (90, 0, 0)))
    for z0, z1 in ((1.165, 1.225), (.66, .72)):              # plates between the posts
        parts.append(K.box(f'plate_{z0}', (-.064, -.006, z0), (.064, .006, z1), black, .002, 2))
    x, y, z = hook
    rod = K.sweep('hook', K.smooth([(x, -.0061, z), (x, -.04, z), (x, y+.030, z), (x, y+.008, z+.006), (x, y, z+.026)], 6), K.circle(.006, 16), black)
    parts += [rod, K.move(K.revolve('hook_nut', [(0, 0), (.013, 0), (.013, .004), (.011, .006), (0, .006)], steel, 24), (x, -.0124, z), (90, 0, 0))]
    K.move(parts[-1], (0, .0063, 0))
    # A slotted mast runs up between the posts and carries a small shelf.
    mast = K.box('mast', (-.024, .012, .60), (.024, .024, 1.78), black, .002, 2)
    for k in range(9):
        c = .74+k*.115
        K.cut(mast, K.extrude('slot', [(p+0, q+c) for p, q in K.rounded_rect((-.0045, -.025), (.0045, .025), .0044, 5)], 0, .04, black, axes='xzy'))
    parts += [mast, K.box('shelf', (-.10, -.06, 1.7801), (.10, .09, 1.788), black, .002, 2)]
    # Base: a spine to the back, one leg across behind the cord, one to the front right.
    foot = K.box('spine', (-.035, -.035, .068), (.035, .27, .115), black, .006, 3)
    K.join(foot, K.box('leg', (-.45, .215, .066), (.45, .265, .106), black, .006, 3))
    K.join(foot, K.move(K.box('front', (0, -.024, .064), (.42, .024, .104), black, .006, 3), rot=(0, 0, -38)))
    K.join(foot, K.box('yoke', (-.112, -.028, .1135), (.112, .028, .125), black, .004, 2))
    parts.append(foot)
    a = -38*pi/180
    for i, (u, v) in enumerate(((-.425, .24), (.425, .24), (.395*cos(a), .395*sin(a)))):
        wheel = K.revolve(f'wheel_{i}', [(0, -.011), (.020, -.011), (.0235, -.008), (.0235, .008), (.020, .011), (0, .011)], rubber, 28)
        parts += [K.move(wheel, (u, v, .0236), (90, 0, 0)), K.box(f'fork_{i}', (u-.012, v+.0125, .020), (u+.012, v+.0165, .0655), black, .0015, 2)]
    # The set: a thin panel, a raised housing with ribs, and rails to the stand.
    W, z0, z1, y0 = .62, .98, 1.68, .075
    parts.append(K.extrude('panel', K.rounded_rect((-W, z0), (W, z1), .008, 4), y0+.028, y0+.052, shell, .003, 2, axes='xzy'))
    back = K.extrude('housing', K.rounded_rect((-W+.03, z0+.02), (W-.03, z1-.05), .03, 6), y0, y0+.0279, shell, .012, 4, axes='xzy')
    for k in range(3):
        c = z0+.16+k*.17
        K.cut(back, K.box('groove', (-W, y0-.01, c), (W, y0+.004, c+.007), shell))
    for k in range(34):                                  # vents
        c = -.50+k*.0125
        K.cut(back, K.box('vent', (c, y0-.01, z1-.13), (c+.005, y0+.005, z1-.085), shell))
    parts.append(back)
    for s in (-1, 1):
        parts.append(K.box(f'rail_{s}', (s*.17-.018, y0-.022, 1.06), (s*.17+.018, y0-.0002, 1.52), black, .002, 2))
    for z in (1.10, 1.44):
        parts.append(K.box(f'cross_{z}', (-.235, .0242, z), (.235, .0528, z+.045), black, .002, 2))
    parts.append(K.move(K.revolve('inlet', [(0, 0), (.0075, 0), (.0075, .012), (.010, .014), (.010, .030), (0, .030)], rubber, 24),
                        (-.347, y0+.016, z0-.0295)))
    return parts
