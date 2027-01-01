"""TRI's office kitchen on 15 November 2023: white counter with a steel sink under a grey tiled wall, a slanted jar of coffee beans with a steel lid (DROID TRI+52ca9b6a+2023-11-15-15h-02m).

Counter frame: z = 0 the counter's top, x = .065 the tiled wall (+x into it), y from right to left, the sink's left edge at y = .016."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K
from models import textures as T


def _grains(path, pal, g, seed):
    """Small round things side by side, g along the picture's edge."""
    r, n = np.random.default_rng(seed), 1024
    y, x = np.mgrid[0:n, 0:n]*g/n
    best, who = np.full((n, n), 9.), np.zeros((n, n), int)
    px, py, col = r.uniform(0, 1, (g, g)), r.uniform(0, 1, (g, g)), r.integers(0, len(pal), (g, g))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            j, i = (y.astype(int)+dy) % g, (x.astype(int)+dx) % g
            d = (y.astype(int)+dy+py[j, i]-y)**2+(x.astype(int)+dx+px[j, i]-x)**2
            who, best = np.where(d < best, col[j, i], who), np.minimum(best, d)
    return T._save(path, np.array(pal)[who]*(1.1-.8*np.sqrt(best))[..., None])


def _trees(path):
    """Trees and a strip of sky seen through the far window."""
    h, w = 512, 512
    leaf = T._mix([.10, .17, .08], [.42, .50, .25], np.clip(1.6*T._noise(h, w, (60, 60), 3)-.3, 0, 1))
    y = np.mgrid[0:h, 0:w][0]/h
    sky = (y < .30+.35*T._noise(h, w, (8, 8), 3))[..., None]
    return T._save(path, np.where(sky, [.55, .68, .88], leaf))


@K.model
def bean_jar(tilt=45., seat=.155, r=(.0505, .0600)):
    """Glass jar full of coffee beans with a slanted round mouth towards -x, drawn solid but for the mouth. Origin on the counter under the middle of the mouth's rim, which lies `seat` high."""
    glass = K.material('bj_glass', (.62, .65, .65), .08, .05)
    pal = [[.13, .075, .05], [.17, .10, .065], [.09, .055, .04], [.20, .12, .08]]
    beans = K.material('bj_beans', rough=.95, image=_grains(K.TEX/'bj_beans.png', pal, 40, 5))
    side = K.material('bj_side', rough=.5, image=K.TEX/'bj_beans.png')
    rows = [(0, .045, .140, .052, .030), (.006, .036, .150, .061, .034), (.035, .010, .159, .073, .036),
            (.075, -.018, .163, .076, .036), (.115, -.035, .163, .076, .036), (.150, -.030, .161, .075, .036),
            (.180, -.010, .150, .066, .036), (.197, .020, .130, .045, .030)]
    body = K.loft('jar', [[(x, y, z) for x, y in K.rounded_rect((a, -b), (c, b), q, 6)] for z, a, c, b, q in rows], side)
    def lean(ob):
        return K.move(ob, (0, 0, seat), (0, -tilt, 0))
    K.cut(body, lean(K.box('slice', (-.2, -.2, -.012), (.2, .2, .3), beans)))
    neck = lean(K.revolve('neck', [(0, -.034), (r[1]-.003, -.034), (r[1], -.022), (r[1], -.004), (r[1]-.0015, -.001),
                                   (r[1]-.004, 0), (r[0]+.002, 0), (r[0], -.002), (r[0]-.001, -.0239),
                                   (0, -.024)], glass, 48))
    ob = K.join(body, neck)
    K.cut(ob, lean(K.revolve('bore', [(0, -.050), (r[0]-.0012, -.050), (r[0]-.0012, -.0236), (0, -.0236)], beans, 48)))
    K.box_uv(ob, .30)
    n = np.array([-sin(radians(tilt)), 0, cos(radians(tilt))])
    def near(c):
        up = c.x*n[0]+(c.z-seat)*n[2]
        return up, np.linalg.norm(np.array([c.x, c.y, c.z-seat])-n*up)
    K.paint(ob, glass, lambda c, m: -.0235 < near(c)[0] < .001 and r[0]-.002 < near(c)[1] < r[1]+.001 and not (np.dot(m, n) > .9 and near(c)[0] < -.005))
    return [ob]


@K.model
def bean_jar_lid(r=.0610, skirt=.014, plug=(.0480, .010), knob=(.0218, .025), neck=.0135):
    """Polished steel lid: a round plate with an edge, a rubber plug below it (z = 0 is what lies on the jar's rim) and a flat button on a neck; points every 4 mm on the button's edge."""
    steel, rubber = K.material('bl_steel', (.62, .63, .64), .12, .95), K.material('bl_rubber', (.10, .10, .11), .7)
    k, h = knob[0], skirt+knob[1]
    prof = [(0, -plug[1]), (plug[0]-.003, -plug[1]), (plug[0], -plug[1]+.003), (plug[0], -.0004), (plug[0]+.001, 0),
            (r-.001, 0), (r, .002), (r, skirt-.003), (r-.002, skirt-.0008), (r-.008, skirt), (neck+.004, skirt+.0008),
            (neck, skirt+.003), (neck, h-.0145), (k-.002, h-.0125), (k, h-.0105), (k, h-.0065), (k, h-.0025), (k-.002, h),
            (0, h)]
    ob = K.revolve('lid', prof, steel, 48)
    K.paint(ob, rubber, lambda c, n: c.z < -.0003)
    return [ob]


@K.model
def bean_kitchen(sink_x=(-.43, -.038), sink_y=(-.54, .016), depth=.60, ground=-.91):
    """White counter with a steel sink and two taps, grey tiles in straight joints, dark cupboards above and below, a window far left."""
    quartz, steel = K.material('bk_quartz', (.80, .80, .78), .3), K.material('bk_steel', (.42, .43, .44), .35, .8)
    chrome = K.material('bk_chrome', (.75, .77, .79), .12, .95)
    tile, grout = K.material('bk_tile', (.42, .43, .435), .3), K.material('bk_grout', (.62, .63, .62), .8)
    black, brown = K.material('bk_black', (.03, .03, .035), .4), K.material('bk_brown', (.105, .058, .045), .5)
    wall, floor = K.material('bk_wall', (.72, .72, .71), .8), K.material('bk_floor', (.25, .25, .265), .6)
    front = K.material('bk_front', (.10, .10, .11), .25, .6)
    lamp, day = K.material('bk_lamp', (1., .97, .92), .5, emit=11.), K.material('bk_day', rough=.6, image=_trees(K.TEX/'bk_trees.jpg'), emit=.22)
    W, y0, y1, F = .065, -2.0, 1.75, .065-depth
    (sx0, sx1), (sy0, sy1), t = sink_x, sink_y, .032
    parts = [K.box('top_left', (F, sy1, -t), (W, y1, 0), quartz, .0015, 2),
             K.box('top_right', (F, y0, -t), (W, sy0, 0), quartz, .0015, 2),
             K.box('top_front', (F, sy0, -t), (sx0, sy1, 0), quartz, .0015, 2),
             K.box('top_back', (sx1, sy0, -t), (W, sy1, 0), quartz, .0015, 2),
             K.box('curb', (W-.016, y0, .0002), (W, y1, .109), quartz, .001, 1),
             K.box('sink_floor', (sx0-.01, sy0-.01, -.215), (sx1+.01, sy1+.01, -.2002), steel),
             K.box('sink_a', (sx0-.01, sy0-.01, -.20), (sx0, sy1+.01, -t-.0002), steel),
             K.box('sink_b', (sx1, sy0-.01, -.20), (sx1+.01, sy1+.01, -t-.0002), steel),
             K.box('sink_c', (sx0, sy0-.01, -.20), (sx1, sy0, -t-.0002), steel),
             K.box('sink_d', (sx0, sy1, -.20), (sx1, sy1+.01, -t-.0002), steel),
             K.move(K.revolve('drain', [(0, 0), (.045, 0), (.045, .003), (0, .003)], black, 32), ((sx0+sx1)/2, (sy0+sy1)/2, -.20))]
    for n, y, h, reach, q in (('tap_small', -.045, .19, .10, .0085), ('tap', -.29, .33, .19, .0115)):
        x = sx1+.052
        parts += [K.move(K.revolve(f'{n}_foot', [(0, .0002), (.021, .0002), (.021, .006), (.014, .010), (.014, .052), (0, .052)], chrome, 28), (x, y, 0)),
                  K.move(K.revolve(f'{n}_bar', [(0, -.030), (.011, -.030), (.011, .060), (0, .060)], chrome, 20), (x-.0252, y, .046), (90, 0, 90)),
                  K.sweep(f'{n}_neck',
                          K.smooth([(x, y, .0522), (x, y, h*.72), (x-reach*.28, y, h), (x-reach*.78, y, h*.97), (x-reach, y, h*.66)], 6),
                          K.circle(q, 16), chrome, (0, 1, 0))]
    parts.append(K.box('grout', (W+.002, y0, .1092), (W+.03, y1, 1.30), grout))
    for i in range(12):
        z, y = .111+.1*i, .350-.401*6
        while y < y1:
            a, b = max(y+.0015, y0), min(y+.3995, y1)
            if b-a > .01:
                parts.append(K.box(f'tile_{i}_{int(100*(a-y0))}', (W, a, z+.0015), (W+.0018, b, z+.0985), tile))
            y += .401
    parts += [K.box('cupboard', (W-.33, .27, .565), (W-.0004, y1, 1.30), black, .003, 1),
              K.box('cupboard_2', (W-.33, y0, .565), (W-.0004, -1.05, 1.30), black, .003, 1),
              K.box('lower', (F+.03, y0, ground+.08), (W+.03, sy0-.011, -t-.0002), brown),
              K.box('lower_2', (F+.03, sy1+.011, ground+.08), (W+.03, y1, -t-.0002), brown),
              K.box('lower_3', (F+.03, sy0-.0108, ground+.08), (W+.03, sy1+.0108, -.2154), brown),
              K.box('lower_4', (F+.03, sy0-.0108, -.2152), (sx0-.0102, sy1+.0108, -t-.0002), brown)]
    parts += [K.box('oven', (F+.008, .27, ground+.10), (F+.0298, .88, -t-.014), front, .002, 1),
              K.box('oven_rail', (F-.024, .29, -t-.050), (F-.010, .86, -t-.034), steel, .003, 2),
              K.box('washer', (F+.008, -1.15, ground+.10), (F+.0298, -.56, -t-.014), front, .002, 1)]
    parts += [K.box(f'rail_{i}', (F-.024, y-.008, -t-.052), (F+.0078, y+.008, -t-.032), steel) for i, y in enumerate((.32, .83))]
    for i, (a, b) in enumerate(((-.555, -.147), (-.142, .265), (.885, 1.30), (1.305, 1.74))):
        parts.append(K.box(f'door_{i}', (F+.010, a, ground+.10), (F+.0298, b, -t-.014), brown, .001, 1))
        y = (b-.05, a+.05)[i % 2]
        parts += [K.box(f'pull_{i}', (F-.020, y-.006, -.24), (F-.008, y+.006, -.08), black),
                  K.box(f'pull_a_{i}', (F-.0078, y-.006, -.095), (F+.0098, y+.006, -.083), black),
                  K.box(f'pull_b_{i}', (F-.0078, y-.006, -.237), (F+.0098, y+.006, -.225), black)]
    X, A, B, H = -2.6, y0-.4, 3.4, 1.75
    parts += [K.box('floor', (X, A, ground-.04), (W+.10, B, ground), floor),
              K.box('ceiling', (X, A, H), (W+.10, B, H+.04), wall),
              K.box('back', (W+.0302, A, ground+.0002), (W+.10, B, H-.0002), wall),
              K.box('right', (X, A-.04, ground+.0002), (W+.10, A-.0002, H-.0002), wall),
              K.box('front_wall', (X-.04, A, ground+.0002), (X-.0002, B, H-.0002), wall),
              K.box('left_low', (X, B+.0002, ground+.0002), (W+.10, B+.04, -.18), wall),
              K.box('left_top', (X, B+.0002, 1.30), (W+.10, B+.04, H-.0002), wall)]
    view = K.box('trees', (X, B+.0202, -.1798), (W+.10, B+.04, 1.2998), day)
    K.fit_uv(view, (X, -.18), (W+.10, 1.30), (0, 2), True)
    parts += [view, K.box('window_bar', (X, B-.02, .20), (W+.03, B+.02, .24), black)]
    parts += [K.box(f'lamp_{i}', (x-.30, y-.30, H-.03), (x+.30, y+.30, H-.0004), lamp, .01,
                    2) for i, (x, y) in enumerate(((-.9, -1.3), (-.9, -.2), (-.9, 1.1)))]
    return K.cut_up(parts)


@K.model
def bean_counter_things():
    """What stands on the counter and is not touched, in the counter frame: a wooden coffee rack, a steel bin, a coffee machine, a printed napkin, a big spoon, a socket."""
    wood, black = K.material('battery_wood', (.62, .40, .17), .5), K.material('battery_black', (.025, .025, .03), .35)
    dark, white = K.material('battery_dark', (.07, .065, .07), .4), K.material('battery_white', (.80, .80, .77), .6)
    steel, shiny = K.material('battery_steel', (.45, .45, .45), .32, .85), K.material('battery_shiny', (.60, .60, .60), .2, .95)
    amber = K.material('battery_amber', (.55, .30, .10), .5)
    x0, x1, a, b, h = -.068, .044, .414, .670, .200
    parts = [K.box('rack_left', (x0, b-.011, .0002), (x1, b, h-.0112), wood),
             K.box('rack_right', (x0, a, .0002), (x1, a+.011, h-.0112), wood),
             K.box('rack_top', (x0, a, h-.011), (x1, b, h), wood),
             K.box('rack_floor', (x0, a+.0112, .0002), (x1, b-.0112, .010), wood),
             K.box('rack_mat', (x0+.006, a+.013, .0102), (x1-.012, b-.013, .013), black),
             K.box('rack_back', (x1-.0115, a+.0112, .0102), (x1, b-.0112, h-.0112), wood),
             K.box('rack_cover', (x0+.008, a+.004, h+.0002), (x1-.002, b-.004, h+.005), black),
             K.box('rail_l', (x0, .600, .150), (x0+.045, b-.0112, .160), wood),
             K.box('rail_m', (x0, .520, .150), (x0+.045, .566, .160), wood),
             K.box('rail_r', (x0, a+.0112, .150), (x0+.045, .447, .160), wood),
             K.move(K.revolve('press', [(0, 0), (.026, 0), (.026, .120), (.030, .124), (.030, .134), (0, .134)], black, 28), (-.022, .598, .0132)),
             K.move(K.revolve('grinder', [(0, 0), (.036, 0), (.031, .045), (.033, .130), (0, .130)], dark, 28), (-.018, .487, .0132)),
             K.move(K.revolve('cups', [(0, 0), (.029, 0), (.033, .034), (0, .034)], white, 32), (-.010, .622, h+.0052)),
             K.move(K.revolve('lids', [(0, 0), (.034, 0), (.034, .016), (0, .016)], black, 32), (-.006, .546, h+.0052)),
             K.box('card_box', (-.040, .452, h+.0052), (.012, .500, h+.078), black, .003, 2),
             K.box('card', (-.0412, .468, h+.014), (-.0402, .492, h+.068), white),
             K.box('hook', (-.062, b+.0002, .118), (-.016, b+.042, .142), wood), K.sweep('brew_spoon',
                   [(-.040, b+.021, .003), (-.040, b+.021, .1178)], K.circle(.0045, 10), black,
                   (0, 1, 0)), K.move(K.revolve('brew_ball', [(0, -.022), (.014, -.018), (.0215, -.006), (.0215, .006), (.014, .018), (0, .022)], black, 24),
                   (-.040, b+.021, .172)), K.sweep('brew_neck', [(-.040, b+.021, .1422), (-.040, b+.021, .1520)],
                   K.circle(.0045, 10), black, (0, 1, 0)),
             K.move(K.revolve('scoop', [(0, .0002), (.012, .003), (.020, .012), (.022, .022), (.018, .034), (0, .040)], black, 24), (-.098, .560, 0)),
             K.sweep('scoop_grip', [(-.0762, .566, .026), (-.030, .578, .072)], K.circle(.0032, 10), dark, (0, 1, 0))]
    low = [(x, y, .0002) for x, y in K.rounded_rect((-.293, .842), (-.180, 1.080), .030, 5)]
    up = [(x, y, .185) for x, y in K.rounded_rect((-.300, .835), (-.170, 1.088), .034, 5)]
    lid = [[(x, y, z) for x, y in K.rounded_rect((-.302+q, .833+q), (-.168-q, 1.090-q), .034, 5)] for z, q in ((.1852, 0), (.216, 0), (.222, .004))]
    parts += [K.loft('bin', [low, up], steel), K.loft('bin_lid', lid, steel),
              K.box('bin_cover', (-.288, .848, .2222), (-.182, 1.075, .226), black, .002, 1),
              K.box('bin_label', (-.3022, .93, .150), (-.3002, 1.05, .165), white)]
    parts += [K.box('machine_foot', (-.43, 1.115, .0002), (-.06, 1.33, .030), black, .006, 2),
              K.box('machine', (-.23, 1.115, .0302), (-.06, 1.33, .330), black, .012, 3),
              K.box('machine_head', (-.42, 1.125, .205), (-.2302, 1.32, .330), steel, .012, 3),
              K.box('tray', (-.415, 1.135, .0302), (-.245, 1.31, .036), shiny)]
    print_ = K.box('napkin', (-.104, .690, .0002), (.040, .8335, .0022), white)
    parts += [print_, K.box('napkin_2', (-.108, .686, .0024), (.030, .836, .0040), white),
              K.move(K.revolve('mark', [(0, 0), (.017, 0), (.017, .0004), (0, .0004)], dark, 28), (-.058, .744, .0041)),
              K.box('mark_2', (-.085, .706, .0041), (-.030, .709, .0045), dark),
              K.box('mark_3', (-.085, .802, .0041), (-.035, .808, .0045), dark)]
    e, f = np.array([-.300, .701]), np.array([-.388, .538])
    d = (f-e)/np.linalg.norm(f-e)
    parts += [K.sweep('spoon_grip', K.smooth([(*e, .006), (*(e+.06*d), .010), (*(e+.115*d), .006), (*(e+.150*d), .012)], 4),
                      K.oval(0, 0, .0050, .0014, .0014, 2., 14), shiny, (0, 0, 1)),
              K.move(K.loft('spoon_bowl', [[(.031*s*cos(q)*1., .020*s*sin(q), z) for q in np.linspace(0, 2*pi, 28, endpoint=False)] for s, z in ((.35, .0004),
                      (.75, .003), (1., .0105), (.96, .0118), (.70, .0045),
                      (.30, .0020))], shiny), (*(e+.1835*d), 0), (0, 0, np.degrees(np.arctan2(d[1], d[0]))))]
    parts += [K.box('socket', (.0600, .690, .218), (.0648, .765, .330), white, .001, 1),
              K.box('socket_a', (.0590, .712, .282), (.0598, .743, .315), white),
              K.box('socket_b', (.0590, .712, .233), (.0598, .743, .266), white),
              K.box('tag', (.0620, .372, .218), (.0648, .407, .290), black),
              K.box('tag_code', (.0612, .379, .226), (.0618, .400, .252), white)]
    return parts
