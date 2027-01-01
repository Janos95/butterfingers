"""DROID's IRIS lab, the small counter beside the fridge in the white flat (July 2023) with its wide drawer, and what stands on it."""
import numpy as np

from models import kit as K, textures as T
from models.casserole_kitchen import _front, _mats


def _bar_pull(name, y, z, mat, long=.146, high=.0120, thick=.0095, back=.0215):
    """Square bar on two posts in front (-x) of a drawer; the bar has points every 5 mm along its length, where jaws may touch it."""
    n = int(np.ceil(long/.005))
    ring = lambda q: [(-back-thick+q, z-high/2+q), (-back-q, z-high/2+q), (-back-q, z+high/2-q), (-back-thick+q, z+high/2-q)]
    bar = K.loft(name, [[(x, y-long/2+long*k/n, w) for x, w in ring(.0008 if k in (0, n) else 0.)] for k in range(n+1)], mat)
    for s in (-1, 1):
        c = y+s*(long/2-.0052)
        bar = K.join(bar, K.box('post', (-back-.003, c-.0050, z-high/2+.0004), (.0004, c+.0050, z+high/2-.0004), mat))
    return bar


def _heap(lx, ly, step=.0005):
    """What lies in the drawer, seen from above: heights (m) and colours on a fine grid. x from the front to the back, y from the middle to the left."""
    x, y = np.meshgrid(np.arange(lx[0], lx[1], step), np.arange(ly[0], ly[1], step), indexing='ij')
    h, rgb = np.full(x.shape, .004), np.broadcast_to([.13, .12, .12], (*x.shape, 3)).copy()

    def lay(on, z, c):
        on &= z > h
        h[on] = z[on]
        rgb[on] = np.broadcast_to(c, rgb.shape)[on]

    def sheet(cx, cy, turn, w, l, z, c, print_=None, seed=0):
        a = np.radians(turn)
        u, v = (x-cx)*np.cos(a)+(y-cy)*np.sin(a), -(x-cx)*np.sin(a)+(y-cy)*np.cos(a)
        on = (abs(u) < w/2) & (abs(v) < l/2)
        top = z+.004*np.sin(18*u+seed)*np.cos(14*v+2*seed)
        lay(on.copy(), top, c)
        if print_ is not None:                           # lines of print and a coloured field
            row = (abs(v) < .38*l) & (abs(u) < .36*w) & (np.floor(u/.004) % 2 == 0) & (np.sin(900*v+seed)+np.sin(410*v) > -.4)
            rgb[on & (h == top) & (row | ((abs(u-.30*w) < .012) & (abs(v+.2*l) < .03)))] = print_

    def band(way, wide, z, c, seed):
        p = np.array(K.smooth([(*q, 0) for q in way], 10))[:, :2]
        best, side, along = np.full(x.shape, 9.), np.zeros(x.shape), np.zeros(x.shape)
        s = 0.
        for a, b in zip(p[:-1], p[1:]):
            n = np.linalg.norm(b-a)
            t = (b-a)/n
            k = np.clip((x-a[0])*t[0]+(y-a[1])*t[1], 0, n)
            q = np.hypot(x-a[0]-k*t[0], y-a[1]-k*t[1])
            near = q < best
            best[near], side[near], along[near] = q[near], ((x-a[0])*t[1]-(y-a[1])*t[0])[near], (s+k)[near]
            s += n
        w = wide/2*(1+.16*np.sin(38*along+seed))
        fold = np.sin(170*side+14*along+seed)+.6*np.sin(330*side-22*along+2*seed)
        lay(best < w, z+.0045*fold+.006*np.sin(16*along+seed)-.010*(best/w)**6, np.array(c)*(1+.13*fold[..., None]))

    white, grey, rose = (.74, .75, .74), (.64, .67, .70), (.75, .66, .68)
    for k, (cx, cy, a, w, l, c, p) in enumerate(((.10, .27, 15, .13, .19, white, (.20, .26, .48)),
            (.21, .30, 70, .14, .17, grey, (.25, .28, .33)), (.32, .25, -20, .13, .19, white, (.55, .30, .40)),
                                                 (.16, .19, -35, .12, .16, white, (.16, .24, .50)),
                                                 (.38, .13, 40, .13, .18, rose, (.60, .35, .45)),
                                                 (.27, .15, 10, .12, .17, white, (.22, .25, .32)))):
        sheet(cx, cy, a, w, l, .032+.006*(k % 3), c, p, k)
    sheet(.38, .05, 4, .085, .085, .058, (.80, .80, .80))
    sheet(.38, .05, 4, .070, .070, .062, (.03, .03, .035))
    red, teal, yellow, blue = (.62, .075, .035), (.015, .15, .13), (.74, .62, .035), (.035, .075, .30)
    for way, wide, z, c, k in (([(.06, .20), (.12, .08), (.09, -.04), (.20, -.10)], .09, .040, red, 1),
                               ([(.33, .10), (.30, -.02), (.36, -.15)], .10, .042, red, 2),
                               ([(.05, .02), (.07, -.09), (.05, -.19)], .07, .038, teal, 3),
                               ([(.09, .17), (.20, .12), (.17, 0), (.27, -.08), (.20, -.16)], .065, .052, yellow, 4),
                               ([(.25, .17), (.13, .11), (.12, -.02), (.09, -.14), (.17, -.21), (.29, -.13)], .080, .061, blue, 5)):
        band(way, wide, z, c, k)
    sheet(.22, -.28, 0, .18, .13, .072, (.78, .74, .74))
    sheet(.22, -.28, 0, .176, .036, .0755, (.60, .06, .13))
    return h, np.clip(rgb, 0, 1)


@K.model
def drawer_nook(top=.1425, ground=-.7725, z0=-.1010, z1=.0660, lights=9., day=3.):
    """White base cabinet with one wide drawer above two doors, in a niche between a wall and a steel fridge, and the room around it.
    x into the wall, the closed drawer's front is at x = 0, looking to -x; y along it, y = 0 its middle, +y on the left hand of somebody who stands before it; z = 0 is the arm's foot.
    The drawer slides out to -x (a joint), its contents belong to it."""
    m = _mats()
    white, wood = m['white'], K.material('casserole_drawer_wood', (.62, .45, .27), .55)
    lamp, sky = K.material('casserole_lamp', (1., .97, .92), .5, emit=lights), K.material('casserole_day', (.86, .93, 1.), .5, emit=day)
    grey, black = K.material('casserole_fridge', (.42, .41, .40), .34, .55), m['black']
    W, L, R, DEEP, WALL = .3875, .425, -.3990, .640, -.112           # half a front, wall on the left, fridge's side, the niche's back, the wall beside the niche
    parts = [K.slab('floor', (-3.2, -3.4, ground-.08), (.9, 3.2, ground), K.material('casserole_floor2', (.36, .31, .255), .5), .9, 1),
             K.box('wall_niche', (DEEP, R-1.2, ground), (DEEP+.1, L+.1, 1.62), m['wall']),
             K.box('wall_left', (WALL, L, ground), (DEEP, L+.1, 1.62), white),
             K.box('wall_side', (WALL, L+.1002, ground), (WALL+.1, 3.2, 1.62), m['wall']),
             K.box('wall_end', (-3.2, 3.2, ground), (WALL+.1, 3.3, 1.62), m['wall']),
             K.box('wall_back', (-3.3, -3.4, ground), (-3.2, 3.3, 1.62), m['wall']),
             K.box('ceiling', (-3.3, -3.5, 1.62), (.9, 3.3, 1.70), m['wall']),
             K.box('wall_right', (-3.2, -3.5, ground), (.9, -3.4, 1.62), m['wall']),
             K.box('skirting', (WALL-.012, L+.0002, ground+.0002), (WALL-.0002, .58, ground+.13), white, .002, 1)]
    # a door in the wall on the left
    parts += [K.box('jamb_a', (WALL-.018, .60, ground+.0002), (WALL-.0002, .69, 1.30), white, .002, 1),
              K.box('jamb_b', (WALL-.018, 1.56, ground+.0002), (WALL-.0002, 1.65, 1.30), white, .002, 1),
              K.box('jamb_c', (WALL-.018, .6902, 1.21), (WALL-.0002, 1.5598, 1.30), white, .002, 1),
              K.box('room_door', (WALL-.010, .6904, ground+.010), (WALL-.0003, 1.5596, 1.2096), white)]
    for i, (a, b) in enumerate(((ground+.12, -.05), (.10, 1.08))):
        parts += [K.box(f'door_field_{i}_{j}', (WALL-.0160, .80+p, a+q), (WALL-.0102, .80+u,
                a+v), white, .001, 1) for j, (p, q, u, v) in enumerate(((0, 0, .65, .03), (0, b-a-.03, .65, b-a),
                (0, .0302, .03, b-a-.0302), (.62, .0302, .65, b-a-.0302)))]
    parts.append(K.sweep('door_handle',
                         [(WALL-.0102, .76, .20), (WALL-.055, .76, .20), (WALL-.060, .765, .20), (WALL-.060, .88, .20)],
                         K.circle(.008, 12), m['nickel'], (0, 0, 1)))
    # the counter, with a low splash of the same stone and white stone behind
    parts += [K.slab('counter', (-.0215, R+.004, top-.040), (DEEP-.0002, L-.0002, top), m['stone'], .8, .002, 1),
              K.slab('splash', (DEEP-.022, R+.004, top+.0002), (DEEP-.0002, L-.0002, top+.11), m['stone'], .8, .001, 1),
              K.slab('splash_left', (.02, L-.022, top+.0002), (DEEP-.0222, L-.0002, top+.11), m['stone'], .8, .001, 1)]
    # cabinet: face frame, body around the drawer's hole, doors
    rail, zb = top-.0402, ground+.085
    parts += [K.box('rail', (.0202, -W, z1+.0015), (.040, W, rail), white),
              K.box('stile_l', (.0, W+.0025, zb), (.040, L-.0004, rail), white),
              K.box('stile_r', (.0202, R+.004, zb), (.040, -W-.0002, rail), white),
              K.box('shelf', (.0202, -W, z0-.030), (DEEP-.0004, W, z0-.004), white),
              K.box('body', (.0202, -W, zb), (DEEP-.0004, W, z0-.0302), m['seam']),
              K.box('kick', (.075, R+.006, ground+.0002), (DEEP-.0004, L-.0006, zb-.0002), black),
              K.box('cheek_l', (.0402, W+.0002, z0-.030), (DEEP-.0004, L-.0004, rail), white),
              K.box('cheek_r', (.0402, R+.004, z0-.030), (DEEP-.0004, -W-.0002, rail), white)]
    for i, (a, b) in enumerate(((-W, .0), (.0, W))):
        parts += _front(f'nook_door_{i}', a, b, zb, z0-.0010, m)
        parts.append(K.move(_bar_pull(f'nook_door_pull_{i}', 0, 0, m['nickel'], .152), (0, (-.030, .030)[i], -.2255), (90, 0, 0)))
    # the drawer: front, bar, a wooden box, its contents
    lo, hi, back = z0+.014, z1-.026, .470
    f = K.box('drawer', (0, -W+.0015, z0+.0015), (.0195, W-.0015, z1), white, .0012, 1)
    f = K.join(f, _bar_pull('bar', 0, -.0125, m['nickel']))
    q = W-.018
    for p, u in (((.0190, -q+.004, lo+.004), (back-.004, q-.004, lo+.012)), ((.0186, -q, lo), (back, -q+.013, hi)),
                 ((.0186, q-.013, lo), (back, q, hi)), ((back-.0134, -q+.002, lo+.001), (back-.0004, q-.002, hi-.001))):
        f = K.join(f, K.box('side', p, u, wood, .001, 1))
    lx, ly = (.0215, back-.0154), (-q+.0145, q-.0145)
    h, rgb = _heap(lx, ly)
    heap = K.material('casserole_drawer_heap', rough=.7, image=T._save(K.TEX/'casserole_drawer_heap.jpg', rgb.transpose(1, 0, 2)[::-1]))
    n = (int((lx[1]-lx[0])/.022), int((ly[1]-ly[0])/.022))
    X, Y = np.linspace(*lx, n[0]+1), np.linspace(*ly, n[1]+1)
    g = h[np.linspace(0, h.shape[0]-1, n[0]+1).astype(int)][:, np.linspace(0, h.shape[1]-1, n[1]+1).astype(int)]
    rows = [[(float(x), float(Y[0]), lo+.006)]+[(float(x), float(y), float(lo+.012+z)) for y, z in zip(Y, r)]+[(float(x),
              float(Y[-1]), lo+.006)] for x, r in zip(X, g)]
    f = K.join(f, K.fit_uv(K.loft('heap', rows, heap), (lx[0], ly[0]), (lx[1], ly[1])))
    parts.append(f)
    # fridge on the right: two doors, a dispenser in the left one, a drawer below; steel, darker than it is bright
    a, front = R-.0060, -.080
    parts += [K.box('fridge', (front+.0602, a-.905, ground+.03), (DEEP-.0002, a, .98), K.material('casserole_fridge_side', (.11, .11, .11), .5), .003, 1),
              K.box('fridge_low', (front, a-.905, ground+.05), (front+.06, a, -.18), grey, .010, 2),
              K.box('fridge_right', (front, a-.905, -.176), (front+.06, a-.456, .97), grey, .010, 2)]
    left = K.box('fridge_left', (front, a-.452, -.176), (front+.06, a, .97), grey, .010, 2)
    K.cut(left, K.box('niche', (front-.02, a-.395, .050), (front+.045, a-.105, .375), K.material('casserole_niche', (.060, .060, .062), .4), .012, 2))
    parts += [left,
              K.box('panel', (front-.0030, a-.400, .3855), (front-.0002, a-.095, .585), K.material('casserole_panel', (.075, .075, .080), .3), .0008, 1),
              K.box('spout', (front+.004, a-.290, .302), (front+.0448, a-.210, .374), black, .004, 1)]
    parts += [K.sweep(f'fridge_bar_{i}',
                      [(front+.002, y, -.10), (front-.050, y, -.08), (front-.056, y, -.02), (front-.056, y, .80), (front-.050, y, .86), (front+.002, y, .88)],
                      K.circle(.011, 12), grey, (0, 1, 0)) for i, y in enumerate((a-.420, a-.488))]
    parts.append(K.sweep('fridge_bar_low',
                         [(front+.002, a-.80, -.25), (front-.050, a-.78, -.25), (front-.050, a-.12, -.25), (front+.002, a-.10, -.25)],
                         K.circle(.011, 12), grey, (0, 0, 1)))
    # wall cupboard with a light under it, lamps and windows of the room
    parts += [K.box('upper', (.30, R+.004, .62), (DEEP-.0002, L-.0002, 1.6198), white, .002, 1),
              K.box('under_light', (.36, R+.06, .6120), (DEEP-.06, L-.06, .6198), lamp),
              K.box('over_fridge', (.10, a-.905, 1.02), (DEEP-.0002, R, 1.6198), white)]
    parts += [K.box(f'lamp_{i}', (x-.20, y-.20, 1.600), (x+.20, y+.20, 1.6198), lamp, .004,
                    1) for i, (x, y) in enumerate(((-.9, .6), (-.9, -1.4), (-2.3, 1.8), (-2.3, -.6)))]
    parts += [K.box(f'window_{i}', (-3.1998, y, -.35), (-3.19, y+1.1, 1.25), sky) for i, y in enumerate((-2.9, -1.5))]
    return K.cut_up([p for p in parts if p is not f])+[f], dict(drawer=dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .400], q0=0.))


@K.model
def nook_things():
    """What stands at the back of the counter: a leather purse, bottles, a pink box with cloths, dark cases. Origin on the counter at the drawer's middle, x to the wall."""
    m = lambda n, c, r=.5, k=0.: K.material('casserole_'+n, c, r, k)
    purse, out = m('purse', (.045, .032, .026), .45), []
    out.append(K.move(K.box('purse', (-.035, -.075, 0), (.035, .075, .085), purse, .012, 3), (.440, .315, .0004), (0, 0, 10)))
    for i, (x, y, r, h, c) in enumerate(((.565, .170, .024, .085, (.20, .08, .02)), (.500, .130, .016, .110, (.62, .48, .20)))):
        out.append(K.move(K.revolve(f'bottle_{i}',
                                    [(0, 0), (r, 0), (r, h*.62), (r*.45, h*.75), (r*.5, h*.77), (r*.5, h), (0, h)],
                                    m(f'bottle_{i}', c, .2), 28), (x, y, .0004)))
    blue = K.revolve('blue_bottle',
                     [(0, 0), (.018, 0), (.018, .080), (.0165, .088), (.012, .100), (.012, .125), (.009, .138), (0, .138)],
                     m('blue_bottle', (.030, .24, .50), .2), 32)
    out += [K.move(blue, (.215, .106, .0004)), K.box('pink_box', (.50, -.090, .0004), (.60, .070, .070), m('pink', (.72, .50, .47), .5), .003, 1)]
    cloth = m('taupe', (.24, .18, .14), .95)
    for i, (x, y, w, d, h, a) in enumerate(((.55, .035, .055, .040, .055, 20), (.55, -.045, .060, .042, .062, -25), (.53, -.120, .034, .030, .050, 40))):
        rows = [[(w*c*s*(1+.12*np.sin(5*t+i)), d*q*s*(1+.12*np.cos(4*t+i)), h*k) for t in np.linspace(0, 2*np.pi, 28,
                  endpoint=False) for c, q in ((np.cos(t), np.sin(t)), )] for k, s in ((0, .85), (.2, 1.), (.5, .95), (.75,
                  .72), (.93, .40), (1., .12))]
        out.append(K.move(K.loft(f'cloth_{i}', rows, cloth), (x, y, .0706 if i < 2 else .0004), (0, 0, a)))
    out += [K.box('case_low', (.46, -.300, .0004), (.60, -.165, .030), m('case', (.030, .030, .034), .5), .003, 1),
            K.box('case_high', (.47, -.290, .0306), (.59, -.175, .056), m('case_b', (.10, .11, .085), .5), .003, 1),
            K.box('tray', (.45, -.385, .0004), (.58, -.310, .045), m('tray', (.62, .62, .60), .4), .003, 1)]
    return out
