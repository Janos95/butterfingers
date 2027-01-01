"""Adapted from the Neocambrian 11875 tool set, CC BY-NC 4.0.
The rolled shoulder continues the shaft radius into the broader heads.
"""
from models import kit as K


def _room(x0, x1, y0, y1, g, h, floor, wall, light):
    """Floor (its top at g), four walls, a ceiling at h and two lamps: without lamps the pictures are black."""
    f, w = K.material('actuator_floor', floor, .9), K.material('actuator_wall', wall, .8)
    p = [K.box('floor', (x0-.1, y0-.1, g-.05), (x1+.1, y1+.1, g), f),
         K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.05), w),
         K.box('wall_n', (x0, y1, g+.0002), (x1, y1+.1, h-.0002), w),
         K.box('wall_s', (x0, y0-.1, g+.0002), (x1, y0, h-.0002), w),
         K.box('wall_e', (x1+.0002, y0-.1, g+.0002), (x1+.1, y1+.1, h-.0002), w), K.box('wall_w', (x0-.1, y0-.1, g+.0002), (x0-.0002, y1+.1, h-.0002), w)]
    lamp = K.material('actuator_lamp', (1., .98, .95), .5, emit=light)
    return p+[K.box(f'lamp_{i}', (x-.6, y-.6, h-.012), (x+.6, y+.6, h-.0004),
                    lamp) for i, (x, y) in enumerate((((x0+x1)/2-.8, (y0+y1)/2-.4), ((x0+x1)/2+.8, (y0+y1)/2+.4)))]


@K.model
def white_lab_table(x0=-.55, x1=.40, y0=-.42, y1=.48, high=.74):
    """White laboratory table with a dark grey edge, in a plain dark room; the table's top is z = 0."""
    white, dark = K.material('actuator_lab_top', (.80, .78, .75), .4), K.material('actuator_lab_edge', (.13, .14, .14), .5)
    p = [K.box('top', (x0, y0, -.028), (x1, y1, 0), white, .002, 1),
         K.box('edge_w', (x0-.03, y0, -.030), (x0-.0002, y1, .001), dark, .002, 1),
         K.box('edge_e', (x1+.0002, y0, -.030), (x1+.03, y1, .001), dark, .002, 1),
         K.box('foot', (x0+.15, y0+.25, -high+.0002), (x1-.15, y1-.15, -.0282), dark)]
    p += [K.box('screen', (-.60, .62, -high+.0002), (.36, .66, .42), K.material('actuator_black_panel', (.02, .02, .025), .35), .004, 1)]
    return p+_room(-2.2, 2.2, -2.6, 1.2, -high, 1.7, (.30, .30, .31), (.70, .71, .72), 4.)


# --- t81: a big double open-ended spanner and its place in a foam mat (Neocambrian-UMI-1000, episode 11875, CC BY-NC 4.0: NON-COMMERCIAL)
@K.model
def foam_spanner(thick=.0080, head=.0105):
    """Double open-ended spanner 24 x 27 (DIN 3110: 247 long, heads 52 and 57 wide): shaft 24 x 8, heads 10.5 thick, jaws turned by 15 degrees. Lies along y, middle of its under side at 0; one solid."""
    from sims.spanner_in_foam.spanner_in_foam import HEADS, SHAFT
    steel = K.material('actuator_chrome', (.60, .60, .61), .26, .95)
    z0 = (head-thick)/2
    y0, y1 = HEADS[1][0], HEADS[0][0]
    o = K.bevel(K.box('shaft', (-SHAFT, y0, z0), (SHAFT, y1, z0+thick), steel), .0016, 2)
    for i, (y, r, jaw, turn) in enumerate(HEADS):
        s = 1 if y > 0 else -1
        e = .0014
        d = K.move(K.revolve('head',
                             [(0, 0), (r-e-.0006, 0), (r-.0004, e), (r, e+.0008), (r, head-e-.0008), (r-.0004, head-e), (r-e-.0006, head), (0, head)],
                             steel, 72), (0, y, 0))
        neck = K.extrude('neck',
                         [(-SHAFT, y-s*r*1.25), (SHAFT, y-s*r*1.25), (r*.80, y-s*r*.55), (r*.5, y), (-r*.5, y), (-r*.80, y-s*r*.55)][::s],
                         z0*.6, head-z0*.6, steel)
        # Rolled edge continues across the shoulder in the left wrist view.
        K.bevel(neck, .0016, 3)
        o = K.join(K.join(o, neck), d)
        a = K.circle(jaw/2, 32)
        a = [(x, -.004+min(0, q)) for x, q in a if q <= 1e-9]                  # the jaw's round ground, then straight out
        a = sorted(a)
        u = a+[(jaw/2, .06), (-jaw/2, .06)]
        slot = K.move(K.extrude('slot', u, -.01, .03, steel), (0, y, 0), (0, 0, (0 if s > 0 else 180)+turn))
        o = K.cut(o, slot)
    return [o]


@K.model
def dark_foam_mat(size=(.340, .290), thick=.024):
    """Dark grey foam mat with the pocket for the big spanner (its walls are left to the elastic foam: the hole here is wider by that) and the other tools, let in and fixed. Origin under the pocket's middle; top at `thick`."""
    from sims.spanner_in_foam.spanner_in_foam import DEPTH, HEADS, WALL, contour
    foam = K.material('actuator_mat', (.085, .085, .09), .9)
    x0 = -.105
    m = K.box('mat', (x0, -size[1]/2, 0), (x0+size[0], size[1]/2, thick), foam)
    m = K.cut(m, K.extrude('hole', [tuple(p) for p in contour(WALL+.0002)], thick-DEPTH, thick+.01, foam))
    p = [m]
    for i, (y, r, jaw, turn) in enumerate(HEADS):         # the post in each jaw
        s = 1 if y > 0 else -1
        w = jaw/2-.0012
        post = K.extrude('post', [(-w, .004), (w, .004), (w, r-.006), (w*.6, r-.0025), (-w*.6, r-.0025), (-w, r-.006)], thick-DEPTH+.0002, thick, foam)
        p.append(K.move(post, (0, y, 0), (0, 0, (0 if s > 0 else 180)+turn)))
    steel, orange = K.material('actuator_chrome', (.60, .60, .61), .26, .95), K.material('actuator_orange', (.93, .23, .03), .42)
    black, green = K.material('actuator_rod', (.03, .03, .03), .4), K.material('actuator_green', (.02, .38, .12), .3)
    top = thick+.0002
    p += [K.box('t_grip', (-.098, .070, top), (-.034, .086, top+.007), orange, .003, 2),
          K.box('t_rod', (-.0685, -.085, top), (-.0635, .0698, top+.003), black, .001, 1),
          K.box('bolt', (-.078, .108, top), (-.055, .120, top+.005), steel, .002, 1)]
    for n, x, l, w in (('small', .066, .125, .0065), ('middle', .118, .155, .0070)):
        q = K.box(n, (x-w, -l/2+.01, top), (x+w, l/2-.01, top+.003), steel, .0008, 1)
        for s in (-1, 1):
            c = K.move(K.extrude('c', K.circle(w*2.1, 28), top, top+.004, steel), (x, s*(l/2-w),
                                 0))
            c = K.cut(c, K.move(K.box('j', (-w, -.002 if s > 0 else -.03, 0), (w, .03 if s > 0 else .002, .1), steel),
                                 (x, s*(l/2-w), 0), (0, 0, 15)))
            q = K.join(q, c)
        p.append(q)
    p += [K.box('driver_rod', (.1685, .012, top), (.1725, .090, top+.003), steel, .0008, 1),
          K.box('driver', (.162, -.065, top), (.179, .0118, top+.006), green, .0025, 2)]
    return p
