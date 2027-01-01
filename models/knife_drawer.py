"""Knife drawer. Sizes from the films, to about 5 %; the sims' docstrings say how."""

import numpy as np

from models import kit as K

# --- the drawer with the knife block (knife_in_drawer_block) -------------------------------------------------------------
# Frame: x to the right along the drawer's front, y into the cabinet, z = 0 the drawer's floor. The block's upper part begins at y = 0, its left side is x = 0.
SLOTS = ((.016, .040), (.047, .040), (.078, .032), (.109, .032))        # place and depth of the four long slots
KERF, TOP = .0036, .065


@K.model
def knife_block():
    """Wooden knife block for a drawer: four long saw cuts from the front, between them oval hollows with shorter cuts behind; in front a rail on the left, a bar and a sunken floor."""
    wood = K.material('knife_wood', (.80, .55, .31), .5)
    dark = K.material('knife_cut', (.42, .25, .12), .7)
    b = K.box('block', (0, 0, 0), (.143, .262, TOP), wood, .0010, 2)
    for x, deep in SLOTS:
        K.cut(b, K.box('cut', (x-KERF/2, -.01, TOP-deep), (x+KERF/2, .263, TOP+.01), dark))
    for x in (.0315, .0625, .0935, .125):
        K.cut(b, K.extrude('hollow', K.rounded_rect((x-.0085, .030), (x+.0085, .150), .0084, 6), TOP-.014, TOP+.01, wood))
        K.cut(b, K.box('cut', (x-.0013, .140, TOP-.030), (x+.0013, .263, TOP+.01), dark))
    return [b, K.box('rail', (.004, -.145, 0), (.027, -.0002, .025), wood, .0010, 2), K.box('bar', (.0272, -.145, 0), (.143, -.118, .025), wood, .0010, 2),
            K.box('trough', (.0272, -.1178, 0), (.143, -.0002, .008), K.material('knife_wood_floor', (.62, .38, .20), .5))]


def _blade(name, length, height, thick, drop, mat, edge=.0006, point=.78):
    """A blade along +y: its back at z = 0, the cutting edge down, a wedge in section. drop: how far the back comes down at the tip."""
    loops = []
    for y in np.linspace(0, length, 22):
        s = y/length
        lo = -height+(height-drop)*max(0., (s-.35)/.65)**2.2*.98
        hi = -drop*max(0., (s-point)/(1-point))**1.5
        lo = min(lo, hi-.0012)
        w, e = thick/2*(1-.45*s), edge/2
        rows = [0, .25, .5, .75, 1.]
        side = [(w+(e-w)*q, hi+(lo-hi)*q) for q in rows]
        loops.append([(x, y, z) for x, z in side]+[(-x, y, z) for x, z in side[::-1]])
    return K.loft(name, loops, mat)


def _handle(name, y0, y1, half, high, z, mat, step=.005, butt=.004):
    """A rounded handle along y with a ring every 5 mm, for the jaws."""
    loops, n = [], max(2, round(abs(y1-y0)/step))
    for y in np.linspace(y0, y1, n+1):
        k = 1-.30*max(0., 1-abs(y-y0)/.006)**2-.35*max(0., 1-abs(y-y1)/.006)**2
        g = 1+.10*max(0., 1-abs(y-y0)/.03)                 # a little thicker towards the end
        loops.append([(x*k, y, z+q*k*g) for x, q in K.rounded_rect((-half, -high/2), (half, high/2), min(half, high/2)*.62, 3)])
    return K.loft(name, loops, mat)


@K.model
def chef_knife():
    """Chef's knife with a forged neck and a black handle with three steel bands. The heel of the blade at y = 0, its back at z = 0, the tip at y = +.175, the end of the handle at -.145."""
    steel, black = K.material('knife_steel', (.80, .81, .83), .25, .9), K.material('knife_black', (.045, .045, .05), .4)
    band = K.material('knife_band', (.74, .75, .77), .3, .9)
    blade = _blade('blade', .175, .046, .0020, .028, steel)
    neck = K.loft('neck', [[(x, y, z+q) for x, q in K.rounded_rect((-w, -h), (w, h), min(w, h)*.7, 3)] for y, w, h, z in
                           ((.0015, .0011, .0095, -.0125), (-.0030, .0020, .0100, -.0125), (-.0090, .0050, .0105, -.0125),
                            (-.0160, .0070, .0110, -.0125), (-.0252, .0080, .0118, -.0125))], steel)
    handle = _handle('handle', -.145, -.025, .0085, .024, -.0125, black)
    K.paint(handle, band, lambda c, n: any(abs(c.y-y) < .0026 for y in (-.0525, -.0825, -.1125)))
    return [blade, neck, handle]


@K.model
def bread_knife():
    """Long slim knife with a black plastic handle, the one that is in the block already. Same frame as the chef's knife."""
    steel, black = K.material('knife_steel', (.80, .81, .83), .25, .9), K.material('knife_black', (.045, .045, .05), .4)
    ferrule = K.loft('ferrule', [[(x, y, z-.012) for x, z in K.rounded_rect((-w, -.0095), (w, .0095), w*.7, 3)] for y, w in ((.004, .0010),
            (-.001, .0035), (-.018, .0052))], steel)
    return [_blade('blade', .200, .032, .0016, .016, steel, point=.7), ferrule, _handle('handle', -.128, -.0178, .0065, .023, -.012, black)]


@K.model
def knife_drawer():
    """The open drawer under a granite worktop and what lies in it: boxes with wrap at the left wall, a flat grater over the right side of the block, orange and red handles on the right."""
    side, blue = K.material('knife_side', (.66, .70, .74), .5), K.material('knife_blue', (.03, .42, .58), .5)
    floor, stone = K.material('knife_liner', (.25, .27, .30), .7), K.material('knife_granite', (.47, .38, .36), .25)
    brown, steel = K.material('knife_post', (.22, .12, .08), .6), K.material('knife_steel', (.80, .81, .83), .25, .9)
    parts = [K.box('drawer_floor', (-.056, -.170, -.012), (.407, .330, 0), floor),
             K.box('side_left', (-.056, -.170, .0002), (-.040, .330, .080), side, .002, 2),
             K.box('side_right', (.391, -.170, .0002), (.407, .330, .080), side, .002, 2),
             K.box('front_inner', (-.0398, -.170, .0002), (.3908, -.158, .080), side, .002, 2),
             K.box('front', (-.090, -.192, -.030), (.430, -.1702, .105), blue, .004, 3),
             K.revolve('knob', [(0, 0), (.009, 0), (.008, .012), (.017, .022), (.016, .032), (0, .036)], brown, 24)]
    K.move(parts[-1], (.175, -.1915, .040), (90, 0, 0))
    parts += [K.box('worktop', (-.130, .208, .105), (1.10, .800, .135), stone, .004, 3),
              K.box('post', (-.130, .222, -.765), (-.092, .260, .1048), brown, .002, 2),
              K.box('body', (-.0918, .232, -.765), (1.10, .780, -.032), blue, .002, 2),
              K.box('fronts', (.452, .212, -.700), (1.10, .2318, .100), blue, .004, 2),
              K.box('post_right', (.434, .222, -.765), (.4515, .260, .1048), brown, .002, 2)]
    # contents
    yellow, box = K.material('knife_yellow', (.70, .66, .25), .5), K.material('knife_carton', (.08, .08, .09), .5)
    parts += [K.box('wrap', (-.0390, -.060, .0002), (-.0245, .240, .070), yellow, .001, 1),
              K.box('wrap_dark', (-.0235, -.050, .0002), (-.0100, .200, .060), box, .001, 1)]
    g = K.box('grater', (0, 0, 0), (.105, .200, .024), steel, .003, 2)
    parts.append(K.move(g, (.158, .004, .0665), (0, 0, 8)))
    orange, red = K.material('knife_orange', (.93, .55, .08), .5), K.material('knife_red', (.62, .10, .14), .5)
    white = K.material('knife_white', (.85, .88, .90), .4)
    for i, (x, y, a, l, w, m) in enumerate(((.190, -.085, 20, .10, .013, orange), (.215, -.105, 40, .09, .010, orange),
            (.330, -.02, -20, .20, .014, red), (.255, -.13, -65, .08, .011, white), (.360, -.10, 5, .16, .009, white))):
        h = K.revolve(f'thing_{i}', [(0, -l/2), (w*.6, -l/2), (w, -l/2+.008), (w, l/2-.008), (w*.6, l/2), (0, l/2)], m, 20)
        parts.append(K.move(K.move(h, rot=(90, 0, 0)), (x, y, w+.0004), (0, 0, a)))
    tub = K.revolve('tub', [(0, 0), (.075, 0), (.078, .004), (.092, .120), (.096, .121), (.096, .132), (0, .132)],
                    K.material('knife_tub', (.80, .80, .84), .4), 40)
    parts.append(K.move(tub, (.00, .45, .1352)))
    return parts+[K.box('board', (.52, .28, .1352), (.80, .60, .147), white, .005, 3)]
