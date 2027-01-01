"""Room E (WEIRD wooden workshop table by kitchen: 1286 orange bowl pushed to cup)."""
import numpy as np

from models import kit as K


@K.model
def workshop_table(length=2.30, width=.78, ground=-.78, right=None):
    """Long light maple/birch workshop table in front of stainless steel refrigerator and honey-oak kitchen cabinets.
    Origin (0, 0, 0) at front edge center on tabletop top surface (x=0 front edge, +x across table depth, z=0 top). right: how far the table reaches to the right of the origin, where that is not half its length."""
    a = -length / 2 if right is None else -right
    b = a + length
    wood = K.material('wwt_wood', (.78, .65, .44), .36)
    frame = K.material('wwt_frame', (.10, .10, .11), .45)
    oak = K.material('wwt_oak', (.50, .33, .17), .42)
    steel = K.material('wwt_steel', (.52, .54, .56), .26, .88)
    dark = K.material('wwt_dark', (.14, .14, .15), .45)
    wall = K.material('wwt_wall', (.78, .79, .78), .85)
    carpet = K.material('wwt_carpet', (.26, .27, .30), .85)
    stool_top = K.material('wwt_stool', (.68, .54, .34), .45)

    parts = [
        K.box('table_top', (0., a, -.036), (width, b, 0.), wood, .003, 2),
        K.box('apron_f', (.03, a + .05, -.095), (.07, b - .05, -.0365), frame),
        K.box('apron_b', (width - .07, a + .05, -.095), (width - .03, b - .05, -.0365), frame),
    ]
    for lx in (.05, width - .05):
        for ly in (a + .07, 0. if right is None else .5 * (a + b), b - .07):
            parts.append(K.box(f'leg_{lx:.2f}_{ly:.2f}', (lx - .024, ly - .024, ground), (lx + .024, ly + .024, -.037), frame))

    for sy in (-.45, .45):
        parts.append(K.move(K.revolve(f'stool_{sy:.2f}', [(0, -.28), (.155, -.28), (.155, -.255), (0, -.255)], stool_top, 24), (.02, sy, 0.)))

    # Background kitchen wall: tall stainless refrigerator (right), oak cabinets + oven (center-left)
    parts += [
        K.box('fridge', (width + 1.15, -.75, ground), (width + 1.85, .10, 1.18), steel, .008, 2),
        K.box('kitchen_cab_low', (width + 1.15, .15, ground), (width + 1.85, 1.80, .15), oak, .004, 1),
        K.box('kitchen_cab_up', (width + 1.25, .15, .65), (width + 1.85, 1.80, 1.38), oak, .004, 1),
        K.box('dark_shelf', (width + 1.15, -1.60, ground), (width + 1.85, -.80, 1.38), dark, .004, 1),
        # Room enclosure
        K.box('floor', (-2.0, -2.4, ground - .05), (width + 2.0, 2.4, ground), carpet),
        K.box('ceiling', (-2.0, -2.4, 1.75), (width + 2.0, 2.4, 1.82), wall),
        K.box('wall_b', (width + 1.92, -2.4, ground), (width + 2.0, 2.4, 1.75), wall),
        K.box('wall_f', (-2.0, -2.4, ground), (-1.92, 2.4, 1.75), wall),
        K.box('wall_l', (-2.0, 2.32, ground), (width + 2.0, 2.4, 1.75), wall),
        K.box('wall_r', (-2.0, -2.4, ground), (width + 2.0, -2.32, 1.75), wall),
    ]
    lamp = K.material('wwt_lamp', (1., .98, .94), .5, emit=16.)
    for i, ly in enumerate((-.7, .1, .9)):
        parts.append(K.box(f'lamp_{i}', (-.4, ly - .18, 1.70), (.9, ly + .18, 1.748), lamp))
    return parts


@K.model
def workshop_orange_bowl(r=.064, foot=.044, height=.055, wall=.0035):
    """Orange plastic bowl filled halfway with rigid dark-brown dry seeds/beans (heavy enough to slide cleanly when pushed)."""
    org = K.material('wob2_org', (.86, .34, .06), .28)
    beans = K.material('wob2_beans', (.30, .20, .12), .85)
    # Bowl shell + solid recessed fill at z = 0.022 with dense profile points every ~5 mm along wall
    prof = [(0., 0.), (.022, 0.), (foot, 0.)]
    for i in range(1, 10):
        f = i / 10
        rr = foot + (r - foot) * (f ** .75)
        prof.append((rr, f * (height - .003)))
    prof += [(r, height - .002), (r - .001, height), (r - wall, height)]
    for i in range(9, 2, -1):
        f = i / 10
        rr = foot + (r - foot) * (f ** .75) - wall
        prof.append((rr, f * (height - .003)))
    prof += [(foot + .002, .022), (.022, .022), (0., .022)]
    ob = K.revolve('bowl', prof, org, 48)
    K.paint(ob, beans, lambda c, n: c.z < .026 and n.z > .6)
    return [ob]


@K.model
def workshop_paper_cup(r=.041, foot=.029, height=.102, wall=.0025, rgb=(.93, .93, .91)):
    """Handleless white disposable paper cup (matching real DROID WEIRD workshop paper cup)."""
    mat = K.material('wpc_white', rgb, .55)
    prof = [(0., 0.), (.015, 0.), (foot, 0.)]
    for i in range(1, 10):
        f = i / 10
        prof.append((foot + (r - foot) * f, f * (height - .002)))
    prof += [(r + .001, height - .001), (r, height), (r - wall, height)]
    for i in range(9, 0, -1):
        f = i / 10
        prof.append((foot + (r - foot) * f - wall, .005 + f * (height - .007)))
    prof += [(foot - wall, .005), (0., .005)]
    return [K.revolve('cup', prof, mat, 40)]


def _cup(name, x, y, z=0., r=.0405, foot=.028, h=.095):
    prof = [(0, .003), (foot - .003, .003), (foot - .002, 0), (foot, 0), (r - .0012, h - .003), (r, h - .0015),
            (r - .0004, h), (r - .0022, h - .0005), (foot - .002, .006), (0, .006)]
    return K.move(K.revolve(name, prof, K.material('wpc_white', (.93, .93, .91), .55), 40), (x, y, z))


@K.model
def blue_bowl_with_cup():
    """Blue plastic bowl with a paper cup standing in it, as one thing. z=0 at its foot."""
    blue = K.material('wbb_blue', (.01, .20, .62), .3)
    prof = [(0, .001), (.036, .001), (.037, 0), (.041, 0), (.0570, .0425), (.0568, .0436), (.0552, .0434), (.0395, .004), (0, .004)]
    return [K.revolve('blue_bowl', prof, blue, 64), _cup('cup_3', 0, 0, .0041)]


@K.model
def bowl_to_cup_things():
    """What stands on the workshop table and is not moved, in the arm's frame with z = 0 on the table: two paper cups, the coffee carton, the bag of toy bricks, the plush pumpkin on its red plate, two speakers, two pens."""
    m = lambda name, rgb, rough=.5: K.material('wbt_' + name, rgb, rough)
    black = m('black', (.02, .02, .022), .4)
    box = K.box('carton', (0, 0, 0), (.113, .1125, .160), m('carton', (.86, .85, .80), .7), .002, 1)
    K.paint(box, m('carton_top', (.55, .60, .36), .7), lambda c, n: c.z > .156 or n.z > .5)
    toys = K.loft('toys', [[(x * a, y * b, q) for x, y in K.rounded_rect((-1, -1), (1, 1), .45, 6)] for q, a, b in (
        (0, .095, .110), (.012, .105, .120), (.030, .103, .118), (.20, .080, .125), (.245, .045, .120), (.255, .010, .115))],
        m('toy_red', (.62, .07, .05), .3))
    K.paint(toys, m('toy_orange', (.80, .30, .02), .3), lambda c, n: c.z < .03)
    K.paint(toys, m('toy_green', (.10, .50, .14), .3), lambda c, n: c.z > .20)
    for k, (name, rgb) in enumerate((('toy_blue', (.05, .22, .62)), ('toy_yellow', (.80, .62, .08)))):
        K.paint(toys, m(name, rgb, .3), lambda c, n, k=k: .03 < c.z < .20 and int(np.floor(c.x / .04) + np.floor(c.y / .045) + np.floor(c.z / .045)) % 3 == k)
    red = K.revolve('red_plate',
                    [(0, 0), (.080, 0), (.084, .003), (.120, .013), (.1205, .016), (.112, .016), (.080, .006), (0, .006)],
                    m('red', (.50, .018, .014), .25), 72)
    pumpkin = K.revolve('pumpkin',
                        [(.068 * max(np.cos(a), 0) ** .75, .052 + .0455 * np.sin(a)) for a in np.linspace(-np.pi / 2, np.pi / 2, 21)],
                        m('plush', (.78, .34, .0), .95), 56)
    pen = lambda name, mat, length: K.sweep(name, [(0, 0, .0085), (length, 0, .0085)], K.circle(.0083, 16), mat, (0, 0, 1))
    speaker = lambda name, x, y: K.move(K.box(name, (-.022, -.045, 0), (.022, .045, .180), black, .008, 2), (x, y, .0001), (0, 0, -24))
    return [_cup('cup_2', .5410, .1740, .0001), _cup('cup_4', .6040, .1310, .0001),
            K.move(box, (.5663, .3649, .0001), (0, 0, -23)), K.move(toys, (.790, .530, .0001), (0, 0, -29)),
            K.move(red, (.7050, -.0400, .0001)), K.move(pumpkin, (.7050, -.0400, .0001)),
            speaker('speaker_1', .4180, -.3700), speaker('speaker_2', .5100, -.3300),
            K.move(pen('pen', black, .066), (.5098, .1780, .0001), (0, 0, -39)),
            K.move(pen('marker', m('marker', (.70, .05, .04), .3), .133), (.5001, .8022, .0001), (0, 0, -36))]
