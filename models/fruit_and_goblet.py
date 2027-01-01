"""Things of (far starts on tables and counters). Names start with goblet_."""
from math import atan2, cos, pi, sin

import numpy as np

from models import kit as K


@K.model
def clear_pump_bottle(a=.0520, b=.0345, shoulder=.128, neck=.1925):
    """Nearly empty clear bottle of hand soap with a white pump: oval, long side along x, `a` and `b` half its sides, rounded shoulders, a white label in front and behind; the nozzle points towards -x and 30 degrees to +y. Its foot stands on z = 0.
    The jaws hold the round white collar (34 mm), which has points every 4 mm. It has walls and a hollow; the pump's lower end hangs in it."""
    clear, white = K.material('goblet_bottle', (.90, .92, .91), .10, clear=.90), K.material('tripod_pump', (.86, .87, .86), .4)
    label, print_ = K.material('goblet_label', (.84, .85, .85), .55), K.material('goblet_print', (.10, .14, .40), .5)
    n, r = 72, .0135
    ring = lambda x, y, z: [(p[0], p[1], z) for p in ((x*np.sign(cos(t))*abs(cos(t))**.88, y*np.sign(sin(t))*abs(sin(t))**.88) for t in 2*pi*np.arange(n)/n)]
    dome = lambda s, w: [(r-w+(a-r)*(1-(k/s)**2)**.5, r-w+(b-r)*(1-(k/s)**2)**.5, shoulder+(neck-shoulder-w)*k/s) for k in range(1, s+1)]
    out = [(a-.0060, b-.0060, 0), (a-.0025, b-.0025, .0008), (a, b, .0050)]+[(a, b, z) for z in np.linspace(.0050, shoulder, 26)[1:]]+dome(12, 0)
    body = K.loft('bottle', [ring(*q) for q in out], clear)
    w = .0016
    hollow = [(a-.0080, b-.0080, .0030),
              (a-w, b-w, .0080)]+[(a-w, b-w, z) for z in np.linspace(.0080, shoulder, 8)[1:]]+[(x, y, z) for x, y, z in dome(12, w)]
    K.cut(body, K.loft('hollow', [ring(*q) for q in hollow], clear))
    outside = lambda c: (abs(c.x)/a)**2.27+(abs(c.y)/b)**2.27 > .955
    K.paint(body, label, lambda c, m: outside(c) and abs(c.x) < .0360 and .020 < c.z < .113)
    K.paint(body, print_, lambda c, m: outside(c) and c.y > 0 and abs(c.x) < .0360 and .020 < c.z < .030)
    c0, c1, R = neck+.0002, neck+.0287, .0170
    collar = K.revolve('collar', [(0, c0), (R-.0008, c0),
                                  (R, c0+.0008)]+[(R, z) for z in np.linspace(c0+.0008, c1-.0010, 8)[1:]]+[(R-.0010, c1),
                                  (.0125, c1), (.0120, c1+.0045), (.0062, c1+.0060), (.0056, c1+.0120), (.0064, c1+.0200),
                                  (.0085, c1+.0215), (.0085, c1+.0290), (0, c1+.0305)], white, 48)
    head = K.sweep('nozzle', [(.0085, 0, c1+.0262), (-.0100, 0, c1+.0262), (-.0240, 0, c1+.0258), (-.0340, 0, c1+.0225)],
                   K.oval(0, 0, .0034, .0075, .0075, 2.4, 16), white, (0, 0, 1))
    K.join(collar, K.move(head, rot=(0, 0, -30)))
    inside = K.revolve('dip', [(0, .012), (.0032, .012), (.0032, .148), (.0075, .152), (.0080, neck-.0045), (0, neck-.0045)], white, 20)
    return [body, collar, inside]


@K.model
def dana_things():
    """What lies fixed on the maple counter of TRI+52ca9b6a+2023-10-31-17h-03m-54s, in the arm's frame, z = 0 on the counter: a red silicone scraper, a table knife, a fork with a dark handle, a flat bag of snacks, and a fork on the rack's wires."""
    from models.compost_trolley import _spoon_part
    red, steel = K.material('goblet_scraper', (.86, .07, .035), .4), K.material('ts_steel', (.60, .59, .57), .28, .85)
    brown, bag = K.material('goblet_fork_wood', (.16, .055, .03), .5), K.material('goblet_bag', (.30, .55, .50), .35)
    mark = K.material('goblet_bag_print', (.05, .06, .06), .4)
    lie = lambda o, p, q, z: K.move(o, (p[0], p[1], z), (0, 0, np.degrees(atan2(q[1]-p[1], q[0]-p[0]))))
    line = K.smooth([(0, .008), (.110, .0065), (.140, .010), (.152, .024), (.205, .029), (.236, .024), (.238, -.022),
                     (.225, -.028), (.152, -.024), (.140, -.010), (.110, -.0065), (0, -.008)], 3, True)
    parts = [lie(K.extrude('scraper', line, 0, .0085, red, .002, 2), (.8330, .1130), (.7370, .3350), .0002)]
    parts.append(lie(K.extrude('knife',
                               [(0, -.004), (.100, -.0045), (.112, -.010), (.190, -.010), (.212, -.004), (.216, .003), (.110, .0045), (0, .005)],
                               0, .0035, steel, .001, 1), (.7929, -.5076), (.6133, -.3858), .0002))
    fork = _spoon_part('fork_b', steel, .180, fork=True)
    K.paint(fork, brown, lambda c, n: c.x < .085)
    parts.append(lie(fork, (.8750, -.0600), (.7065, -.0660), .0002))
    s = K.loft('bag', [[(x*k, y*k, z) for x, y in K.rounded_rect((-.070, -.048), (.070, .048), .010, 5)] for k, z in ((.93, 0),
            (1., .004), (.97, .013), (.80, .024), (.45, .029))], bag)
    K.paint(s, mark, lambda c, n: abs(c.x) < .045 and c.y > .000 and c.z > .010)
    parts.append(K.move(s, (.9450, -.3350, .0002), (0, 0, -20)))
    parts.append(lie(_spoon_part('fork_c', steel, .170, fork=True), (.5500, .0850), (.6800, .0220), .0705))
    return parts
