"""The loose things of hifi4_put_the_umbrella_in_the_locker__0183_967: a compact black umbrella with a C-shaped handle in a crumpled cloth sleeve, and the snack bag that lies in the locker. The lockers are doors.locker_bank."""
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K

M = K.material


@K.model
def curved_handle_umbrella(length=.247, near=(.0360, .0210), far=(.0378, .0070), leg=.0100, thick=.0065, low=-.0110,
                           high=.0405, back=-.118, upper=-.110, twist=28.):
    """One stiff body along +x. The C of the handle stands in the xz plane: x = 0 is the front of its bend, its legs run back to `back` (the lower one, almost in line with the shaft) and `upper`.
    leg, thick: half of the bar's height and width. Then the ends of the ribs, and the sleeve, `length` long, open at the ribs, folded flat at its far end, turned by `twist` degrees against the C."""
    cloth, black, rib = M('sleeve_cloth', (.075, .085, .105), .62), M('c_handle', (.030, .031, .034), .38), M('rib_ends', (.020, .020, .022), .30, .2)
    r = (high-low)/2
    mid, x0 = (high+low)/2, -leg-r
    line = [(x, 0, low) for x in np.linspace(back+leg*.6, x0-.002, 9)]+[(x0+r*cos(a), 0,
             mid+r*sin(a)) for a in np.linspace(-pi/2, pi/2, 21)]+[(x, 0, high) for x in np.linspace(x0-.002, upper+leg*.6,
             9)]
    # The section's first axis stays along y; the legs' ends are rounded.
    def bar(k):
        return K.rounded_rect((-thick*k, -leg*k), (thick*k, leg*k), .0042*k, 4)
    loops, n = [], len(line)
    P = np.array(line)
    for i, p in enumerate(P):
        t = P[min(i+1, n-1)]-P[max(i-1, 0)]
        t /= np.linalg.norm(t)
        side = np.cross(t, [0, 1., 0])
        for d, k in ([(-leg*.6, .55), (-leg*.42, .82), (-leg*.18, .96)] if i == 0 else [])+[(0, 1)]+([(leg*.18, .96),
                      (leg*.42, .82), (leg*.6, .55)] if i == n-1 else []):
            loops.append([tuple(p+t*d+np.array([0, a, 0])+side*b) for a, b in bar(k)])
    handle = K.loft('handle', loops, black)
    # Ferrule and rib ends: a ring of little knobs in one piece, half inside the sleeve.
    m = 48
    ribs = K.loft('ribs', [[(x, w*(1+q*cos(8*a))*cos(a), w*(1+q*cos(8*a))*sin(a)) for a in np.arange(m)*2*pi/m] for x, w, q in ((-.0040, .0075, 0),
            (.0010, .0085, 0), (.0025, .0150, .08), (.0060, .0195, .14), (.0100, .0200, .14), (.0140, .0185, .10),
            (.0300, .0160, .05))], rib)
    # The sleeve: an oval that gets flatter towards its far end, with shallow folds across, up to 1.5 mm.
    s0, loops, t = .008, [], np.arange(m)*2*pi/m
    for f in np.r_[0, .006, np.linspace(.03, .95, 34), .985, 1]:
        a, b = near[0]+(far[0]-near[0])*f-.0025*sin(pi*f), near[1]+(far[1]-near[1])*max(0, (f-.35)/.65)**1.6+.0030*sin(pi*min(1, 1.3*f))*(f < .77)
        k = 1-.05*(f == 0)-.10*(f == 1)
        fold = .0011*sin(47*f)+.0007*sin(83*f+1)
        w = twist*pi/180
        ring = []
        for c in t:
            y, z = (a*k+fold*cos(3*c+9*f)*.6)*cos(c), (b*k+fold*cos(5*c+6*f)*min(1, 1.6*(1-f)))*sin(c)
            y = np.sign(cos(c))*abs(cos(c))**.8*abs(y/max(abs(cos(c)), 1e-9)) if abs(cos(c)) > 1e-9 else 0.
            ring.append((s0+length*f, y*cos(w)-z*sin(w), y*sin(w)+z*cos(w)))
        loops.append(ring)
    sleeve = K.loft('sleeve', loops, cloth)
    hole = K.loft('mouth', [[(x, .82*near[0]*k*cos(c)*cos(w)-.80*near[1]*k*sin(c)*sin(w),
                              .82*near[0]*k*cos(c)*sin(w)+.80*near[1]*k*sin(c)*cos(w)) for c in t] for x, k in ((-.004,
                              1.), (.012, 1.), (.024, .72))], cloth)
    K.cut(sleeve, hole)
    return [handle, ribs, sleeve]


def _snack(path):
    """The bag's upper side: white and yellow, an orange window, red letters across one end."""
    im = Image.new('RGB', (620, 1000), (236, 226, 196))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 880, 620, 1000], fill=(238, 214, 118))
    d.rectangle([0, 0, 40, 1000], fill=(226, 190, 84))
    d.polygon([(60, 90), (415, 60), (430, 850), (70, 850)], fill=(203, 132, 22))
    for k in range(9):
        d.line([(110+9*k, 130+80*k), (380, 170+76*k)], fill=(222, 160, 52), width=14)
    word = Image.new('RGBA', (560, 170), (0, 0, 0, 0))
    ImageDraw.Draw(word).text((280, 80), 'bibigo', fill=(196, 74, 22), font=ImageFont.load_default(170), anchor='mm')
    word = word.rotate(90, expand=True)
    im.paste(word, (440, 250), word)
    im.save(path)
    return path


@K.model
def locker_snack_bag(size=(.092, .145, .024)):
    """A full little foil bag lying on its back, x across, y away from the opening, z = 0 under it, with a flat seam at both ends."""
    w, l, h = size
    side = M('snack_foil', (.90, .85, .70), .35)
    loops, n = [], 44
    for f, k, z in ((0, 1., .0012), (.075, 1., .0012), (.10, .985, .0030), (.17, .965, .0075), (.28, .955, .0110),
                    (.50, .95, .0120), (.72, .955, .0110), (.83, .965, .0075), (.90, .985, .0030), (.925, 1., .0012),
                    (1, 1., .0012)):
        z = z*h/.024
        ring = [(w/2*k*np.sign(cos(a))*abs(cos(a))**.55, l*(f-.5), z+max(z-.0004, .0008)*np.sign(sin(a))*abs(sin(a))**.9) for a in np.arange(n)*2*pi/n]
        loops.append([(x, y, max(0., q)) for x, y, q in ring])
    bag = K.loft('snack', loops, side)
    K.paint(bag, M('snack_print', rough=.33, image=_snack(K.TEX/'locker_snack.png')), lambda q, n: n.z > .2)
    return [K.fit_uv(bag, (-w/2, -l/2), (w/2, l/2))]
