"""Floors and rooms of flats and offices."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, textures as T


def _plaid(path, n=768):
    """Dark green and grey checks with fine white and yellow lines."""
    y, x = (np.mgrid[0:n, 0:n]+.5)/n
    band = lambda u, lo, hi: ((u >= lo) & (u < hi)).astype(float)
    base = np.asarray([.075, .120, .125])*np.ones((n, n, 1))
    for u in (x, y):
        for lo, hi, rgb, f in ((.05, .25, (.42, .47, .47), .5), (.50, .62, (.012, .028, .032), .7),
                               (.68, .80, (.012, .028, .032), .7), (.140, .165, (.90, .92, .90), .6),
                               (.390, .410, (.78, .62, .18), .7)):
            base = T._mix(base, np.broadcast_to(rgb, base.shape), f*band(u, lo, hi))
    return T._save(path, base*(.94+.12*T._noise(n, n, (96, 96), 5))[..., None])


@K.model
def plaid_umbrella(length=.275, waist=(.0248, .0225), at=.140):
    """Short folding umbrella in green checks, strapped, lying on z = 0 along +x: the round handle starts at the origin, the folds are thickest at x = .09; the black strap at x = `at`,
    half width and half height `waist`. One stiff body: real folds give way a little."""
    cloth, strap = K.material('plaid_cloth', rough=.9, image=_plaid(K.TEX/'plaid_cloth.png')), K.material('plaid_strap', (.030, .042, .045), .8)
    grip = K.material('plaid_grip', (.075, .095, .10), .5)
    a, b = waist
    axis = b+.0005
    #      x, half width, up, down, depth of the folds
    rows = [(.0365, .0150, .015, .015, .02), (.044, .0230, .021, .020, .12), (.060, .0310, .029, .024, .10),
            (.090, .0345, .033, .026, .08), (at-.030, .0300, b+.005, .025, .05), (at-.0135, a+.0004, b+.0004, b+.0004, .0),
            (at+.0135, a+.0004, b+.0004, b+.0004, .0), (at+.032, .0285, b+.0045, .025, .05),
            (at+.070, .0305, .0285, .026, .07), (length-.022, .0285, .027, .025, .06),
            (length-.006, .0235, .021, .020, .05), (length, .0150, .013, .013, .02)]
    n, loops = 132, []
    for i in range(67):
        t = i/66*(len(rows)-1)
        k = min(int(t), len(rows)-2)
        x, w, up, down, f = (rows[k][j]+(rows[k+1][j]-rows[k][j])*(t-k) for j in range(5))
        ring = []
        for j in range(n):
            q = 2*pi*j/n
            c, s = cos(q), sin(q)
            u = (6*q/(2*pi)+13*x) % 1.                       # six folds wound round it, each lying over the next: a slow rise, then a step
            m = 1-1.7*f*(u if u < .86 else (1-u)/.14*.86)
            ring.append((x, m*w*abs(c)**.8*(1 if c > 0 else -1), max(.0002, axis+m*(up if s > 0 else down)*abs(s)**.8*(1 if s > 0 else -1))))
        loops.append(ring)
    folds = K.box_uv(K.loft('folds', loops, cloth), .115)
    K.paint(folds, strap, lambda c, m: abs(c.x-at) < .0130)
    handle = K.move(K.revolve('handle', [(0, 0), (.0130, .0004), (.0150, .003), (.0150, .024), (.0135, .0360), (0, .0360)], grip, 48),
                    (0, 0, axis), (0, 90, 0))
    return [folds, handle]


@K.model
def blinds_office_turned(x0=-2.2, x1=2.0, y0=-2.7):
    """`blinds_office` for a scene in which it stands at an angle: its large surfaces are cut up."""
    from models.appliances import blinds_office
    return K.cut_up(blinds_office(x0=x0, x1=x1, y0=y0))


@K.model
def green_tray_box(size=(.255, .150, .060)):
    """Closed green leather box with a light seam and a small round clasp, its front towards -y; z = 0 is what it stands on."""
    green, seam = K.material('box_green', (.10, .27, .25), .45), K.material('box_seam', (.62, .70, .66), .5)
    metal = K.material('box_clasp', (.80, .82, .80), .25, .8)
    a, b, h = size[0]/2, size[1]/2, size[2]
    parts = [K.box('box', (-a, -b, 0), (a, b, h*.62), green, .0015, 2),
             K.box('seam', (-a+.0008, -b+.0008, h*.62+.0001), (a-.0008, b-.0008, h*.65), seam),
             K.box('lid', (-a, -b, h*.65+.0001), (a, b, h), green, .0015, 2)]
    return parts+[K.move(K.revolve('clasp', [(0, 0), (.007, 0), (.007, .002), (0, .002)], metal, 28), (0, -b-.0001, h*.45), (90, 0, 0))]


@K.model
def seam_lid_bin(open_deg=86., hinge_z=.3045):
    """Cream plastic waste bin, 26 cm deep, with rounded corners, a lid sunk flush into its rim and a grey button in front. Origin on the floor below the hinge line, which
    lies 14 mm behind the bin; the front is at +x, the lid opens towards -x (joint `lid`: 0 = shut)."""
    cream, grey = K.material('seam_cream', (.90, .885, .80), .38), K.material('seam_button', (.55, .57, .58), .4)
    inside = K.material('seam_inside', (.72, .70, .58), .6)
    h, top = hinge_z, hinge_z+.0140
    ring = lambda q, z, r: [(x, y, z) for x, y in K.rounded_rect((.0145+q, -.100+q), (.2785-q, .100-q), r, 8)]
    body = K.loft('bin', [ring(.026, 0, .036), ring(.023, .004, .038), ring(.004, h-.030, .048), ring(0, h-.026, .050),
                          ring(0, top-.002, .050), ring(.002, top, .049)], cream)
    well = lambda q, z, r: [(x, y, z) for x, y in K.rounded_rect((.0145+q, -.100+q), (.2634-q, .100-q), r, 8)]
    K.cut(body, K.loft('well', [well(.030, .008, .034), well(.0095, h-.012, .046), well(.0095, top+.05, .046)], inside))
    K.cut(body, K.box('bed', (.2530, -.0505, top-.004), (.2755, .0165, top+.05), cream))
    K.join(body, K.box('block', (-.012, -.046, h-.070), (.0205, .046, h-.0085), cream, .003, 2))
    K.cut(body, K.box('notch', (-.02, -.0465, h+.0040), (.0290, .0465, top+.05), cream))
    button = K.box('button', (.2540, -.050, top-.0038), (.2750, .016, top+.0004), grey, .0015, 2)
    face = lambda x0, x1, y, z, r: [(a, b, z) for a, b in K.rounded_rect((x0, -y), (x1, y), r, 8)]
    lid = K.loft('lid', [face(.0290, .2505, .0880, .0010, .044), face(.0290, .2505, .0880, .0125, .044),
                         face(.0295, .2490, .0865, .0140, .043), face(.052, .226, .064, .0142, .030),
                         face(.057, .221, .059, .0170, .028)], cream)
    K.cut(lid, K.extrude('hollow', K.rounded_rect((.0310, -.0850), (.2475, .0850), .041, 8), -.02, .0112, cream))
    K.join(lid, K.box('strap', (-.006, -.044, -.0055), (.0350, .044, .0130), cream, .003, 2))
    K.cut(lid, K.box('under', (.0065, -.05, -.02), (.0310, .05, .0095), cream))
    lid.location = (0, 0, h)
    things = [K.move(K.revolve('ball', [(0, 0), (.022, .004), (.034, .020), (.036, .034), (.028, .055), (0, .062)],
                               K.material('seam_blue', (.05, .30, .42), .5), 28), (.100, .035, .0085)),
              K.move(K.box('packet', (-.040, -.028, 0), (.040, .028, .055), K.material('seam_packet', (.62, .66, .60), .35), .004, 2),
                     (.150, -.020, .0085), (0, 0, 20))]
    return [body, button, lid]+things, {'lid': dict(joint='hinge', axis=[0., -1., 0.], limits=[0., radians(100)], q0=radians(open_deg))}
