"""Camera with a quick release plate on a small tripod, in loose parts. Numbers in mm unless metres are written.
Camera frame: z = 0 is its underside, the origin the axis of the tripod thread, the lens looks to -y, the grip is at -x."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K
from models import camera_details as trim, workshop_surfaces as workshop
from models.metric_thread import tooth
from models.pipette_rack import _sector

LUGS, TURN, PLAY = ((0., 26.), (126., 24.), (238., 28.)), -60., .14     # middle and half width of the lens's three lugs, degrees; turn to the lock, seen from the front against the clock is +; play at the radius
THROAT, WIDE, DEEP = 23.05, 24.65, 1.50                                  # bore between the camera's lugs, bore in the cut-outs, thickness of its lugs
FACE, AXIS = 17., 33.5                                                   # the mount's ring in front of the thread's axis, the lens axis over the underside
SLOT, DOT, PINR = 25., 45., 27.
D, PITCH = 6.35, 1.27                                                    # 1/4-20
THICK, SKIN = 11.5, 2.5                                                  # the plate and what of it is under the screw's head
TOP, FOOT, EDGE, NECK = 21., 26., 7.5, 4.                                # plate: half widths above and below, where the slope ends (from below), where it begins



def _mats():
    return [K.material(*a) for a in (('camera_black', (.126, .13, .14), .42, .23), ('camera_grip', (.026, .026, .028), .8),
            ('camera_chrome', (.69, .70, .71), .32, .84), ('camera_white', (.93, .93, .91), .5),
            ('camera_dark', (.012, .012, .013), .9))]


def _bore(r, z0, z1, mat):
    return K.extrude('bore', K.circle(r/1e3, 72), z0/1e3, z1/1e3, mat)


@K.model
def tripod_camera_body():
    """Black system camera without its lens, 120 x 67 x 53. Three uneven cut-outs in the mount, a spring pin that locks the lens, a white dot over the mount; in the underside the 1/4 inch thread."""
    black, matt, chrome, white, dark = _mats()
    front = lambda ob: K.move(ob, (0, -FACE/1e3, AXIS/1e3), (90, 0, 0))                    # built with the lens axis up, y to the camera's top
    slab = K.box('body', (-.075, -.014, 0), (.045, .021, .067), black, .003, 3)
    grip = K.extrude('grip', K.mm(K.rounded_rect((-75, -32), (-40, 0), 7, 6)), .002, .061, matt, .003, 2)
    boss = front(K.extrude('boss', K.circle(.0315, 72), -.006, -.0004, black, .0008, 1))
    for ob in (slab, boss):
        K.cut(ob, front(_bore(25.2, -20, 5, dark)))
    K.cut(slab, _bore(6.2, -2, 7.5, dark))
    K.cut(slab, K.box('screen_cut', (-.032, .0202, .010), (.042, .03, .058), dark))
    r = D/2-3*3**.5*PITCH/16+.18
    nut = K.revolve('nut', K.mm([(r+.25*PITCH, 0), (6.1, 0), (6.1, 6), (r+.25*PITCH, 6)]), chrome, 48)
    parts = [slab, grip, boss, nut, tooth(r/1e3, PITCH/1e3, .006, True, chrome, 24, d=D/1e3, play=.00018),
             K.box('screen', (-.0315, .0195, .0105), (.0415, .0208, .0575), K.material('camera_screen', (.02, .025, .035), .12), .0003, 1)]
    parts += [front(K.extrude('sensor', K.circle(.0251, 48), -.0205, -.017, K.material('camera_sensor', (.10, .16, .20), .15))),
              front(K.revolve('ring', K.mm([(WIDE, -9), (30.6, -9), (30.6, -.3), (30.3, 0), (WIDE+.8, 0), (WIDE, -.8)]), chrome, 72))]
    ends = [(c-w-1.5, c+w+1.5) for c, w in LUGS]
    for i in range(3):
        a, b = ends[i][1], ends[(i+1) % 3][0]+(360 if i == 2 else 0)
        parts.append(front(_sector(f'camera_lug_{i}', a, b, [(THROAT, -DEEP), (WIDE+.4, -DEEP), (WIDE+.4, 0), (THROAT+.7, 0), (THROAT, -.7)], chrome)))
    a = LUGS[0][0]-LUGS[0][1]+TURN
    parts.append(front(_sector('stop', a-6, a-.4, [(23.4, -3.4), (WIDE+.4, -3.4), (WIDE+.4, -DEEP+.2), (23.4, -DEEP+.2)], chrome)))
    a = radians(DOT)
    parts.append(front(K.move(K.extrude('dot', K.circle(.0017, 16), -.0036, -.0027, white), (.0355*cos(a), .0355*sin(a), 0))))
    parts += [K.move(K.revolve('shutter', K.mm([(0, -2), (5, -2), (5, .2), (0, .2)]), chrome, 24), (-.060, -.018, .061)),
              K.box('shoe', (-.009, -.006, .0660), (.009, .012, .0671), chrome, .0003, 1)]
    trim.camera(parts)
    a = radians(SLOT+TURN)
    pin = K.move(K.revolve('pin', [(0, -.0040), (.00120, -.0040), (.00120, .0009), (.0009, .0013), (0, .0013)], chrome, 20), rot=(90, 0, 0))
    pin.location = PINR/1e3*cos(a), -FACE/1e3, (AXIS+PINR*sin(a))/1e3
    return [*parts, pin], dict(pin=dict(joint='slide', axis=[0., 1., 0.], limits=[0., .0014], q0=0.))


@K.model
def camera_lens():
    """Black lens, 70 across, 77 high, standing on its bayonet; z = 0 is the face that comes to lie on the camera's ring. White dot on its rim."""
    black, matt, chrome, white, dark = _mats()
    b = THROAT-PLAY
    parts = [K.revolve('barrel', K.mm([(20.6, -5.2), (b-1., -5.2), (b, -4.2), (b, .2), (20.6, .2)]), chrome, 72)]
    for i, (c, w) in enumerate(LUGS):
        parts.append(_sector(f'lug_{i}', c-w, c+w,
                             [(b-.3, -3.1), (WIDE-PLAY-.6, -3.1), (WIDE-PLAY, -2.5), (WIDE-PLAY, -DEEP-.35), (b-.3, -DEEP-.35)],
                             chrome))
    plate = K.revolve('plate', K.mm([(20.6, 0), (29.8, 0), (30.1, .3), (30.1, 2.5), (20.6, 2.5)]), chrome, 72)
    K.cut(plate, K.move(K.box('slot', (PINR/1e3-.002, -.00145, -.001), (PINR/1e3+.002, .00145, .0018), chrome), rot=(0, 0, SLOT)))
    rubber = K.material('camera_rubber', (.022, .022, .024), .75)
    parts += [plate,
              K.revolve('ring', K.mm([(20.6, 2.4), (30.6, 2.4), (31, 3), (31, 15), (30.5, 15.6), (20.6, 15.6)]), black, 60),
              K.revolve('glass', K.mm([(0, 1), (20.7, 1), (20.7, 15), (0, 15)]), dark, 48),
              K.revolve('tube', K.mm([(0, 15.4), (31.5, 15.4), (34.6, 19), (35, 21), (35, 28), (35, 35), (35, 42), (35, 49),
                                    (35, 56), (35, 63), (35, 75), (34, 77), (31, 77), (30, 70), (0, 68)]), rubber, 72),
              K.revolve('front', K.mm([(0, 67), (24, 67.5), (24, 69.4), (12, 71), (0, 71.6)]),
                        K.material('camera_glass', (.05, .06, .10), .05, clear=.4), 48)]
    parts.append(K.move(K.move(K.extrude('dot', K.circle(.0015, 16), .0300, .0313, white), rot=(0, 90, 0)), (0, 0, .0085), (0, 0, DOT)))
    parts.append(_sector('scale', DOT-14, DOT+14, [(34.8, 24.), (35.15, 24.), (35.15, 26.), (34.8, 26.)], white))
    trim.lens(parts)
    return parts


@K.model
def camera_plate():
    """Quick release plate 52 x 42 x 11.5. z = 0 is the side that comes to lie on the camera; below it widens to both sides (x). Recess from below for the screw's head. A white arrow on the underside points to -y, to the lens."""
    black, matt, chrome, white, dark = _mats()
    t = THICK
    ob = K.extrude('plate',
                   K.mm([(-FOOT, -t), (FOOT, -t), (FOOT, -t+NECK), (TOP, -t+EDGE), (TOP, 0), (-TOP, 0), (-TOP, -t+EDGE), (-FOOT, -t+NECK)]),
                   -.021, .021, black, .0006, 1, axes='xzy')
    K.cut(ob, _bore(15.5, -t-1, -SKIN, black))
    K.cut(ob, _bore(3.45, -t, 1, black))
    z0, z1 = (-t-.02)/1e3, (-t+.4)/1e3
    arrow = [K.extrude('arrow', K.mm([(18.4, -15), (20.6, -9), (22.8, -15)][::-1] if False else [(20.6, -17), (23.4, -10), (17.8, -10)]), z0, z1, white),
             K.box('shaft', (.0198, -.0102, z0), (.0214, .012, z1), white)]
    trim.plate(ob)
    return [ob, *arrow]


@K.model
def camera_screw():
    """The plate's screw, 1/4-20. z = 0 is the shoulder of its head, the thread stands up. Under the head a ring that folds down to either side; drawn standing."""
    *_, chrome, white, dark = _mats()
    r, L = D/2-3*3**.5*PITCH/16, SKIN+4.
    root = r-.25*PITCH
    parts = [K.revolve('shank', K.mm([(0, -.4), (root, -.4), (root, L), (0, L)]), chrome, 24),
             K.move(tooth(r/1e3, PITCH/1e3, .0045, False, chrome, 24, d=D/1e3), (0, 0, (L-4.5)/1e3)),
             K.revolve('head', K.mm([(0, -2.4), (8, -2.4), (8.5, -1.9), (8.5, -.4), (8.1, 0), (0, 0)]), chrome, 40)]
    parts += [K.box(f'ear_{s}', ((s*9.2-.9)/1e3, -.002, -.0055), ((s*9.2+.9)/1e3, .002, -.0006), chrome, .0004,
                    1) for s in (-1, 1)]+[K.box(f'arm_{s}', (min(s*7.8, s*10.1)/1e3, -.002, -.0020),
                    (max(s*7.8, s*10.1)/1e3, .002, -.0006), chrome) for s in (-1, 1)]
    trim.screw_head(parts[2])
    ring = [(-8, 1.4), (8, 1.4)]+[(8*cos(a), -6.-8*sin(a)) for a in np.linspace(0, pi, 21)]
    ring = K.extrude('ring', K.mm(ring[::-1]), -.0015, .0015, chrome, .0003, 1, axes='xzy')
    K.cut(ring, K.move(K.extrude('eye', K.circle(.0042, 24), -.01, .01, chrome), (0, 0, -.007), (90, 0, 0)))
    ring.location = 0, 0, -.0042
    return [*parts, ring], dict(ring=dict(joint='hinge', axis=[1., 0., 0.], limits=[-1.52, 1.52], q0=0.))


HINGE = 38.                                                              # the lever's axis from the middle of the head


@K.model
def camera_tripod(high=.150):
    """Small tripod with a quick release head; z = 0 is the table, `high` the floor of the head. At -x a fixed lip, at +x a lever with a cam: open, its flat side looks to the plate; turned by a quarter towards +y it reaches over the plate's slope."""
    black, matt, chrome, white, dark = _mats()
    grey = K.material('camera_grey', (.20, .21, .23), .36, .42)
    h = high*1e3
    lip = K.extrude('lip',
                    K.mm([(-FOOT-.5, h-1), (-FOOT-.5, h+NECK-.1), (-TOP-.5, h+EDGE-.1), (-TOP-.5, h+8.6), (-29.5, h+8.6), (-31, h+7), (-31, h-1)]),
                    -.015, .015, black, .0004, 1, axes='xzy')
    parts = [K.extrude('floor', K.mm(K.rounded_rect((-35, -22), (50, 22), 8, 6)), (h-9)/1e3, h/1e3, black, .0008, 1), lip]
    parts.extend(trim.stand(h))
    R = HINGE-TOP-.4
    low = HINGE-FOOT-.6
    cam = K.revolve('lever', K.mm([(0, .3), (low, .3), (low, NECK-.2), (R, EDGE-.2), (R, 8.8), (0, 8.8)]), chrome, 72)
    K.cut(cam, K.box('flat', (-.03, -.03, -.01), (-(HINGE-FOOT-2.5)/1e3, .03, .03), chrome))
    arm = K.extrude('arm', K.mm([(0, -5), (30, -4.5), (62, -4), (66, 0), (62, 4), (30, 4.5), (0, 5)]), -.0215, -.0095, grey, .001, 2)
    post = K.revolve('post', K.mm([(0, -20), (6, -20), (6, 1), (0, 1)]), chrome, 24)
    lever = K.join(K.join(cam, arm), post)
    lever.name = 'lever'
    lever.location = HINGE/1e3, 0, high
    for ob in parts[:1]:
        K.cut(ob, K.move(_bore(6.5, h-20, h+5, black), (HINGE/1e3, 0, 0)))
    trim.head(parts[0], lever)
    return [*parts, lever], dict(lever=dict(joint='hinge', axis=[0., 0., 1.], limits=[0., 1.80], q0=0.))


@K.model
def camera_table():
    """White work table, z = 0 is its top."""
    return workshop.bench()


@K.model
def camera_workshop():
    """Lab with storage racks. The floor is z = 0."""
    return workshop.workshop()
