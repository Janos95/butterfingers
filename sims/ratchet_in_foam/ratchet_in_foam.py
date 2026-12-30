"""Source: https://holoassist.github.io/ (dataset) | 142.6–145.8 s | Licence: CDLA-Permissive-2.0

Put the ratchet back into its cut-out in the foam of the tool trolley. HoloAssist, R061-15July-ATV, 142.6 to 145.8 s (CDLA-Permissive-2.0).

The person brings the ratchet, a socket on it, in the right hand, held at the neck, and lays it socket up into the front one of two similar empty cut-outs: a wide part for head and neck and a slot for the handle.
Measured in one sharp picture (504 lines, 1.1 pixels) by the plane of the foam: cut-out 226 mm long, wide part 130 x 50 mm, slot 17 mm; ratchet 183 mm long, head 34, neck 10, handle 12 mm; so 2.5 mm to spare on either
side of the handle, whose last 53 mm lie in the slot. The cut-out behind it is 93 mm away, 41 and 12.5 mm wide. Foam 14 mm, cut through to the ribbed rubber. All lengths share one scale, a guess from the usual size of such a
ratchet (+-5 %). STAND-IN: the foam is stiff. Guesses: weight, friction, the lever under the head (left out). The finger tips (14 mm thick each) have 5 mm on either side in the wide part. The path is ours.
"""
import numpy as np

from engine.compile import mat_quat

from engine.materials import loose

NARROW, LONG, THICK = (.226, .0170), .183, .014                # as in models/clips_and_printer.py
GRIP, HIGH = -.092, -.0030                               # where the pads hold the handle: along it, and above the middle of the pads
START = (-.115, -.085, .165), 12.                        # the hand at the start (the middle of the pads), and its turn in degrees


def turn(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def ratchet(p, deg):
    """Place of the ratchet when the pads are at p and the handle lies along x turned by deg."""
    return dict(at=(np.array(p)+turn(deg) @ np.array([-GRIP, 0, HIGH-THICK/2])).tolist(), quat=mat_quat(turn(deg)).tolist())


scene = dict(
    title='Lay the ratchet, with its socket pointing up, into the empty cut-out next to the front edge of the foam, so that it lies flat on the bottom with its handle in the narrow slot, and let go of it',
    task='ratchet_in_foam', exposure=.5, holding=.0085, start_over='path first',
    objects=[
        dict(name='ratchet', model='ratchet', **ratchet(*START), **loose('metal', .26)),
        dict(name='foam', model='ratchet_foam', at=[0, 0, .0001]),
        dict(name='trolley', model='red_trolley', at=[0, 0, 0]),
        dict(name='driver', model='red_driver', at=[-.130, .1975, -.0018], **loose('plastic', 1.4)),
        dict(name='light', model='flat_flashlight', at=[-.360, .030, .0002], **loose('plastic', .12)),
        *[dict(name=f'wrench_{k}', model=('wrench', dict(long=l-.004, open_=.0125)), at=[-.330-l/2, y, .0002]) for k, (y, l) in enumerate(((.135, .20), (.215, .175), (.265, .15), (.315, .135)))],
        dict(name='room', model=('loft', dict(x0=-2.6, x1=2.4, y0=-2.2, y1=2.0, floor='grey', back='white', left='white')), at=[0, 0, -.86]),
    ],
    views=[dict(eye=(.30, -.55, .60), target=(-.08, .02, .02), fov=45), dict(eye=(-.45, -.30, .35), target=(-.08, 0, .02), fov=40)],
)


def success(r):
    p = r.points('ratchet')
    a = r.frame('ratchet')[0] @ np.array([1., 0, 0])
    return dict(flat=r.tilt('ratchet') < 2.5, on_the_bottom=-.001 < p[:, 2].min() < .0025, in_the_front_one=p[:, 0].max() < .003 and p[:, 0].min() > -NARROW[0]-.003 and np.abs(p[:, 1]).max() < .025,
                handle_in_slot=bool(a[0] > .9) and np.abs(p[p[:, 0] < -.14][:, 1]).max(initial=1. if p[:, 0].min() > -.14 else 0) < NARROW[1]/2+.002, still=r.speed('ratchet') < .03,
                released=np.linalg.norm(r.points('ratchet', 'hand'), axis=1).min() > .03, low_mm=1e3*p[:, 2].min(), tilt=r.tilt('ratchet'))
