"""A 40 mm rekeyable padlock held in a bench fixture. Core axis +y."""
import numpy as np

from models import kit as K


def _profile(name, delta, y0, y1, m):
    """Round barrel and flat-sided bible, cut in one pass."""
    r, b = 5+delta, 2.6+delta
    angle = np.arcsin(b/r)
    p = [(r*np.cos(a), r*np.sin(a)) for a in np.linspace(angle, 2*np.pi-angle, 51)] + [(13+delta, -b), (13+delta, b)]
    return K.extrude(name, np.array(p)*.001, y0*.001, y1*.001, m, axes='xzy')


def _tail(name, d, y0, y1, m):
    """Rear cruciform driver with two unequal arms."""
    a, b, c = 3.7+d, 2.6+d, .83+d
    p = [(a, c), (c, c), (c, b), (-c, b), (-c, c), (-a, c), (-a, -c), (-c, -c), (-c, -b), (c, -b), (c, -c), (a, -c)]
    return K.extrude(name, np.array(p)*.001, y0*.001, y1*.001, m, axes='xzy')


@K.model
def lock_plug():
    nickel, brass = K.material('nickel', (.72, .69, .6), .36, .65), K.material('driver', (.72, .51, .23), .4, .6)
    dark = K.material('keyway', (.12, .12, .13))
    core = _profile('plug', 0, 0, 26, nickel)
    K.cut(core, K.box('slot', (-.00072, -.001, -.0033), (.00072, .002, .0033), dark))
    return [core, _tail('tail', 0, 26, 28.5, brass)]


@K.model
def padlock():
    green, steel = K.material('anodized', (.06, .42, .18), .35, .53), K.material('steel', (.66, .68, .72), .26, .8)
    dark, brass = K.material('inside', (.14, .15, .13), .48), K.material('cam', (.77, .51, .22), .4, .67)
    stand = K.material('fixture', (.22, .26, .29))
    body = K.extrude('housing', K.rounded_rect((-.014, -.0095), (.026, .0095), .008), 0, .041, green, axes='xzy')
    K.cut(body, _profile('bore', .20, -1, 26.15, dark))
    K.cut(body, K.disc('seat', .0057, .025, .032, dark, 48, axes='xzy'))
    cam = K.disc('cam', .0054, .0262, .0318, brass, 48, axes='xzy')
    K.cut(cam, _tail('socket', .23, 25, 29.1, dark))
    arc = [(.006+.012*np.cos(a), .061+.012*np.sin(a), 0.) for a in np.linspace(0, np.pi, 28)]
    shackle = K.sweep('shackle', [(.018, .041, 0), *arc, (-.006, .041, 0)], K.circle(.00325, 24), steel, (0, 0, 1))
    return [body, cam, shackle, K.box('support', (-.012, .001, -.031), (.024, .040, -.0095), stand)], dict(
        cam=dict(joint='hinge', axis=[0, 1, 0], limits=[-1.5, 1.5], q0=0.))
