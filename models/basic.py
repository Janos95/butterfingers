"""Plain solids for tests and simple parts."""
from models import kit as K
from models.kit import model


@model
def block(size=(.1, .1, .1), r=.002, rgb=(.7, .7, .7), rough=.5):
    x, y, z = size
    return [K.box('block', (-x/2, -y/2, 0), (x/2, y/2, z), K.material('block', rgb, rough), r, 3)]


@model
def bar(length=.3, r=.02, rgb=(.6, .62, .65), rough=.3, metal=.6, sides=64):
    """Round bar along y, axis at the origin."""
    b = K.revolve('bar', [(0, -length/2), (r-.001, -length/2), (r, -length/2+.001), (r, length/2-.001), (r-.001, length/2), (0, length/2)],
                  K.material('bar', rgb, rough, metal), sides)
    return [K.move(b, rot=(90, 0, 0))]


@model
def flap(size=(.12, .16, .04), lid=(.12, .16, .01), joint='hinge', limits=(-3., 3.), q0=0., button=0.):
    """A box and a lid of its own beside it, level with its top, hinged where they meet (angle > 0: down), or sliding away from it. The origin is the hinge. button: travel of a button on the box's far side."""
    m, n = K.material('flap_box', (.3, .4, .6), .5), K.material('flap_lid', (.7, .5, .3), .5)
    x, y, z = size
    a, b, c = lid
    parts = [K.box('box', (-x, -y/2, -z), (-.001, y/2, 0), m, .001, 2), K.box('lid', (.001, -b/2, -c), (a, b/2, 0), n, .001, 2)]
    joints = dict(lid=dict(joint=joint, axis=[0., 1., 0.] if joint == 'hinge' else [1., 0., 0.], limits=list(limits), q0=q0))
    if button:
        parts.append(K.box('button', (-x*.7-.008, -.008, .0005), (-x*.7+.008, .008, .0085), n, .001, 2))
        joints['button'] = dict(joint='slide', axis=[0., 0., -1.], limits=[0., button], q0=0.)
    return parts, joints


@model
def links(first='hinge', second='hinge', size=(.12, .16, .04), lid=(.10, .12, .01), flap=(.08, .10, .008)):
    """A box, a lid beside it, and a flap at the lid's far edge that turns or slides on the lid: a joint on a joint, for tests. All axes along y, or away from the box."""
    (x, y, z), (a, b, c), (d, e, f) = size, lid, flap
    parts = [K.box('box', (-x, -y/2, -z), (-.001, y/2, 0), K.material('links_box', (.3, .4, .6), .5), .001, 2),
             K.box('lid', (.001, -b/2, -c), (a, b/2, 0), K.material('links_lid', (.7, .5, .3), .5), .001, 2),
             K.box('flap', (.001, -e/2, -f), (d, e/2, 0), K.material('links_flap', (.3, .6, .4), .5), .001, 2)]
    parts[2].location = a, 0, 0
    kind = lambda j: dict(joint=j, axis=[0., 1., 0.], limits=[-6., 6.]) if j == 'hinge' else dict(joint=j, axis=[1., 0., 0.], limits=[-.05, .05])
    return parts, dict(lid=dict(kind(first), q0=0.), flap=dict(kind(second), q0=0., on='lid'))
