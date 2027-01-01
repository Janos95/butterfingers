"""Plain solids for tests and simple parts."""
from models import kit as K


@K.model
def block(size=(.1, .1, .1), r=.002, rgb=(.7, .7, .7), rough=.5):
    x, y, z = size
    return [K.box('block', (-x/2, -y/2, 0), (x/2, y/2, z), K.material('block', rgb, rough), r, 3)]


@K.model
def bar(length=.3, r=.02, rgb=(.6, .62, .65), rough=.3, metal=.6, sides=64):
    """Round bar along y, axis at the origin."""
    b = K.revolve('bar', [(0, -length/2), (r-.001, -length/2), (r, -length/2+.001), (r, length/2-.001), (r-.001, length/2), (0, length/2)],
                  K.material('bar', rgb, rough, metal), sides)
    return [K.move(b, rot=(90, 0, 0))]
