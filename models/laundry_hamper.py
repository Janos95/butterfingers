"""Round laundry hamper, floor at zero."""
from models import kit as K


@K.model
def laundry_hamper():
    straw = K.material('hamper_straw', (.74, .66, .52), .75)
    dark = K.material('hamper_binding', (.13, .11, .095), .8)
    profile = [(0, 0), (.153, 0), (.158, .006)]
    for i in range(1, 27):
        r, z = .158+.0013*i, .006+.012*i
        profile.extend([(r, z-.002), (r-.0015, z)])
    profile.extend([(.197, .334), (.197, .343), (.193, .346), (.184, .346),
                    (.182, .341), (.182, .330), (.148, .012), (0, .012)])
    body = K.revolve('hamper', profile, straw, 64)
    K.paint(body, dark, lambda c, n: c.z > .330 or c.z < .013 or n.x*c.x+n.y*c.y < -.1)
    return [body]
