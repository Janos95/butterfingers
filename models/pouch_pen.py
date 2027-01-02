"""Double-ended felt pen for the HiFi-UMI pencil pouch scene."""
from models import kit as K


@K.model
def pouch_pen():
    """138 mm end to end, 13 mm rounded caps and an 11 mm grey barrel."""
    ink = K.material('pouch_ink', (.018, .019, .024), .34)
    smoke = K.material('pouch_smoke', (.48, .49, .50), .29)
    silver = K.material('pouch_band', (.65, .66, .67), .28, .3)
    # Distance along pen, half-width, corner radius, all in mm.
    profile = [(-69, 4.8, 3.7), (-68.6, 5.6, 4.2), (-67, 6.3, 4.9),
               (-65, 6.5, 5), (-55, 6.5, 5), (-45, 6.5, 5),
               (-35, 6.5, 5), (-32, 6.5, 5), (-30, 6.15, 5.1),
               (-28, 5.8, 5.2)]
    profile += [(z, 5.5, 5.3) for z in range(-25, 26, 5)]
    profile += [(28, 5.8, 5.2), (30, 6.15, 5.1), (32, 6.5, 5),
                (35, 6.5, 5), (45, 6.5, 5), (55, 6.5, 5),
                (65, 6.5, 5), (67, 6.3, 4.9), (68.6, 5.6, 4.2), (69, 4.8, 3.7)]
    loops = [[(x/1000, y/1000, z/1000)
              for x, y in K.rounded_rect((-w, -w), (w, w), r, 5)]
             for z, w, r in profile]
    pen = K.loft('pen', loops, ink)
    K.paint(pen, smoke, lambda c, n: abs(c.z) < .028)
    K.paint(pen, silver, lambda c, n: .028 < abs(c.z) < .030)
    return [pen]
