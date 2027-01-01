"""Triangular spectacle case, hinge at the upper ridge when resting on the seam."""
from math import radians

from models import kit as K


@K.model
def blue_tri_fold():
    navy = K.material('indigo_leather', (.115, .15, .345), .53)
    felt = K.material('ivory_microfibre', (.96, .95, .89), .92)

    def panel(name, outline, y0=-82, y1=82, r=.65):
        return K.extrude(name, [(x*.001, z*.001) for x, z in outline],
                         y0*.001, y1*.001, navy, r*.001, 2, axes='xzy')

    trough = panel('trough', [(-34, 0), (14, 0), (15, 3.6), (28, 3.6),
                              (27, 6), (-26.8, 4), (1, 54), (-1, 57)])
    K.paint(trough, felt, lambda p, n: n.z > .7 or (n.x > .7 and p.z > .007))
    parts = [trough]
    for y in (-82, 79):
        end = panel('end', [(-27, 4), (27, 5.8), (0, 50)], y, y+3)
        K.paint(end, felt, lambda p, n: n.y*y < 0)
        parts.append(end)

    lid = panel('lid', [(-1.4, -.1), (30, -56), (34, -56), (1.4, 1.4)])
    K.paint(lid, felt, lambda p, n: n.x < -.7)
    lid.location = (0, 0, .058)
    lip = panel('lip', [(-18, -1.5), (1, -1.5), (1, 1.5), (-18, 1.5)])
    lip.location = (.033, 0, .0015)
    return parts + [lid, lip], dict(
        lid=dict(joint='hinge', axis=[0, -1, 0], limits=[0, radians(127)]),
        lip=dict(joint='hinge', on='lid', axis=[0, -1, 0], limits=[0, radians(130)]))
