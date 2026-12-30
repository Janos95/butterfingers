"""The cabinet of FurnitureBench (makers' mesh, MIT, models/furniture_bench/LICENSE) once more, in a frame whose z runs along its screw neck, as the thread's calculation needs it."""
from math import pi, sqrt

import models
from models import kit as K
from models.furniture_bench import PARTS, UPSIDE, part
from models.threads import arc_ridge


@K.model
def drawer_cabinet():
    """furniture_cabinet_body standing: z = 0 its foot, the shoulder at z = 135 mm, the neck above it up to 160 with its axis at x = y = 0; its open front (the doors) looks to +y."""
    tags = [(134, (0, 0, -.05875), 'back'), (135, (.0275, 0, 0), 'right'), (136, (0, 0, .05875), 'front')]
    if (PARTS / 'cabinet_body.npz').exists():
        body = part('body', 'cabinet_body', tags, UPSIDE, .0725, [(1, -.058, .062, .0075)])
    else:
        body = K.load_part(models.path('drawer_cabinet'), 'body')
    # Drop the original off-centre CAD swept coil component (r < 14 mm, z > 130 mm) and replace
    # with the exact coaxial FurnitureBench circular-arc thread (r_wall=10 mm, arc=2.1875 mm, p=9.375 mm).
    K.strip_components(body, lambda vs: max((v.co.x**2 + v.co.y**2)**.5 for v in vs) < .0145 and min(v.co.z for v in vs) > .130)
    mat = body.data.materials[0]
    p = .009375
    slope = .003125 / sqrt(.004375**2 - .003125**2)
    th = K.move(arc_ridge('thread', .010, .0021875, .0021875, p, 2., pi / 2., .135, mat,
                          fade=p / 12., slope=slope, face=.135, foot=.0015), (-.001, 0, 0))
    return [body, th]
