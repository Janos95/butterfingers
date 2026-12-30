"""(TRI meeting room, DROID 938130c4)."""
from math import radians

import bmesh

from models import kit as K


def _dense(ob, step=.0045):
    """Subdivide long edges of a closed mesh so jaw contacts see vertices every ~4-5 mm."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for _ in range(5):
        long_e = [e for e in bm.edges if e.calc_length() > step]
        if not long_e:
            break
        bmesh.ops.subdivide_edges(bm, edges=long_e, cuts=1, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


@K.model
def wooden_block(size=(.061, .0305, .0305), r=.0012, rgb=(.02, .14, .56), rough=.5):
    """Wooden block with subdivided faces (~4 mm vertex spacing) so jaws never sink into large flat faces."""
    x, y, z = size
    ob = K.box('block', (-x/2, -y/2, 0), (x/2, y/2, z), K.material('wooden_block', rgb, rough), r, 2)
    return [_dense(ob, .0045)]


@K.model
def insulated_travel_mug(r=.044, body=.200, collar=.238, top=.277, cap_r=.021):
    """Beige insulated travel bottle/mug with a cylindrical screw cap (diameter 42 mm) and side carry loop toward -x.
    Cap has z-rings every ~4 mm for reliable jaw grip."""
    beige = K.material('travel_mug_beige', (.72, .56, .30), .42)
    boot = K.material('travel_mug_boot', (.66, .51, .27), .65)
    cap_prof = [(cap_r, collar+(top-.003-collar)*i/9) for i in range(10)]
    prof = [
        (0, .001), (r-.005, .001), (r-.003, 0), (r, .004), (r, .042), (r-.001, .045),
        (r, .050), (r, body-.018), (r*.94, body-.006), (r*.78, body),
        (.034, body+.008), (.035, body+.014), (.035, collar-.004), (.032, collar),
    ] + cap_prof + [(cap_r-.002, top), (0, top)]
    mug = K.revolve('travel_mug', prof, beige, 56)
    K.paint(mug, boot, lambda c, m: c.z < .044)
    # Carry loop attached at the collar toward -x, folded down against the shoulder as in the video.
    loop_pts = K.smooth([
        (-.032, -.014, collar-.010), (-.044, -.020, collar-.022), (-.050, -.018, collar-.046),
        (-.052, 0., collar-.058),
        (-.050, .018, collar-.046), (-.044, .020, collar-.022), (-.032, .014, collar-.010),
    ], 4)
    handle = K.sweep('handle', loop_pts, K.rounded_rect((-.0032, -.0055), (.0032, .0055), .0015, 2), beige, (1, 0, 0))
    return [K.join(mug, handle)]
