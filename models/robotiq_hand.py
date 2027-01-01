"""The Robotiq 2F-85 of the DROID recordings, next to franka_hand. Geometry and linkage: models/robotiq.py.

Hand frame as everywhere, but the origin lies between the pads where they meet: jaws along x, fingers along -z.
The real fingertips stay parallel and swing on an arc: from open to shut they come 13.9 mm forward. Our jaws know one number, the gap, and go straight.
So each jaw slides on a slanted line that is exact when open and at the gap `grip` where the sim's object is held; in between, on the way, it is
up to `error(grip)` behind. The four bars behind the fingertips do not turn: they stand halfway and move with the middle of the real bar.
"""
import bmesh
import numpy as np

from models import kit as K
from models.robotiq import MESHES, OPEN, PAD, SHOWN, SHUT, linkage, spread

CAMERA = (.0048, -.073, .1357)                           # middle of the ZED mini on its bracket, fitted to the finger pins in wrist frames


def at(gap):
    a = np.linspace(0, SHUT, 2000)
    return float(np.interp(-gap, -spread(a)[0], a))


def error(grip):
    """Largest distance in m between the real depth of the pads and that of the straight jaw, for gaps from `grip` to open."""
    a = np.linspace(0, at(grip), 200)
    w, d = spread(a)
    return float(np.abs(d-np.interp(w, [w[-1], w[0]], [d[-1], d[0]])).max())


def part(name, pieces, mat, thick=0., points=0.):
    """Closed shells, each placed by a 4x4. thick: metres added to the face of a pad."""
    bm = bmesh.new()
    for piece, m in pieces:
        z = np.load(MESHES/f'{piece}.npz')
        pos = z['pos'].astype(float)
        if thick and piece == 'pad':
            pos[pos[:, 1] < pos[:, 1].min()+1e-4, 1] -= thick
        v = [bm.verts.new(p) for p in pos @ m[:3, :3].T+m[:3, 3]]
        for t in z['tri']:
            if len(set(t)) == 3:
                try:
                    bm.faces.new([v[i] for i in t])
                except ValueError:                       # drawn twice in the CAD
                    pass
    if points:                                           # the CAD's pad has only its corners: across a smooth handle neither they nor the handle's own would touch, and the engine sees no contact
        co = np.array([v.co for v in bm.verts])
        for k in range(3):
            n = np.eye(3)[k]
            for x in np.arange(co[:, k].min()+points, co[:, k].max()-points/2, points):
                bmesh.ops.bisect_plane(bm, geom=[*bm.verts, *bm.edges, *bm.faces], plane_co=n*x, plane_no=n)
        bmesh.ops.triangulate(bm, faces=bm.faces)
    return K._object(name, bm, mat)


@K.model
def robotiq_hand(grip=0., full=False, points=0.):
    """full: the pads reach as far in as the recorded widths say (85 mm open). The CAD's stand 1.6 mm behind that on each side, so without it the hand
    grips things that are 3.2 mm thicker than its gap and lets go up to 0.2 s too early. points: mesh points on the pads, so many m apart."""
    black, rubber = K.material('robotiq', (.05, .05, .055), .42), K.material('robotiq_pad', (.035, .037, .04), .8)
    a = at(grip)
    shut, wide, half = linkage(a), linkage(0.), linkage(a/2)
    w = spread(a)[0]
    parts = [part('base', [('base', shut['base'])], black),
             part('coupling', [('coupling', shut['coupling'])], K.material('robotiq_grey', (.12, .12, .125), .5))]
    joints = {}

    def slide(name, pieces, middle, posture, mat):
        """A jaw: `posture` moved so that `middle` is right at both ends of the way."""
        p0, p1 = (np.mean([(k[n] @ [*c, 1])[:3] for n, c in middle], 0) for k in (shut, wide))
        axis = (p1-p0)/(OPEN-w)
        now = np.mean([(posture[n] @ [*c, 1])[:3] for n, c in middle], 0)
        shift = np.eye(4)
        shift[:3, 3] = p0-axis*w-now                     # drawn as at a gap of zero
        parts.append(part(name, [(n[1:], shift @ posture[n]) for n in pieces], mat, thick=PAD[0]-.0239 if full else 0.,
                          points=points if name.endswith('_pad') else 0.))
        joints[name] = dict(joint='slide', axis=[float(x) for x in axis])
    for side, name in (('L', 'jaw_left'), ('R', 'jaw_right')):
        slide(name, [side+'inner_finger'], [(side+'inner_finger', (0, 0, 0))], shut, black)
        slide(name+'_pad', [side+'pad'], [(side+'inner_finger', (0, 0, 0))], shut, rubber)
        slide(name+'_outer', [side+'outer_knuckle', side+'outer_finger'], [(side+'outer_knuckle', (0, 0, 0)), (side+'inner_finger', (0, 0, 0))], half, black)
        slide(name+'_inner', [side+'inner_knuckle'], [(side+'inner_knuckle', (0, 0, 0)), (side+'inner_finger', (0, -.0179, .0065))], half, black)
    x, y, z = CAMERA
    shell = K.material('zed', (.06, .06, .065), .45)
    eye = K.box('camera', (-.062, -.0152, 0), (.062, .0152, .0265), shell, .006, 3)
    arm = K.box('bracket', (-.02, .013, .010), (.02, .045, .018), shell, .001, 2)
    for ob in (eye, arm):                                # lenses at z = 0, looking along -z and 21 degrees towards the fingers
        K.move(ob, rot=(21, 0, 0))
        K.move(ob, (x, y, z))
    print(f'pads exact at {1e3*w:.1f} and {1e3*OPEN:.1f} mm, up to {1e3*error(grip):.1f} mm behind in between')
    return parts+[eye, arm], joints
