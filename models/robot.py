"""Franka Emika Panda from the maker's own meshes, made into closed solids.

franka_arm: nodes link0..link7, each in its link frame (Craig's convention, as in engine/franka.py), and a pedestal for
when no table is under the arm. The engine poses them.
franka_hand: hand frame like the glove's gripper, origin between the pads, jaws along x, fingers along -z, and the same
wrist camera in the same place.
"""
from math import pi, radians
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
import numpy as np

from models import kit as K

SHELL = (.69, .681, .666)
SOLID = Path(__file__).parent/'franka'
REACH = .1034                                            # hand flange -> between the pads
TO_HAND = Matrix.Translation((0, 0, REACH)) @ Matrix(((0, 1, 0, 0), (1, 0, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))


def solid(name, file, tris, frame=None, size=1024):
    """A closed solid thinned to about `tris` triangles. Its colours are painted into a texture from the maker's panels, so their borders stay sharp."""
    z = np.load(SOLID/f'{file}.npz')
    pos, tri, rgb = z['pos'].astype(float), z['tri'], np.round(z['rgb'].astype(float), 2)
    bm = bmesh.new()
    v = [bm.verts.new(p) for p in pos]
    for t in tri:
        bm.faces.new([v[i] for i in t])
    ob = K._object(name, bm, K.material('blank'))
    whole = ob.data
    for more in (1, 1.04, 1.08, 1.12, 1.17, 1.22, 1.3, 1.4, 1.6):      # thinning can pinch the surface; then keep a little more
        ob.data = whole.copy()
        K._apply(ob, 'DECIMATE', ratio=min(1., more*tris/len(whole.polygons)))
        try:
            K.finish(ob)
            break
        except ValueError:
            continue
    colours = np.array([look(c) for c in rgb])
    ob.data.materials.clear()
    if len(np.unique(colours, axis=0)) == 1:
        ob.data.materials.append(K.material('franka_white', SHELL, .228))
    else:
        ob.data.materials.append(K.material(f'franka_{file}', rough=.21 if file == 'link7' else .235,
                                            metal={'link7': .62, 'finger': .58}.get(file, 0), image=paint(ob, file, size)))
    if frame:
        ob.data.transform(frame)
        K.finish(ob)
    ob.data.normals_split_custom_set(shade(ob, file, frame).tolist())
    return ob


def panels(file):
    """The maker's own open panels of a link as search trees: one with all, one for each colour."""
    z = np.load(SOLID/'panels.npz')
    pos, tri, rgb = z[f'{file}_pos'].astype(float), z[f'{file}_tri'], np.round(z[f'{file}_rgb']/255, 2)
    names, ids = np.unique(rgb, axis=0, return_inverse=True)
    return BVHTree.FromPolygons(pos.tolist(), tri.tolist()), ids.reshape(-1), np.array([look(c) for c in names])


def shell(ob, file, frame, step=.001):
    """Points on the maker's panels that one sees from outside, with the maker's normals there. Not the panels' inner sides, nor their cut
    edges in the seams, nor what lies under another panel."""
    z = np.load(SOLID/'panels.npz')
    pos, tri, nrm = z[f'{file}_pos'].astype(float), z[f'{file}_tri'], z[f'{file}_nrm']/127
    if frame:
        turn = np.array(frame)
        pos, nrm = pos @ turn[:3, :3].T+turn[:3, 3], nrm @ turn[:3, :3].T
    every, mine = BVHTree.FromPolygons(pos.tolist(), tri.tolist()), BVHTree.FromObject(ob, bpy.context.evaluated_depsgraph_get())
    a, u, v = pos[tri[:, 0]], pos[tri[:, 1]]-pos[tri[:, 0]], pos[tri[:, 2]]-pos[tri[:, 0]]
    k = np.repeat(np.arange(len(tri)), np.ceil(np.linalg.norm(np.cross(u, v), axis=1)/2/step**2*1.5).astype(int))
    w = np.random.default_rng(0).random((len(k), 2))
    w[w.sum(1) > 1] = 1-w[w.sum(1) > 1]
    p, n = a[k]+u[k]*w[:, :1]+v[k]*w[:, 1:], nrm[k, 0]*(1-w.sum(1))[:, None]+nrm[k, 1]*w[:, :1]+nrm[k, 2]*w[:, 1:]
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
    ok = np.zeros(len(p), bool)
    for i, (x, d) in enumerate(zip(p.tolist(), n.tolist())):
        x, d = Vector(x), Vector(d)
        at, out, _, _ = mine.find_nearest(x)
        ok[i] = (at-x).dot(out) < .0015 and d.dot(out) > .2 and every.ray_cast(x+d*2e-4, d, .006)[0] is None
    return p[ok], n[ok]


def shade(ob, file, frame=None, near=.002, edge=40):
    """A normal for every corner of the thinned solid, taken from the maker's surface over it: the triangles tilt a little in the seams between
    the panels, and with their own normals each would show as a dark or light nick. Edges of the maker's stay sharp."""
    p, n = shell(ob, file, frame)
    tree = KDTree(len(p))
    for i, x in enumerate(p.tolist()):
        tree.insert(x, i)
    tree.balance()
    unit = lambda x: x/max(np.linalg.norm(x), 1e-12)
    side = []                                            # where each triangle looks, by the maker's surface; where that has none within 3 mm, as it lies
    for f in ob.data.polygons:
        own = unit(np.mean([ob.data.vertices[i].normal for i in f.vertices], 0))
        ids = [i for _, i, far in tree.find_n(f.center, 24) if far < .003]
        ids = np.array(ids, int)[n[ids] @ own > .3] if ids else ids
        side.append(unit(n[ids].sum(0)) if len(ids) > 5 else np.array(f.normal))
    out, at = np.zeros((len(ob.data.loops), 3)), {}
    for f in ob.data.polygons:
        for loop, v in zip(f.loop_indices, f.vertices):
            at.setdefault(v, []).append((loop, side[f.index], f.area))
    sharp = np.cos(np.radians(edge))
    for v, corners in at.items():
        x = ob.data.vertices[v].co
        found = tree.find_range(x, 2*near)
        if len(found) < 12:
            found = tree.find_n(x, 12)
        ids, far = np.array([i for _, i, _ in found]), np.array([d for _, _, d in found])
        weight = np.exp(-(np.maximum(far-far.min(), 0)/near)**2)
        while corners:                                   # the corners that belong to one smooth surface get one normal
            group, rest = [corners.pop(0)], corners
            grew = True
            while grew:
                grew = [c for c in rest if any(c[1] @ g[1] > sharp for g in group)]
                rest = [c for c in rest if not any(c is g for g in grew)]
                group += grew
            corners = rest
            main = unit(sum(g[1]*(g[2]+1e-9) for g in group))
            use = weight*(n[ids] @ main > sharp)
            out[[g[0] for g in group]] = unit(use @ n[ids]) if use.sum() > .5 else main
    return out


def seen(tree, ids, p, n, off=.003):
    """The colour one sees at p from outside: of the outermost panel within `off` along the normal, so where a dark and a white panel lie
    on each other the outer one wins, not chance. In the seams, where the ray meets none, of the nearest panel."""
    hit = tree.ray_cast(p+n*off, -n, 2*off)
    return ids[(hit if hit[0] is not None else tree.find_nearest(p))[2]]


def enamel(file, xyz, image):
    """Shell mould lines and fittings in the local frame of each link, in mm."""
    x, y, z = (xyz*1000).T
    white = image.min(1) > .58
    image[white] = np.asarray(SHELL)**2.2
    # Soft rub marks and sparse dust at the mould joints.
    mottling = np.sin(.25*x+.31*z)*np.cos(.17*y-.11*z)
    image[white] *= (1+.014*mottling)[white,None]
    dust = np.mod(np.sin(41.3*x+76.2*y+23*z)*1471, 1)
    image[white & (dust < .002)] *= .8

    def joint(d, side=True):
        image[side & (abs(d) < 1.8)] *= .92
        image[side & (abs(d) < .39)] *= .24
        image[side & (abs(d-.62) < .18)] *= 1.12

    def screw(u, v, side):
        r = np.hypot(u,v)
        image[side & (r < 2.85)] = .075
        image[side & (r < 2.25)] = .32
        image[side & (r < 1.25)] = .017

    if file == 'finger':
        image[:] = [.466, .478, .49]
        pad = (y < 9.42) & (z > 36.05)
        image[pad] = (.009+.002*np.cos(6*x[pad]))[:,None]
        joint(z-36.05, y > 9.4)
        screw(x,z-45,y > 11.)
        for a in (16.,22.5):
            screw(y-a,z-9,abs(x) > 5)
    elif file == 'hand':
        joint(z-55,abs(y) < 99)
        joint(abs(x)-15.5,z > 1)
        for a in (-90.,90.):
            screw(y-a,z-48,abs(x) > 18)
            screw(y-a,z-9,abs(x) > 18)
        # Brushed guide, recessed slots and the lead moulded into the hand.
        guide = (abs(y) < 69) & (abs(z-17) < 6) & (abs(x) > 15)
        image[guide] = (.30+.024*np.sin(7*z[guide]))[:,None]*[.93,.98,1.]
        image[(abs(y) < 35) & (abs(z-17) < 4) & (abs(y%3.6-1.8) < .81) & guide] = .022
        image[(z < -8.5) & (y < -34) & (abs(x) < 7)] = .019
    elif file == 'link7':
        barrel = np.hypot(x,y) < 44.2
        image[barrel] = (.395+.021*np.sin(8*z[barrel]))[:,None]*[.96,.99,1.04]
        for a in (53,62,96,103):
            joint(z-a,barrel)
        joint(x-y,~barrel)
        image[~barrel & ~white] *= .52
    elif file == 'link6':
        joint(x-88, y < 55)
        joint(y+48)
        for a in (-23.,23.):
            screw(y+24,z-a,x > 96)
        # Wrist control pad, including its recessed centre and direction keys.
        # The face slopes from 80 mm to 62 mm across the wrist. Cover the
        # entire old panel boundary, including the low end of the rim.
        r = np.hypot((x-88.7)*.974, z)
        cap = (y > 55) & (r < 39)
        rim = np.clip((r[cap]-34)/.65, 0, 1)[:, None]
        grey = .014+.024*np.clip((31.3-r[cap])/.6, 0, 1)[:, None]
        image[cap] = grey*(1-rim) + np.asarray(SHELL)**2.2*rim
        image[cap & (r < 6)] = .41
        image[cap & (r < 4.9)] = .16
        image[cap & (r > 10) & (r < 15) & (np.minimum(abs(x-88),abs(z)) < 1.1)] = .55
        for u,v,c in [(88,25,(.48,.015,.01)),(88,-25,(.01,.51,.08)),(63,0,(.02,.24,.56)),(113,0,(.02,.24,.56))]:
            image[cap & (np.hypot(x-u,z-v) < 1.6)] = c
    elif file == 'link0':
        joint(z-111)
        image[(z > 118) & (z < 123)] = [.039,.33,.32]
        image[z < 4] *= .27
    else:
        joint(x,white & (y < 47))
        for a in (-27.,27.):
            screw(x-a,z+28,(y < -31) & white)


def paint(ob, file, size, fine=4):
    """Unwrap the thinned solid and give every texel the colour of the maker's panel over it; on a border the mean of fine x fine points."""
    bpy.ops.object.select_all(action='DESELECT')
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    while ob.data.uv_layers:
        ob.data.uv_layers.remove(ob.data.uv_layers[0])
    ob.data.uv_layers.new(name='UVMap')
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=radians(66), island_margin=.006)
    bpy.ops.object.mode_set(mode='OBJECT')
    tree, ids, colours = panels(file)
    kind, face = np.full((size, size), -1), np.full((size, size), -1)
    done = np.zeros((size, size), bool)
    uv = ob.data.uv_layers['UVMap'].data
    faces = []
    xyz = np.zeros((size, size, 3))
    for f in ob.data.polygons:
        q = np.array([uv[i].uv for i in f.loop_indices])*size-.5
        p = np.array([ob.data.vertices[i].co for i in f.vertices])
        e = np.array([q[1]-q[0], q[2]-q[0]]).T
        n = np.array([ob.data.vertices[i].normal for i in f.vertices])      # smooth ones: a small tilted triangle must not look for its panel sideways
        faces.append((p, q[0], None, n))
        if abs(np.linalg.det(e)) < 1e-9:
            continue
        faces[-1] = p, q[0], np.linalg.inv(e), n
        lo, hi = np.maximum(np.floor(q.min(0))-1, 0).astype(int), np.minimum(np.ceil(q.max(0))+2, size).astype(int)
        x, y = [k.ravel() for k in np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]))]
        s, t = faces[-1][2] @ (np.stack([x, y])-q[0][:, None])
        edge = 1.5/np.sqrt(abs(np.linalg.det(e)))          # a little over the border, for filtering
        ok = (s >= -edge) & (t >= -edge) & (s+t <= 1+edge)
        inside = (s >= 0) & (t >= 0) & (s+t <= 1)
        for i in np.flatnonzero(ok & (inside | ~done[y, x])):
            w = np.array([1-s[i]-t[i], s[i], t[i]])
            kind[y[i], x[i]] = seen(tree, ids, Vector(w @ p), Vector(w @ n).normalized())
            face[y[i], x[i]] = f.index
            xyz[y[i], x[i]] = w @ p
            done[y[i], x[i]] = inside[i] or done[y[i], x[i]]
    for _ in range(2):                                     # single specks, where a ray slips between two panels, take the colour around them
        near = np.stack([np.roll(kind, d, (0, 1)) for d in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))])
        votes = np.stack([(near == k).sum(0) for k in range(len(colours))])
        alone = (kind >= 0) & (np.take_along_axis(votes, np.maximum(kind, 0)[None], 0)[0] <= 1) & (votes.max(0) >= 5)
        kind[alone] = votes.argmax(0)[alone]
        print(f'{file}: {alone.sum()} specks', flush=True)
    linear = colours**2.2
    image = linear[np.maximum(kind, 0)]
    mixed = np.zeros((size, size), bool)                   # texels with another colour beside them
    for axis in (0, 1):
        a, b = [np.take(kind, range(*r), axis) for r in ((0, size-1), (1, size))]
        other = (a != b) & (a >= 0) & (b >= 0)
        for r in ((0, size-1), (1, size)):
            mixed[tuple(slice(*r) if k == axis else slice(None) for k in (0, 1))] |= other
    at = (np.arange(fine)+.5)/fine-.5
    for y, x in np.argwhere(mixed):
        p, q, back, n = faces[face[y, x]]
        st = back @ (np.stack([k.ravel() for k in np.meshgrid(x+at, y+at)])-q[:, None])
        image[y, x] = np.mean([linear[seen(tree, ids, Vector(w @ p), Vector(w @ n).normalized())] for w in np.stack([1-st.sum(0), *st], 1)], 0)
    have = kind >= 0
    colour = image[have]
    enamel(file, xyz[have], colour)
    image[have] = colour
    while not have.all():                                  # the colours run on into the empty space, so that small pictures of the texture mix in no other
        total, count = np.zeros_like(image), np.zeros((size, size))
        for axis in (0, 1):
            for step in (1, -1):
                h = np.roll(have, step, axis)
                total += np.roll(image, step, axis)*h[..., None]
                count += h
        new = ~have & (count > 0)
        image[new] = total[new]/count[new][:, None]
        have |= new
    out = bpy.data.images.new(file, size, size)
    out.pixels.foreach_set(np.concatenate([image**(1/2.2), np.ones((size, size, 1))], 2).astype(np.float32).ravel())
    out.filepath_raw, out.file_format = str(K.TEX/f'franka_{file}.png'), 'PNG'
    out.save()
    return K.TEX/f'franka_{file}.png'


def look(c):
    if c.min() > .8:
        return [.93*x for x in c]
    return (.20, .55, .35) if c[1] > .9 and c[0] < .2 else [max(x, .035) for x in c]


@K.model
def franka_arm():
    parts = [solid(f'link{i}', f'link{i}', n) for i, n in enumerate((5000, 3500, 3500, 4000, 4000, 5000, 5000, 3500))]
    # The upright is a 200 mm extrusion with four 50 mm T-slot pitches.
    from PIL import Image, ImageDraw
    panel = Image.new('RGB',(1000,32),(152,155,157))
    draw = ImageDraw.Draw(panel)
    for x in range(25,1000,50):
        for w,c in [(16,193),(13,102),(9,43),(6,27)]:
            draw.line((x,0,x,32),(c,c,c),w)
    panel.save(K.TEX/'profile.png')
    steel = K.material('pedestal', (1,1,1), .31, .72, image=K.TEX/'profile.png')
    parts.append(K.box('pedestal', (-.10, -.10, -1.5), (.10, .10, -.001), steel, .008, 3))     # stands in the floor
    return parts, {p.name: dict(joint='link') for p in parts}


@K.model
def franka_hand():
    parts = [solid('hand', 'hand', 5000, TO_HAND)]
    jaws = []
    for name, side, turn in (('jaw_left', -1, pi), ('jaw_right', 1, 0)):
        ob = solid(name, 'finger', 2500, TO_HAND @ Matrix.Rotation(turn, 4, 'Z') @ Matrix.Translation((0, 0, .0584)))
        rubber = K.material('gripper_pad', (1, 1, 1), .86, image=K.TEX/'franka_finger.png')
        K.paint(ob, rubber, lambda p, n, side=side: abs(p.x) < .012 and p.z < .012 and n.x*side < -.5)
        jaws.append(ob)
    # The wrist camera looks out 5 cm beside the hand's axis and level with its back.
    eye = K.box('camera', (-.013, .0360, .1045), (.013, .0640, .1240), K.material('pla_black', (.05, .05, .055), .5), .003, 3)
    return parts+[eye]+jaws, {'jaw_left': dict(joint='slide', axis=[-.5, 0., 0.]), 'jaw_right': dict(joint='slide', axis=[.5, 0., 0.])}
