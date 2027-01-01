"""Small modelling kit on Blender's Python module. Every part is one closed solid.

The exported triangles are used for rendering AND contact, so there is no
visual-only geometry. Units are metres, +Z up. Fine print (labels, wood grain)
lives in textures. Anything with real relief is geometry.
"""
from math import ceil, cos, hypot, pi, radians, sin, sqrt
from tempfile import TemporaryDirectory
from pathlib import Path

import bpy  # before bmesh, which it provides
import bmesh
from mathutils import Matrix, Vector
import numpy as np

from models import codec

TEX = Path(__file__).parent/'tex'      # scratch images for Blender
TEX.mkdir(exist_ok=True)
MODELS = {}


def model(f):
    """Register a library object. It returns its parts, or parts and joints. All library files share the names."""
    old = MODELS.get(f.__name__)
    if old and old.__module__ != f.__module__:
        raise NameError(f'{f.__name__} exists in {old.__module__} already: choose another name in {f.__module__}')
    MODELS[f.__name__] = f
    return f


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def mm(x):
    """Millimetres to metres: a number, a point, or nested sequences of points."""
    return [mm(v) for v in x] if hasattr(x, '__iter__') else float(x)*.001


def material(name, rgb=(.8, .8, .8), rough=.5, metal=0., image=None, emit=0., clear=0.):
    """Only glTF core parameters, so Blender and our renderer agree. rgb is sRGB.
    clear: a wall lets this share of the light through (.985 glass, .94 clear plastic, .84 cloudy, .6 milky), and rgb is then the colour one wall gives it. Model a vessel
    with its inner wall, and what is in it as something of its own. A massive or full thing, which bends what is behind it: a line with "full" in models/transparent_materials.json."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    lin = [c/12.92 if c <= .04045 else ((c+.055)/1.055)**2.4 for c in rgb]
    b.inputs['Base Color'].default_value = (*lin, 1)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    if clear:
        b.inputs['Transmission Weight'].default_value = clear
    if emit:
        b.inputs['Emission Color'].default_value = (*lin, 1)
        b.inputs['Emission Strength'].default_value = emit
    if image:
        t = m.node_tree.nodes.new('ShaderNodeTexImage')
        t.image = bpy.data.images.load(str(image), check_existing=True)
        m.node_tree.links.new(t.outputs['Color'], b.inputs['Base Color'])
    return m


def _object(name, bm, mat):
    mesh = bpy.data.meshes.new(name)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    ob = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(ob)
    mesh.materials.append(mat)
    return ob


def _apply(ob, kind, **kw):
    m = ob.modifiers.new('m', kind)
    for k, v in kw.items():
        setattr(m, k, v)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.modifier_apply(modifier=m.name)
    return ob


def bevel(ob, width, segments=3, angle=40):
    """Round every edge sharper than `angle` degrees. Already rounded edges are kept."""
    return _apply(ob, 'BEVEL', width=width, segments=segments, limit_method='ANGLE',
                  angle_limit=radians(angle), use_clamp_overlap=True, miter_outer='MITER_ARC')


def box(name, lo, hi, mat, r=0., segments=3):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    lo, hi = Vector(lo), Vector(hi)
    for v in bm.verts:
        v.co = [(lo[i]+hi[i])/2 + v.co[i]*(hi[i]-lo[i]) for i in range(3)]
    ob = _object(name, bm, mat)
    return bevel(ob, r, segments) if r else ob


def slab(name, lo, hi, mat, scale, r=.003, along=0, shift=0.):
    """Rounded box with tiled UVs (`scale` m per repeat); `along` swaps U and V, `shift` offsets UVs."""
    ob = box(name, lo, hi, mat, r, 2)
    box_uv(ob, scale)
    if along:
        for d in ob.data.uv_layers['UVMap'].data:
            d.uv = d.uv[1], d.uv[0]
    if shift:
        for d in ob.data.uv_layers['UVMap'].data:
            d.uv = d.uv[0]+shift, d.uv[1]+.37*shift
    return ob


def extrude(name, outline, z0, z1, mat, r=0., segments=3, axes='xyz'):
    """Extrude a CCW outline. axes='xzy' puts the outline in XZ and extrudes along Y."""
    bm = bmesh.new()
    idx = ['xyz'.index(a) for a in axes]

    def vert(p, z):
        c = [0, 0, 0]
        for i, v in zip(idx, (*p, z)):
            c[i] = v
        return bm.verts.new(c)
    a, b = [[vert(p, z) for p in outline] for z in (z0, z1)]
    bm.faces.new(a)
    bm.faces.new(b)
    for i in range(len(a)):
        j = (i+1) % len(a)
        bm.faces.new((a[i], a[j], b[j], b[i]))
    ob = _object(name, bm, mat)
    return bevel(ob, r, segments) if r else ob


def disc(name, r, z0, z1, mat, n=48, at=(0, 0, 0), rot=(0, 0, 0), bevel=0., segments=3, axes='xyz'):
    """Extruded cylinder along Z (or `axes`'s third axis) from z0 to z1 (flat caps, optional bevel)."""
    ob = extrude(name, circle(r, n), z0, z1, mat, bevel, segments, axes)
    return move(ob, at, rot) if any(at) or any(rot) else ob


def rounded_rect(lo, hi, r, n=8):
    out = []
    for cx, cy, a0 in ((hi[0]-r, hi[1]-r, 0), (lo[0]+r, hi[1]-r, 90), (lo[0]+r, lo[1]+r, 180), (hi[0]-r, lo[1]+r, 270)):
        out += [(cx+r*cos(radians(a0+90*k/n)), cy+r*sin(radians(a0+90*k/n))) for k in range(n+1)]
    return out


def arc(cx, cy, r, a0, a1, n=8):
    """n points along a circular arc from a0 to a1 degrees."""
    return [(cx+r*cos(radians(a0+(a1-a0)*k/(n-1))), cy+r*sin(radians(a0+(a1-a0)*k/(n-1)))) for k in range(n)]


def subdivide(outline, step):
    """Split the long sides of a closed outline so it can be bent."""
    out = []
    for a, b in zip(outline, outline[1:]+outline[:1]):
        n = max(1, round(((b[0]-a[0])**2+(b[1]-a[1])**2)**.5/step))
        out += [(a[0]+(b[0]-a[0])*k/n, a[1]+(b[1]-a[1])*k/n) for k in range(n)]
    return out


def densify(line, step):
    """Split each segment of an open 2D polyline so adjacent points are at most `step` apart."""
    out = [line[0]]
    for a, b in zip(line, line[1:]):
        k = max(1, ceil(hypot(b[0]-a[0], b[1]-a[1])/step))
        out += [(a[0]+(b[0]-a[0])*i/k, a[1]+(b[1]-a[1])*i/k) for i in range(1, k)]+[b]
    return out


def smooth(points, n=6, closed=False):
    """Catmull-Rom through 2D/3D control points."""
    P = [Vector(p) for p in points]
    out = []
    m = len(P)
    for i in range(m if closed else m-1):
        a, b, c, d = (P[(i+k) % m] if closed else P[min(max(i+k, 0), m-1)] for k in (-1, 0, 1, 2))
        for k in range(n):
            t = k/n
            out.append(.5*((2*b) + (c-a)*t + (2*a-5*b+4*c-d)*t*t + (3*b-a-3*c+d)*t**3))
    return out if closed else out+[P[-1]]


def revolve(name, profile, mat, n=64):
    """Spin a closed (r, z) section around Z. The section starts and ends on the axis,
    or never touches it (a ring). UV: angle by arc length along the section."""
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new('UVMap')
    axis = [abs(r) < 1e-9 for r, _ in profile]
    rings = [[bm.verts.new((0, 0, z))]*n if ax else
             [bm.verts.new((r*cos(2*pi*k/n), r*sin(2*pi*k/n), z)) for k in range(n)]
             for (r, z), ax in zip(profile, axis)]
    length = [0.]
    for a, b in zip(profile, profile[1:]):
        length.append(length[-1]+(Vector(b)-Vector(a)).length)
    m = len(rings)
    for i in range(m-1 if axis[0] else m):
        A, B = rings[i], rings[(i+1) % m]
        va, vb = length[i]/length[-1], length[(i+1) % m]/length[-1] if i+1 < m else 1.
        for k in range(n):
            j = (k+1) % n
            quad = [(A[k], k/n, va), (A[j], (k+1)/n, va), (B[j], (k+1)/n, vb), (B[k], k/n, vb)]
            seen, use = set(), []
            for q in quad:
                if q[0] not in seen:
                    seen.add(q[0])
                    use.append(q)
            if len(use) > 2:
                f = bm.faces.new([q[0] for q in use])
                for loop, q in zip(f.loops, use):
                    loop[uv].uv = q[1], q[2]
    return _object(name, bm, mat)


def tube(name, r0, r1, z0, z1, mat, n=48, at=(0, 0, 0), rot=(0, 0, 0)):
    """Revolved ring (r0 > 0) or solid cylinder (r0 = 0) along Z from z0 to z1."""
    ob = revolve(name, [(r0, z0), (r1, z0), (r1, z1), (r0, z1)], mat, n)
    return move(ob, at, rot) if any(at) or any(rot) else ob


def sweep(name, path, section, mat, up=(1, 0, 0)):
    """Sweep a closed 2D section along a 3D path. The section's first axis stays along `up`."""
    bm = bmesh.new()
    P, U = [Vector(p) for p in path], Vector(up)
    rings = []
    for i, p in enumerate(P):
        t = (P[min(i+1, len(P)-1)]-P[max(i-1, 0)]).normalized()
        u = (U-t*U.dot(t)).normalized()
        v = t.cross(u)
        rings.append([bm.verts.new(p+u*a+v*b) for a, b in section])
    for A, B in zip(rings, rings[1:]):
        for k in range(len(section)):
            j = (k+1) % len(section)
            bm.faces.new((A[k], A[j], B[j], B[k]))
    bm.faces.new(rings[0])
    bm.faces.new(rings[-1])
    return _object(name, bm, mat)


def loft(name, loops, mat):
    """Skin through closed 3D loops with equally many points, capped at both ends."""
    bm = bmesh.new()
    rings = [[bm.verts.new(p) for p in loop] for loop in loops]
    for A, B in zip(rings, rings[1:]):
        for k in range(len(A)):
            j = (k+1) % len(A)
            bm.faces.new((A[k], A[j], B[j], B[k]))
    bm.faces.new(rings[0])
    bm.faces.new(rings[-1])
    return _object(name, bm, mat)


def _plain(x):
    """Convert Blender IDProperty containers back to plain Python types."""
    if hasattr(x, 'to_dict'):
        return {k: _plain(v) for k, v in x.to_dict().items()}
    if hasattr(x, 'to_list'):
        return [_plain(v) for v in x.to_list()]
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def get_thread(ob):
    return _plain(ob['thread']) if 'thread' in ob else None


def set_thread(ob, spec):
    if spec is None:
        if 'thread' in ob:
            del ob['thread']
    else:
        ob['thread'] = _plain(spec)
    return ob


def strip_components(ob, drop):
    """Remove disconnected mesh components where drop(verts) is True."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()
    seen, kill = set(), []
    for v in bm.verts:
        if v.index in seen:
            continue
        q, comp = [v], []
        seen.add(v.index)
        while q:
            u = q.pop()
            comp.append(u)
            for e in u.link_edges:
                w = e.other_vert(u)
                if w.index not in seen:
                    seen.add(w.index)
                    q.append(w)
        if drop(comp):
            kill.extend(comp)
    if kill:
        bmesh.ops.delete(bm, geom=kill, context='VERTS')
        bm.to_mesh(ob.data)
    bm.free()
    return ob


def load_part(path, name):
    """Import the first mesh object from a saved model into the current Blender scene, preserving materials/UVs."""
    before = set(bpy.data.objects)
    with TemporaryDirectory() as folder:
        draft = Path(folder)/'part.glb'
        codec.export(path, draft)
        bpy.ops.import_scene.gltf(filepath=str(draft))
    added = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in added if o.type == 'MESH']
    if not meshes:
        raise ValueError(f'No mesh found in {path}')
    named = [o for o in meshes if o.name == name]
    non_thread = [o for o in meshes if 'thread' not in o and not o.name.startswith('thread')]
    ob = named[0] if named else (non_thread[0] if non_thread else meshes[0])
    bpy.context.view_layer.update()
    ob.data.transform(ob.matrix_world)
    ob.matrix_world = Matrix.Identity(4)
    ob.parent = None
    for o in added:
        if o is not ob:
            bpy.data.objects.remove(o, do_unlink=True)
    ob.name = name
    if 'thread' in ob:
        del ob['thread']
    bpy.ops.object.select_all(action='DESELECT')
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    if ob.data.has_custom_normals:
        bpy.ops.mesh.customdata_custom_splitnormals_clear()
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(ob.data)
    bm.free()
    bpy.ops.object.shade_smooth_by_angle(angle=radians(35))
    ob['_welded'] = 1
    return ob


def group(name, parts):
    """Several closed solids of one material as one part, for what turns or slides together."""
    from engine.threads import merge_specs
    threads = [get_thread(ob) for ob in parts if 'thread' in ob]
    bm = bmesh.new()
    for ob in parts:
        ob.data.transform(ob.matrix_world); bm.from_mesh(ob.data); mat = ob.data.materials[0]
        bpy.data.objects.remove(ob)
    out = _object(name, bm, mat)
    if threads:
        set_thread(out, merge_specs(threads))
    return out


def gather(name, parts):
    """Join several closed solids into one mesh object, keeping each part's materials and UVs."""
    bpy.ops.object.select_all(action='DESELECT')
    for p in parts:
        p.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    if len(parts) > 1:
        bpy.ops.object.join()
    parts[0].name = name
    return parts[0]


def oval(cx, cy, a, front, back, power=2., n=64):
    """Outline with half width a, reaching `front` towards -y and `back` towards +y. Higher powers are squarer."""
    out = []
    for k in range(n):
        c, s = cos(2*pi*k/n), sin(2*pi*k/n)
        out.append((cx+a*abs(c)**(2/power)*(1 if c > 0 else -1), cy+(back if s > 0 else front)*abs(s)**(2/power)*(1 if s > 0 else -1)))
    return out


def circle(r, n=12):
    return [(r*cos(2*pi*k/n), r*sin(2*pi*k/n)) for k in range(n)]


def hexagon(flats, angle=0.):
    """Regular hexagon outline with across-flats width `flats`, rotated by `angle` degrees."""
    r, a = flats/sqrt(3), radians(angle)
    return [(r*cos(a+i*pi/3), r*sin(a+i*pi/3)) for i in range(6)]


def volume(ob):
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    v = abs(bm.calc_volume(signed=True))
    bm.free()
    return v


def boolean(a, b, op='DIFFERENCE'):
    """Mesh boolean of two closed solids. b is consumed. Cut faces keep b's material.
    Solvers can lose whole pieces without an error, so the volume is checked and the next solver tried."""
    slots = [a.data.materials.find(m.name) for m in b.data.materials]
    for i, m in enumerate(b.data.materials):             # the solvers keep slot numbers, so give both the same slots
        if slots[i] < 0:
            a.data.materials.append(m)
            slots[i] = len(a.data.materials)-1
    index = [slots[f.material_index] for f in b.data.polygons]
    b.data.materials.clear()
    for m in a.data.materials:
        b.data.materials.append(m)
    b.data.polygons.foreach_set('material_index', index)
    va, vb, before = volume(a), volume(b), a.data.copy()
    tb = get_thread(b) if op == 'UNION' else None
    for solver in ('MANIFOLD', 'EXACT', 'FLOAT'):
        a.data = before.copy()
        _apply(a, 'BOOLEAN', object=b, operation=op, solver=solver)
        v, tol = volume(a), 1e-3*va
        lo, hi = (max(va, vb), va+vb) if op == 'UNION' else (va-vb, va)
        if lo-tol <= v <= hi+tol and v > 0 and _tight(a):
            bpy.data.objects.remove(b)
            if tb is not None:
                from engine.threads import merge_specs
                ta = get_thread(a)
                set_thread(a, merge_specs([ta, tb]) if ta is not None else tb)
            return a
    raise ValueError(f'{op} of {a.name} and {b.name} failed: volume {va:.3g}, {vb:.3g} -> {v:.3g}')


def _tight(ob):
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    ok = len(bm.faces) > 3 and all(e.is_manifold for e in bm.edges)
    bm.free()
    return ok


def cut(a, b):
    return boolean(a, b)


def join(a, b):
    return boolean(a, b, 'UNION')


def move(ob, xyz=(0, 0, 0), rot=(0, 0, 0)):
    """Rotate (degrees, XYZ) about the origin, then translate, baking into the vertices."""
    m = Matrix.Translation(xyz)
    for i, a in enumerate(rot):
        m = m @ Matrix.Rotation(radians(a), 4, 'XYZ'[i])
    ob.data.transform(m)
    if 'thread' in ob:
        from engine.threads import transform_spec
        set_thread(ob, transform_spec(get_thread(ob), xyz, rot))
    return ob


def hinged(ob, origin, limits, q0=0., axis=(0., 0., 1.), **kw):
    """Place a part modelled around its hinge at `origin` and return its hinge joint dict."""
    ob.location = origin
    return dict(joint='hinge', axis=list(axis), limits=list(limits), q0=q0, **kw)


def bisect(ob, lo, hi, step):
    """Cut a mesh across `lo..hi` every `step` (number or 3-tuple) and triangulate, for contact vertices."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for i in range(3):
        n = round((hi[i]-lo[i])/(step[i] if isinstance(step, tuple) else step))
        for k in range(1, n):
            co, no = [0, 0, 0], [0, 0, 0]
            co[i], no[i] = lo[i]+(hi[i]-lo[i])*k/n, 1
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:]+bm.edges[:]+bm.faces[:], plane_co=co, plane_no=no)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(ob.data)
    bm.free()
    return ob


def lump(name, at, size, mat, wob=.12, n=36, slim=.45, steps=7, z0=None):
    """Softly wrinkled lofted lump (e.g. folded cloth or bag) sitting on `z0` (or `at[2]`)."""
    base_z = at[2] if z0 is None else z0
    loops = []
    for t in np.linspace(0, 1, steps):
        w = 1-slim*t**3
        loops.append([(at[0]+size[0]*w*x*(1+wob*sin(5*a+7*t)*sin(3*t+1)), at[1]+size[1]*w*y*(1+wob*sin(5*a+7*t)*sin(3*t+1)),
                       base_z+size[2]*t) for a, (x, y) in ((2*pi*k/n, q) for k, q in enumerate(oval(0, 0, 1, 1, 1, 3, n)))])
    return loft(name, loops, mat)


def slice_planes(ob, x=(), y=(), z=(), dist=0.):
    """Cut a mesh's faces along axis-aligned planes `x`, `y`, `z` so contacts find vertices there."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for axis, places in enumerate((x, y, z)):
        no = [0, 0, 0]
        no[axis] = 1
        for p in places:
            co = [0, 0, 0]
            co[axis] = p
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:]+bm.edges[:]+bm.faces[:], dist=dist, plane_co=co, plane_no=no)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


def dense(ob, step=.0045, lo=(-9, -9, -9), hi=(9, 9, 9)):
    """Add axis-aligned bisect cuts every `step` m within `lo..hi` (clamped to mesh bounds) for jaw contact."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for i in range(3):
        a, b = max(min(v.co[i] for v in bm.verts), lo[i]), min(max(v.co[i] for v in bm.verts), hi[i])
        n = Vector([float(k == i) for k in range(3)])
        m = ceil((b-a)/step)
        for k in range(1, m):
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:]+bm.edges[:]+bm.faces[:],
                                   plane_co=n*(a+(b-a)*k/m), plane_no=n, dist=1e-6)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


def cut_up(parts, step=.4):
    """Subdivide large surfaces so broad tilted triangles do not overflow contact checks."""
    for ob in parts:
        p = np.array([v.co for v in ob.data.vertices])
        if np.sort(np.ptp(p, axis=0))[1] > .5 or np.ptp(p, axis=0).max() > 1.5:
            bisect(ob, p.min(0), p.max(0), step)
    return parts


def paint(ob, mat, where):
    """Give the faces selected by where(center, normal) another material."""
    ob.data.materials.append(mat)
    k = len(ob.data.materials)-1
    for f in ob.data.polygons:
        if where(f.center, f.normal):
            f.material_index = k
    return ob


def box_uv(ob, scale=1.):
    """Project along the dominant axis. One texture repeat covers `scale` metres."""
    uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
    for f in ob.data.polygons:
        a = max(range(3), key=lambda i: abs(f.normal[i]))
        i, j = [(1, 2), (0, 2), (0, 1)][a]
        for li in f.loop_indices:
            p = ob.data.vertices[ob.data.loops[li].vertex_index].co
            uv[li].uv = p[i]/scale, p[j]/scale
    return ob


def fit_uv(ob, lo, hi, axes=(0, 1), flip=False):
    """Stretch one texture image over the rectangle lo..hi in the given axes."""
    uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
    for f in ob.data.polygons:
        for li in f.loop_indices:
            p = ob.data.vertices[ob.data.loops[li].vertex_index].co
            u, v = [(p[a]-l)/(h-l) for a, l, h in zip(axes, lo, hi)]
            uv[li].uv = 1-u if flip else u, v
    return ob


def check(ob):
    """Closed, manifold, consistently oriented, with positive volume and no slivers."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bad = [e for e in bm.edges if not e.is_contiguous]
    vol, tris = bm.calc_volume(signed=True), len(bm.faces)
    bm.free()
    if bad or vol <= 0:
        raise ValueError(f'{ob.name}: {len(bad)} open or inconsistent edges, volume {vol:.3g}')
    return tris, vol


def finish(ob, weld=2e-5, angle=35):
    """Weld, triangulate and set shading normals. Curved surfaces look smooth, edges stay crisp."""
    if '_welded' in ob:
        del ob['_welded']
        return check(ob)
    if ob.data.has_custom_normals:                       # finished before and shaded on its own (the Franka)
        return check(ob)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=weld)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=weld)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(ob.data)
    bm.free()
    bpy.ops.object.select_all(action='DESELECT')
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.shade_smooth_by_angle(angle=radians(angle))
    if not ob.data.uv_layers:
        box_uv(ob)
    return check(ob)


def export(path, parts, joints={}):
    """Write one compressed model per object. Each part is a node. Joint data goes in node extras."""
    bpy.ops.object.select_all(action='DESELECT')
    total = 0
    for ob in parts:
        tris, vol = finish(ob)
        total += tris
        for k, v in joints.get(ob.name, {}).items():
            ob[k] = v
        ob.select_set(True)
    for ob in parts:
        ob.select_set(True)
    with TemporaryDirectory() as folder:
        draft = Path(folder)/'model.glb'
        bpy.ops.export_scene.gltf(filepath=str(draft), export_format='GLB', use_selection=True,
                                  export_extras=True, export_image_format='AUTO', export_apply=False)
        codec.write(draft, path)
    print(f'{Path(path).name}: {len(parts)} parts, {total} triangles, all closed')
    return parts
