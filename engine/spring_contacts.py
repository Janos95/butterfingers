"""Model flexible contacts that bend mainly in one direction.

The rest mesh and the displacement field are shared between the
contact solver and the skin. Use the full solid if the contact travels
far from the specified bearing station or the mounting twists.
"""
import ctypes as C

import numpy as np

from engine.compile import quat_mat
from engine.solids import element

FINGER = np.dtype([('first', 'i4'), ('count', 'i4'), ('body', 'i4'),
                   ('stiff', 'f4'), ('mass', 'f4'), ('slow', 'f4'), ('mu', 'f4'), ('sector', 'i4')])
VERTEX = np.dtype([('finger', 'i4'), ('p', 'f4', 3), ('shape', 'f4', 3)])


def bending_mode(part, station, normal):
    """Condense the elastic solve onto the shape under unit bearing load.

    Use a formed_leaf. station is the section number along the refined
    strip counted from the free end, normal the opening direction.
    """
    p, cells = part['bricks']
    rails = len(part['pins'])
    sections = len(p)//rails
    if not 0 <= station < sections-1:
        raise ValueError('bearing station must lie before the clamp')
    normal = np.asarray(normal, float)
    if normal.shape != (3,) or not np.isfinite(normal).all() or not np.linalg.norm(normal):
        raise ValueError('expected an opening direction')
    A = np.zeros((p.size, p.size))
    m = np.zeros(len(p))
    mat = part['material']
    for v in cells:
        k, volume, _ = element(p[v], mat['young'], mat['nu'])
        j = (3*v[:, None]+np.arange(3)).ravel()
        A[np.ix_(j, j)] += k
        m[v] += volume*mat['density']
    free = np.repeat(~np.isin(np.arange(len(p)), part['pins']), 3)
    f = np.zeros_like(p)
    f[station::sections] = normal/(rails*np.linalg.norm(normal))
    u = np.zeros(p.size)
    u[free] = np.linalg.solve(A[np.ix_(free, free)], f.ravel()[free])
    u /= f.ravel()@u
    k = float(u@A@u)
    mass = float(np.repeat(m, 3)@(u*u))
    if not k > 0 or not mass > 0:
        raise ValueError('invalid bending mode')
    return dict(part, mode=(u.reshape(-1, 3), k, mass))


def make(soft, e, parts, grip):
    soft.e = e
    # A single surface may have several independent bearing regions. The
    # node ranges partition the mesh. No seam is cut into the skin.
    data = np.zeros(sum(len(p.get('regions', [0])) for p in parts), FINGER)
    vertices = np.zeros(len(soft.start), VERTEX)
    i = 0
    for p, r in zip(parts, soft.parts):
        shape, k, mass = p['mode']
        parent = e.names.index(p['parent']) if 'parent' in p else 0
        # The mounting transform uses the unloaded strip. Initial
        # deflection lives in the state, never in the rest geometry.
        loc = soft.start[r]-shape*p.get('deflection', 0.)
        if parent:
            pose = e.rest[parent]
            rotation = quat_mat(pose[3:])
            loc = (loc-pose[:3])@rotation
            shape = shape@rotation
        mat = p['material']
        counts = np.asarray(p.get('regions', [len(loc)]))
        if (counts.ndim != 1 or counts.dtype.kind not in 'iu' or np.any(counts <= 0)
                or counts.sum() != len(loc)):
            raise ValueError('bearing regions must partition the nodes')
        search = 2 if p.get("sweep") else int("regions" in p)
        if p.get('span'):
            tip = e.names.index(p['span'])
            joint = e.bodies[tip]
            if not parent or joint['kind'] != 'slide' or joint.get('on') != parent:
                raise ValueError('a span needs the slide of its own moving parent')
            if not np.isclose(joint['q0'], p.get('deflection', 0.)):
                raise ValueError('span and slide must start at the same displacement')
            search = -tip
        if p.get('shared_mode') and ('span' in p or np.ndim(k) or np.ndim(mass)):
            raise ValueError('one stiffness and inertia for the whole shared mode')
        first = r.start
        master = i
        for size, stiffness, inertia in zip(counts, np.broadcast_to(k, counts.shape), np.broadcast_to(mass, counts.shape)):
            if p.get('shared_mode'):
                search = 3+i-master
            data[i] = first, size, parent, stiffness, inertia, mat.get('slow', 0), mat['mu']*grip, search
            vertices['finger'][first:first+size] = i
            first += size
            i += 1
        vertices['p'][r], vertices['shape'][r] = loc, shape
    lib = e.lib
    lib.mesh_fingers.argtypes = [C.c_void_p, C.c_int, C.c_int]+[C.c_void_p]*4
    lib.mesh_soft_state.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
    lib.mesh_soft_full.argtypes = [C.c_void_p, C.c_void_p]
    e.check(lib.mesh_fingers(e.h, len(data), len(vertices), *[
        a.ctypes.data_as(C.c_void_p) for a in (soft.start, data, vertices, soft.arrays[4])]))


def seated_opening(part, centre, outward, opening):
    """Initial modal deflection for a parallel-sided pin already seated.

    The whole bearing face must clear its side of the pin. Use only
    where the pin reaches beyond the bearing and covers the contact.
    """
    outward = np.asarray(outward, float)
    if opening <= 0 or not np.isfinite(opening) or not np.linalg.norm(outward):
        raise ValueError('expected pin thickness and outward direction')
    outward = outward/np.linalg.norm(outward)
    vertex = part['bricks'][0]+part['at']
    need = .5*opening-(vertex-centre)@outward
    motion = part['mode'][0]@outward
    if np.any((need > 0) & (motion <= 0)):
        raise ValueError('the seated pin intersects the clamp')
    use = need > 0
    amplitude = float(np.max(need[use]/motion[use], initial=0.))
    if np.any(motion*amplitude < need-1e-10):
        raise ValueError('cannot seat the pin in this strip')
    return dict(part, deflection=amplitude)


def contact_bank(name, throats, depth, normal, *, gap, length, width, thickness, material,
                 parent=None, refine=1, across_cells=1, seated=None):
    """Independent pairs on opposite sides of a connector.

    Throats are the centres of the unloaded gaps. All coordinates are
    in world metres at reset. The flared nose and straight portion are
    a design example. For other profiles call bending_mode on a formed
    leaf directly. Use an even across_cells for a narrow mating pin.
    For a bank starting loaded, seated is the inserted board thickness.
    """
    from engine.solids import formed_leaf
    direction = np.asarray(depth, float)
    opening = np.asarray(normal, float)
    if not np.isfinite([direction,opening]).all() or min(np.linalg.norm(direction),
                                                         np.linalg.norm(opening), gap, length) <= 0:
        raise ValueError('invalid dimensions or axes')
    direction = direction/np.linalg.norm(direction)
    opening = opening/np.linalg.norm(opening)
    if abs(opening @ direction) > 1e-6:
        raise ValueError('depth and opening must be perpendicular')
    across = np.cross(direction, opening)
    # Section measured from the bearing station, in fractions of the span.
    form = np.array([[.09,-.22],[.03,-.09],[.006,-.03],[0,0],
                     [.008,.04],[.038,.2],[.068,.4],[.098,.6],[.128,.8],[.158,1]])
    line = length*form
    line[:, 0] += .5*(gap+thickness)
    result = []
    for s in (-1, 1):
        p = line @ [s*opening, direction]
        part = formed_leaf(name, p, across, width, thickness, material, parent=parent,
                           refine=refine, across_cells=across_cells)
        proto = bending_mode(part, 3*refine, s*opening)
        for i, origin in enumerate(throats):
            arm = dict(proto, name=f'{name}_{i}_{s}', at=(p[0]+origin).tolist())
            if seated is not None:
                arm = seated_opening(arm, np.asarray(origin), s*opening, seated)
            result.append(arm)
    return result


def shield_contacts(name, centre, depth, normal, *, parent=None, refine=1, intervals=40):
    """Four rolled stainless retention fingers for the Type A test shell.

    Centre is on the insertion axis, level with the tips of the four
    springs. Normal points out of a broad face. Supply all coordinates
    in the initial world frame. The spring root lies 3.6 mm deeper.
    """
    from engine.materials import MU
    from engine.solids import formed_leaf
    axis, face = np.asarray([depth, normal], float)
    lengths = np.linalg.norm([axis, face], axis=1)
    if not np.isfinite(lengths).all() or min(lengths) <= 0:
        raise ValueError('expected insertion direction and face normal')
    axis, face = axis/lengths[0], face/lengths[1]
    if abs(axis @ face) > 1e-6 or intervals < 4 or intervals % 2:
        raise ValueError('expected perpendicular axes and an even number of nose cells')
    across = np.cross(axis, face)
    # Millimetres. The centreline has 0.9 mm radius at its nose.
    z = np.r_[np.linspace(-.60, .60, intervals+1), np.linspace(.8, 3.6, 8)]
    x = .15-.105+.5*z*z/.9
    x[intervals+1:] = [.45, .49, .50, .51, .52, .53, .54, .55]
    steel = dict(young=193e9, density=8000, nu=.3, mu=MU['metal'], radius=.00015)
    result = []
    for side in (1, -1):
        opening = side*face
        curve = np.column_stack((x, z)) @ [opening, axis]*.001
        for y in (-.003, .003):
            origin = centre+.00225*opening+y*across
            part = formed_leaf(f'{name}_{len(result)}', curve+origin, across, .0016, .00030,
                               steel, refine=refine, parent=parent)
            mode = bending_mode(part, intervals//2*refine, opening)
            result.append(dict(mode, sweep=True))
    return result


def include_inertia(body, at, faces):
    """The given mass covers the whole mould, including this flexible region.

    Integrate the uniform-density rest shape in the parent's frame. Its
    inertia for gross motion stays constant in this small-deflection model.
    """
    from engine.compile import mass_properties

    if body['kind'] != 'free':
        raise ValueError('include_inertia needs a loose parent')
    frame = np.array(body['pose'])
    points = (at-frame[:3])@quat_mat(frame[3:])
    v, c, I = mass_properties(points[faces])
    if v <= 0:
        raise ValueError('expected a closed outward-facing region')
    a = body['volume']
    delta = np.asarray(body['com'])-c
    mass = body['mass']
    shift = a*v/(a+v)*((delta@delta)*np.eye(3)-np.outer(delta,delta))
    combined = np.asarray(body['inertia'])*a/mass + I + shift
    body.update(volume=a+v, com=(c+delta*a/(a+v)).tolist(), inertia=(combined*mass/(a+v)).tolist())
