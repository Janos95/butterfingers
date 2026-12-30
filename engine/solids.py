"""Build deformable solid elements, seals and spring clips."""
from itertools import product
import numpy as np


SIGNS = np.array(list(product((-1, 1), repeat=3)))


def box(size, cells):
    axes = [np.linspace(-s/2, s/2, n+1) for s, n in zip(size, cells)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    ijk = np.indices(cells).reshape(3, -1).T[:, None]+(SIGNS+1)//2
    return points, np.ravel_multi_index(np.moveaxis(ijk, -1, 0), np.add(cells, 1))


def element(p, young, nu, *, mean=False):
    """Rest stiffness (24 x 24), lumping volumes and gradients at centre."""
    if not (young > 0 and -1 < nu < .5):
        raise ValueError('unstable elastic moduli')
    mu = young/(2*(1+nu))
    lam = 2*mu*nu/(1-2*nu)
    centre = p.T @ SIGNS/8
    inv = np.linalg.inv(centre)
    K = np.zeros((37, 37))
    volume = np.zeros(8)
    average = np.zeros_like(p, dtype=float)
    for r in SIGNS/np.sqrt(3):
        a = 1+SIGNS*r
        N = a.prod(1)/8
        d = N[:, None]*SIGNS/a
        J = p.T @ d
        w = np.linalg.det(J)
        if w <= 0 or np.linalg.det(centre) <= 0:
            raise ValueError('inverted brick')
        volume += w*N
        # Nine internal gradients and four pressure modes, all mean zero.
        B = np.zeros((37, 3, 3))
        G = np.vstack((d @ np.linalg.inv(J), r[:, None]*inv*np.linalg.det(centre)/w))
        if mean:
            average += w*G[:8]
        B[:33] = np.einsum('ij,nk->nijk', np.eye(3), G).reshape(33, 3, 3)
        B[33:] = np.array([*np.roll(r, 1)*r, r.prod()])[:, None, None]*np.eye(3)*np.linalg.det(centre)/w
        trace = B.trace(axis1=1, axis2=2)
        strain = ((B+B.transpose(0, 2, 1))/2).reshape(37, 9)
        K += w*(2*mu*strain @ strain.T+lam*np.outer(trace, trace))
    return K[:24, :24]-K[:24, 24:] @ np.linalg.solve(K[24:, 24:], K[24:, :24]), volume, average/volume.sum() if mean else SIGNS @ inv/8


def brick_type(real):
    return np.dtype([('v', 'i4', 8), ('grad', 'f8', (8, 3)), ('edge', 'f8', (8, 3)), ('K', real, (8, 8, 3, 3)), ('rubber_volume', 'f8')])


BRICK = brick_type('f4')


def solid(p, cells, material, offset, contact_edges=None):
    from engine.soft import NODE, TRI, HINGE, SPOT, SKIN
    if 'penalty' in material and contact_edges is not None:
        raise ValueError('edge probes duplicate the integrated pressure area')
    contact = material['penalty'] if 'penalty' in material else material['radius']
    if not (material['density'] > 0 and 0 < contact < np.inf and material.get('slow', 0) >= 0 and material['mu'] >= 0):
        raise ValueError('bad solid material')
    if cells.min() < 0 or cells.max() >= len(p):
        raise ValueError('bad brick index')
    node = np.zeros(len(p), NODE)
    node['flat'] = p
    bricks = np.empty(len(cells), brick_type('f8'))
    faces = {}
    rubber = material.get('law') == 'neo_hookean'
    if material.get('law', 'corotated') not in ('corotated', 'neo_hookean'):
        raise ValueError('unknown solid law')
    if rubber and material['nu'] < 0:
        raise ValueError('rubber requires a non-negative Poisson ratio')
    for b, v in zip(bricks, cells):
        k, volume, grad = element(p[v], material['young'], material['nu'], mean=rubber)
        b['rubber_volume'] = volume.sum() if rubber else 0
        b['v'], b['grad'], b['edge'] = v+offset, grad, p[v]-p[v[0]]
        b['K'] = k.reshape(8, 3, 8, 3).transpose(0, 2, 1, 3)
        node['mass'][v] += material['density']*volume
        for face in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
            quad = v[list(face)]
            key = tuple(sorted(quad))
            if key in faces:
                del faces[key]
            else:
                faces[key] = quad
    if not (node['mass'] > 0).all():
        raise ValueError('missing mass')
    tri = np.array(list(faces.values()))[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
    t = np.zeros(len(tri), TRI)
    t['v'] = tri
    a, b, c = p[tri].transpose(1, 0, 2)
    t['area'] = np.linalg.norm(np.cross(b-a, c-a), axis=1)/2
    node['area'] = np.bincount(tri.ravel(), np.repeat(t['area']/3, 3), len(p))
    spot = np.zeros(len(p), SPOT)
    spot['v'][:, 0], spot['v'][:, 1], spot['area'] = np.arange(len(p)), -1, node['area']
    if contact_edges is not None:
        # The same line probes that detect rims under sheets. A moving
        # edge can strike a strip between the end nodes of a brick.
        edges = np.asarray(contact_edges, int)
        if edges.ndim != 2 or edges.shape[1] != 2 or np.any(edges < 0) or np.any(edges >= len(p)):
            raise ValueError('expected pairs of surface node numbers')
        rim = np.zeros(len(edges), SPOT)
        rim['v'] = edges
        rim['area'] = node['area'][edges].mean(axis=1)/2
        spot = np.concatenate([spot, rim])
    skin = np.zeros(tri.shape, SKIN)
    skin['node'] = tri
    return node, t, np.empty(0, HINGE), spot, skin, bricks


def compliance(node, parts, h, stuff, parent=None):
    """Rest inverse of M + h(h+slow)K per solid. Layout [input, output] for adjacent GPU reads."""
    rows = np.zeros((len(node), 3), np.int32)
    blocks = []
    offset = 0
    for cells in parts:
        lo, hi = int(cells['v'].min()), int(cells['v'].max())+1
        n = hi-lo
        A = np.diag(np.repeat(node['mass'][lo:hi].astype(float), 3))
        dt = h+float(stuff[node['stuff'][lo]]['slow'])
        for b in cells:
            ix = (3*(b['v']-lo)[:, None]+np.arange(3)).ravel()
            A[np.ix_(ix, ix)] += h*dt*b['K'].astype(float).transpose(0, 2, 1, 3).reshape(24, 24)
        rows[lo:hi] = lo, n, offset
        if parent is not None and np.any(parent[lo:hi] > 0):
            free = np.repeat(parent[lo:hi] <= 0, 3)
            ii = np.ix_(free, free)
            inverse = np.zeros_like(A)
            inverse[ii] = np.linalg.inv(A[ii])
        else:
            inverse = np.linalg.inv(A)
        blocks.append(inverse.reshape(n, 3, n, 3).transpose(2, 0, 1, 3).reshape(-1, 3, 3))
        offset += n*n
    return rows, np.concatenate(blocks).astype('f4') if blocks else np.empty(0, 'f4')


def sleeve(profile, sides, layers=1):
    """Closed annular solid about z. Rows of (height, inner radius, outer radius), metres."""
    z, a, b = np.asarray(profile, float).T
    if (len(z) < 2 or sides < 3 or layers < 1 or not np.all(np.diff(z) > 0)
            or not np.all((b > a) & (a > 0))):
        raise ValueError('need increasing heights and positive radii and thickness')
    _, cells = box((layers, sides, len(z)-1), (layers, sides, len(z)-1))
    i, j, k = np.indices((layers+1, sides, len(z))).reshape(3, -1)
    angle = j*(2*np.pi/sides)
    r = a[k]+(b[k]-a[k])*i/layers
    ids = np.arange(len(i)).reshape(layers+1, sides, len(z))
    wrap = np.concatenate((ids, ids[:, :1]), axis=1).ravel()
    return np.column_stack((r*np.cos(angle), r*np.sin(angle), z[k])), wrap[cells]


def formed_leaf(name, line, across, width, thickness, material, *, refine=1, parent=None, stuff=None, across_cells=1):
    """Constant-gauge formed strip. line follows the centre from free end to clamp.

    Give world points in metres, and a width direction normal to the plane
    of the profile. Miter the faces at bends. Subdivision keeps both the
    thickness and the original profile unchanged.
    """
    line = np.asarray(line, float)
    across = np.asarray(across, float)
    if (line.ndim != 2 or line.shape[1] != 3 or len(line) < 2 or across.shape != (3,)
            or not np.isfinite(line).all() or not np.isfinite(across).all()
            or min(width, thickness, np.linalg.norm(across)) <= 0 or not isinstance(refine, int) or refine < 1):
        raise ValueError('expected a strip with positive section and refinement')
    across = across/np.linalg.norm(across)
    tangent = np.diff(line, axis=0)
    length = np.linalg.norm(tangent, axis=1)
    if np.any(length == 0) or np.any(abs(tangent @ across) > 1e-6*length):
        raise ValueError('strip segments must be nonzero and perpendicular to width')
    tangent /= length[:, None]
    normal = np.cross(across, tangent)
    joint = normal[:-1]+normal[1:]
    if np.any(np.linalg.norm(joint, axis=1) < 1e-6):
        raise ValueError('resolve the return bend with more stations')
    offset = np.vstack((normal[0], 2*joint/np.sum(joint*joint, axis=1)[:, None], normal[-1]))
    sides = line[None]+np.array([-1, 1])[:, None, None]*(thickness/2)*offset
    if np.any((np.diff(sides, axis=1)*tangent).sum(axis=2) <= 0):
        raise ValueError('bend closes inside the strip thickness')
    count = refine*len(length)
    if not isinstance(across_cells, int) or across_cells < 1:
        raise ValueError('expected a positive number of cells across the width')
    p, cells = box((thickness, width, 1), (1, across_cells, count))
    section = np.rint((p[:, 2]+.5)*count).astype(int)
    i = np.minimum(section//refine, len(length)-1)
    w = (section/refine-i)[:, None]
    face = (p[:, 0] > 0).astype(int)
    pos = (1-w)*sides[face, i]+w*sides[face, i+1]+p[:, 1:2]*across
    rails = np.arange(len(pos)).reshape(-1, count+1)
    edges = np.stack([rails[:, :-1], rails[:, 1:]], axis=-1).reshape(-1, 2)
    part = dict(name=name, stuff=stuff or name, material=material, contact_edges=edges,
                bricks=(pos-line[0], cells), at=line[0].tolist(), pins=np.flatnonzero(section == count))
    if parent is not None:
        part['parent'] = parent
    return part
