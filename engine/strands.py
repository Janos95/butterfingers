"""Build stretching strips, braids and connected cords."""
import numpy as np


def strip(name, path, across, length, width, thickness, young, density, mu, *,
          closed=False, lanes=1, sewn=(), slow=0., colour=(.9, .35, .09)):
    """path and across give station centres and unit width directions.
    A closed path omits the repeated end. sewn lists fixed station indices.
    For moving seams use a dict, e.g. sewn={'case': [0, -1]} or
    sewn={'left': [0], 'right': [-1]}. Each station follows its body.
    Use the relaxed length, width and thickness, even when starting stretched.
    """
    g = young*thickness/3
    B = young*thickness**3/9
    m = dict(strip=True, lock=0., stuck=0., rub=(0., 0., 0.), grow=0., fold=0.,
             weight=density*thickness, along=4*g, across=4*g, both=2*g, shear=g,
             bend=(B, B), poisson=.5, slow=slow, bends=slow, half=thickness/2,
             core=0., firm=young/3, side=2*young/(3*thickness), mu=mu, crease=0.)
    if not np.all(np.isfinite([thickness, young, density, mu, slow])) or min(thickness, young, density) <= 0 or min(mu, slow) < 0:
        raise ValueError('invalid rubber properties')
    return layout(name, path, across, length, width, m, closed, lanes, sewn, colour)


def webbing(name, path, across, length, width, material, *, closed=False, lanes=2,
            sewn=(), colour=(.9, .35, .09)):
    """As strip, but use a textile material dict (as in engine.materials.SHEETS).
    The longitudinal direction is along the web. Width, shear and bending
    are independent of the tensile modulus.
    """
    m = dict(material, strip=True, woven=True)
    if min(m['weight'], m['half'], m['along'], m['across'], m['shear'], m['side'], m['firm']) <= 0:
        raise ValueError('invalid webbing properties')
    return layout(name, path, across, length, width, m, closed, lanes, sewn, colour)


def layout(name, path, across, length, width, m, closed, lanes, sewn, colour):
    p = np.asarray(path, float)
    n = len(p)
    if (p.shape != (n, 3) or n < (5 if closed else 2) or lanes < 1 or
            min(length, width) <= 0 or not np.all(np.isfinite([length, width]))):
        raise ValueError('invalid strand dimensions')
    u = np.broadcast_to(across, p.shape).astype(float)
    d = np.diff(np.vstack([p, p[:1]]) if closed else p, axis=0)
    if (not np.isfinite(p).all() or not np.isfinite(u).all() or
            not np.all(np.linalg.norm(np.cross(d, u[:len(d)]), axis=1) > 0) or
            not np.all(np.linalg.norm(np.cross(d, np.roll(u, -1, axis=0)[:len(d)]), axis=1) > 0)):
        raise ValueError('degenerate station or width direction')
    u /= np.linalg.norm(u, axis=1)[:, None]
    step = length/len(d)
    stretch = np.linalg.norm(d, axis=1)/step
    stretch = (np.roll(stretch, 1)+stretch)/2 if closed else (np.r_[stretch[0], stretch]+np.r_[stretch, stretch[-1]])/2
    if not m.get('woven'):
        u /= np.sqrt(stretch[:, None])
    w = np.linspace(-width/2, width/2, lanes+1)
    start = p[:, None]+w[None, :, None]*u[:, None]
    flat = np.stack(np.meshgrid(np.arange(n)*step, w, indexing='ij'), -1).reshape(-1, 2)
    i = np.arange(len(flat)).reshape(n, lanes+1)
    own = flat[i]                                        # where each station lies in the flat strip: of a loop, the first one also at its far end
    if isinstance(sewn, dict):
        stitches = {body: i[list(stations)].ravel() for body, stations in sewn.items()}
        pins = np.empty(0, int)
    else:
        stitches = {}
        pins = i[list(sewn)].ravel()
    if closed:
        i, own = np.vstack([i, i[0]]), np.concatenate([own, own[:1]+[length, 0]])
    def faces(v):
        a, b, c, d = (q.reshape(-1, *v.shape[2:]) for q in (v[:-1, :-1], v[1:, :-1], v[1:, 1:], v[:-1, 1:]))
        return np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return dict(name=name, stuff='strip_'+name, strip=m,
                net=(flat, faces(i), faces(own)), start=start.reshape(-1, 3), pins=pins, stitches=stitches, colour=colour)


def gasket(name, centre, inner, outer, thickness, young, density, mu, *,
           stations=96, lanes=4, colour=(.9, .35, .09)):
    """Flat rubber annulus in XY. inner and outer are relaxed radii in m.
    Each station runs radially outward. Transform start to place a tilted
    or initially deformed ring, keeping the flat rest metric in net.
    """
    if not 0 < inner < outer or stations < 5:
        raise ValueError('invalid annulus')
    angle = np.arange(stations)*(-2*np.pi/stations)
    radial = np.stack([np.cos(angle), np.sin(angle), 0*angle], axis=1)
    r = .5*(inner+outer)
    # The two rims have different natural circumferences. In particular,
    # wrapping a straight belt and forcing it flat would leave hoop stress.
    piece = strip(name, radial*r, radial, 2*r*stations*np.sin(np.pi/stations),
                  outer-inner, thickness, young, density, mu,
                  closed=True, lanes=lanes, colour=colour)
    piece['net'] = (piece['start'][:, :2].copy(), piece['net'][1])
    piece['start'] += np.asarray(centre, float)
    return piece


def braid(name, path, across, length, diameter, material, *, sides=8, sewn=(),
          colour=(.63, .12, .08)):
    """A tubular woven braid. The material specifies the wall, not a filled core.
    Use nearly equidistant stations. across fixes the angular origin of each
    cross section. The first edge of every face runs along the warp.
    """
    p = np.asarray(path, float)
    r = diameter/2-material['half']
    if sides < 5 or r <= material['half']:
        raise ValueError('braid needs at least five sides and a positive bore')
    part = webbing(name, p, across, length, 2*r, material, lanes=sides-1,
                   sewn=sewn, colour=colour)
    u = np.gradient(p, axis=0)
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(u, across)
    if not np.all(np.linalg.norm(v, axis=1) > 0):
        raise ValueError('degenerate cross section')
    v /= np.linalg.norm(v, axis=1)[:, None]
    w = np.cross(v, u)
    theta = -2*np.pi*np.arange(sides)/sides
    y, z = r*np.cos(theta), r*np.sin(theta)
    start = p[:, None]+y[:, None]*w[:, None]+z[:, None]*v[:, None]
    axial = np.linspace(0, length, len(p))
    flat = np.stack(np.broadcast_arrays(axial[:, None], y, z), -1)
    i = np.arange(len(p)*sides).reshape(-1, sides)
    a, b = i[:-1].ravel(), i[1:].ravel()
    c, d = np.roll(i[1:], -1, axis=1).ravel(), np.roll(i[:-1], -1, axis=1).ravel()
    faces = np.vstack([np.stack([a, b, c], 1), np.stack([c, d, a], 1)])
    part.update(net=(flat.reshape(-1, 3), faces), start=start.reshape(-1, 3))
    part['strip']['tubular'] = True
    return part


def directors(path, first):
    """Transport a transverse marker by the shortest rotation between tangents."""
    p = np.asarray(path, float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError('expected a sequence of 3D points')
    d = np.gradient(p, axis=0)
    if not np.all(np.linalg.norm(d, axis=1) > 0):
        raise ValueError('coincident points or a folded station')
    d /= np.linalg.norm(d, axis=1)[:, None]
    w = np.empty_like(d)
    w[0] = first-np.dot(d[0], first)*d[0]
    if not np.linalg.norm(w[0]) > 0:
        raise ValueError('roll marker must be transverse')
    w[0] /= np.linalg.norm(w[0])
    for i, (a, b) in enumerate(zip(d, d[1:])):
        den = 1+a@b
        if den < 1e-7:
            raise ValueError('unresolved reversal')
        w[i+1] = w[i]-(w[i]@b/den)*(a+b)
    return w


def curled(name, rest, path, across, diameter, density, EI, mu, *, sides=6, sewn=(),
           colour=(.8, .8, .8)):
    """Coiled cable as an equivalent tube. Density in kg/m, EI in N m².

    Supply the relaxed centreline in rest and the same material stations
    in path. Across is the roll marker at the first station. Use sewn to
    attach end sections to bodies as for braid. The wall (one quarter of
    the diameter) approximates bending and mass, not insulation crush.
    """
    rest, path = np.asarray(rest, float), np.asarray(path, float)
    if rest.shape != path.shape:
        raise ValueError('one relaxed point per station')
    if min(diameter, density, EI) <= 0 or mu < 0 or sides < 5 or not np.isfinite([diameter, density, EI, mu]).all():
        raise ValueError('invalid cable material or section')
    length = np.linalg.norm(np.diff(rest, axis=0), axis=1).sum()
    gauge = diameter/4
    r = (diameter-gauge)/2
    perimeter = 2*sides*r*np.sin(np.pi/sides)
    axial = 2*EI/(r*r*perimeter)
    m = dict(weight=density/perimeter, along=axial, across=axial, both=0., shear=axial/3, lock=0.,
             bend=(axial*gauge**2/12,)*2, poisson=0., slow=0., bends=0., stuck=0., rub=(0., 0., 0.),
             grow=0., fold=0., half=gauge/2, core=gauge/6, firm=axial/gauge, side=axial/gauge**2,
             mu=mu, crease=0.)

    def sweep(p):
        return braid(name, p, directors(p, across), length, diameter, m, sides=sides, sewn=sewn, colour=colour)
    part = sweep(path)
    # The inner and outer rails have different relaxed lengths. Both
    # metric and hinge angles come from this same swept surface.
    part['net'] = sweep(rest)['start'], part['net'][1]
    return part


def attach_board(e, board):
    """One fixed rectangular board, local +z face. Shaft endpoints in body coordinates."""
    import ctypes as C
    if not e.soft:
        raise ValueError('pinboard requires a soft scene')
    b = e.names.index(board['board'])
    if e.bodies[b]['kind'] != 'static':
        raise ValueError('board must be stationary')
    props = ['film', 'pierce', 'insert', 'pull', 'lateral']
    spec = np.empty(len(board['needles']), dtype=[('body', 'i4'), ('board', 'i4'),
                    ('tip', 'f4', 3), ('base', 'f4', 3), ('half', 'f4', 3)] + [(k, 'f4') for k in props])
    for i, p in enumerate(board['needles']):
        j = e.names.index(p['body'])
        if e.bodies[j]['kind'] != 'free' or 'group' in e.bodies[j]:
            raise ValueError('expected a loose needle')
        spec[i] = (j, b, p['tip'], p['base'], board['half'], *(board[k] for k in props))
    if (not len(spec) or len(set(spec['body'])) != len(spec) or
            not np.isfinite(spec.view('f4').reshape(len(spec), -1)[:, 2:]).all() or
            any((spec[k] <= 0).any() for k in props+['half']) or
            (np.linalg.norm(spec['tip']-spec['base'], axis=1) <= board['pierce']).any()):
        raise ValueError('invalid or duplicate needle or invalid board')
    e.lib.mesh_pinboard.argtypes = [C.c_void_p, C.c_int, C.c_void_p]
    e.check(e.lib.mesh_pinboard(e.h, len(spec), spec.ctypes.data_as(C.c_void_p)))
