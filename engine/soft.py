"""Prepare deformable objects and their constraints for the solver.

    scene['sheets'] = [dict(name='towel', stuff='terry', size=(.40, .70), grid=.02, at=(0, 0, .5), yaw=0, colour=(.9, .9, .88))]

Thin walls with a shape of their own (cups, boxes; engine/shells.py) are sheets too: stuff a plastic of WALLS, net=(its shape at rest, n x 3, and its triangles, counter-clockwise from outside), thick=m (one
number, or one for each triangle), at, yaw or quat. colour may be one for each triangle, and clear=how much light it lets through.
faces=(upper, under, width): instead of colour, a picture (sRGB, h x w x 3, bytes) for each side of a flat sheet, laid over a square of `width` m around its middle; the strip around has the upper one.

A sheet starts flat, or where start=(n x 3 places of its nodes in the room) says; grid(size, step)[0] gives the places of the nodes in the flat sheet, its middle at 0.
pins=[numbers of nodes that stay where they are], as if nailed to the wall. stitches={'brim': [numbers]}: these are sewn to that moving thing, where they lie at the start. patches={'denim x3 sewn': [triangles]}: these are of another stuff, a waistband or a collar. loads=[kg that each node carries besides].
"""
import ctypes as C
import re
from pathlib import Path

import numpy as np

from .mesh_geometry import quat_mat
from .sheet_mesh import NODE, TRI, HINGE, SPOT, bending, crossed, double, far, grid, kin, lying, net, tops
from .sheet_skin import SKIN, minkowski_skin, pile
from engine.solids import solid, BRICK, compliance
from engine import shells
from engine.materials import AIR, SHEETS, WALLS

STUFF = np.dtype([(k, 'f4') for k in 'along across both shear lock slow bends stuck'.split()]+[('rub', 'f4', 3), ('grow', 'f4'), ('bend', 'f4', 4), ('fold', 'f4')]+[(k, 'f4') for k in 'half core firm press least side mu yield air'.split()])
GLUE = np.dtype([('side', 'i4'), ('hold', 'f4'), ('again', 'f4'), ('press', 'f4')])
MAX_BODY = int(re.search(r'MAX_BODY = (\d+)', (Path(__file__).parent/'cuda/scene.h').read_text())[1])
SENV = 4*4+MAX_BODY*8*4+MAX_BODY*7*4                     # bytes of SEnv (engine/cuda/soft.h), between places and speeds in a state


class Soft:
    """All sheets of a scene as one body, named `sheets`."""
    def __init__(self, scene, a, bodies, mats, tex):
        """Adds the skin to the triangles `a` of the scene, the body, and to `tex` the pictures of its surface; `mats` with its materials is then self.mats."""
        self.names, self.parts, self.sheets, self.walls, self.stiff = [], [], dict(SHEETS), [], []
        for x in scene:
            if 'strip' in x:
                key = x['stuff']
                if key in SHEETS or key in WALLS or self.sheets.setdefault(key, x['strip']) != x['strip']:
                    raise ValueError('conflicting strip material')
            if x['stuff'] in WALLS:                      # each thickness is a stuff of its own
                self.sheets.update((shells.name(x['stuff'], t), shells.material(x['stuff'], t)) for t in np.unique(x['thick']))
        kinds = lambda x: [shells.name(x['stuff'], t) for t in np.unique(x['thick'])] if x['stuff'] in WALLS else [k for k in (x['stuff'], *x.get('patches', ()), x['stuff']+' hem') if not k.endswith(' hem') or k in SHEETS]
        self.stuffs = sorted({k for x in scene for k in kinds(x)})
        got, self.start, count, body = [], [], [0, 0, 0], len(bodies)
        self.bricks, self.materials, self.mounts, self.nets = [], {}, [], []
        self.dense = []
        self.paired = any(x.get('pair_contact') for x in scene)
        if self.paired and (len(scene) < 2 or not all('bricks' in x and 'penalty' in x['material'] for x in scene)):
            raise ValueError('pair_contact requires two or more pressure solids')
        self.foundation = any(x.get('foundation') for x in scene)
        if self.foundation and (len(scene) != 1 or 'bricks' not in scene[0]):
            raise ValueError('a foundation must be the only soft solid')
        skins = {k: [] for k in a}
        surface = {}
        part_cursor = int(a['part'].max()) + 1
        for q, x in enumerate(scene):
            at = lying(x)
            if 'bricks' in x:
                p, cells = x['bricks']
                node, t, h, spot, skin, bricks = solid(p, cells, x['material'], count[0], x.get('contact_edges'))
                self.bricks.append(bricks)
                if x.get('include_inertia'):
                    from engine.spring_contacts import include_inertia
                    parent = next(b for b in bodies if b['name'] == x['parent'])
                    include_inertia(parent, at, t['v'])
                if self.foundation:
                    half = len(p)//2
                    if (len(p) != 2*half or np.any(cells[:, :4] >= half)
                            or not np.array_equal(cells[:, :4]+half, cells[:, 4:])
                            or not np.array_equal(np.sort(x.get('pins', [])), np.arange(half, 2*half))
                            or 'loads' in x or 'start' in x):
                        raise ValueError('one layer of matching columns, front first, back pinned')
                    front = t['v'].max(axis=1) < half
                    area = np.bincount(t['v'][front].ravel(), np.repeat(t['area'][front]/3, 3), half)
                    depth = np.linalg.norm(p[half:]-p[:half], axis=1)
                    if np.any(area*depth <= 0):
                        raise ValueError('empty foundation column')
                    node['area'][:half] = area
                    node['mass'][:half] = x['material']['density']*area*depth/2
                if x.get('block_jacobi') or self.foundation:
                    if 'penalty' not in x['material'] or 'parent' in x:
                        raise ValueError('block Jacobi requires a pressure solid without a carrier')
                else:
                    self.dense.append(bricks)
                if x['stuff'] in self.sheets or self.materials.setdefault(x['stuff'], x['material']) != x['material']:
                    raise ValueError('conflicting material name')
            else:
                p, tri, *flat = x['net'] if 'net' in x else grid(x['size'], x['grid'])
                wall = x['stuff'] in WALLS
                of = np.unique(np.broadcast_to(x['thick'], len(tri)), return_inverse=True)[1] if wall else np.zeros(len(tri), int)
                for k, own in enumerate(x.get('patches', {}).values()):
                    of[own] = k+1
                node, t, h, spot, skin = net(p, tri, [self.sheets[k] for k in kinds(x)[:of.max()+1]], of, *flat)
                if wall:
                    self.walls.append((count[0], count[0]+len(p), count[2], count[2]+len(t), count[1], count[1]+len(h)))
            if 'bricks' not in x and self.sheets.get(x['stuff'], {}).get('pieces'):
                self.stiff.append((count[0], count[0]+len(p)))
            tri = t['v'].copy()
            corners = np.asarray(flat[0], float) if 'bricks' not in x and flat else np.asarray(p, float)[tri]
            self.nets.append((tri, corners, spot['v'].copy(), 'bricks' in x, len(h), 'bricks' not in x and bool(flat)))
            node['mass'] += x.get('loads', 0)
            if x.get('stitches'):
                if 'bricks' in x or 'parent' in x or len(x.get('pins', [])):
                    raise ValueError('only sheets and strips can be stitched to moving things, and without pins or parent')
                for name, pins in x['stitches'].items():
                    if not len(pins):
                        raise ValueError('empty seam')
                    self.mounts.append((q, name, pins))
            elif 'parent' in x:
                if 'bricks' not in x or not len(x.get('pins', [])):
                    raise ValueError('a mounted solid needs bricks and root nodes in pins')
                pins = np.arange(len(p))[x['pins']]
                if not pins.size:
                    raise ValueError('a mounted solid needs at least one root node')
                self.mounts.append((q, x['parent'], pins))
            else:
                node['mass'][x.get('pins', [])] = 1e6
            for f in (node, t, h):
                f['stuff'] = np.array([self.stuffs.index(k) for k in kinds(x)])[f['stuff']]
            if x['stuff']+' hem' in self.stuffs:
                node['stuff'][skin['node'][abs(skin['side']) > 1]] = self.stuffs.index(x['stuff']+' hem')
            half = 0 if 'bricks' in x else max(self.sheets[k]['half'] for k in kinds(x))
            use_minkowski = half > 0
            owner_tri = None
            if use_minkowski:
                p3 = at if 'strip' in x else (np.c_[p, np.zeros(len(p))] if p.shape[1] == 2 else np.asarray(p, float))
                skin, pos, part_ids, owner_tri = minkowski_skin(p3, tri, h, half, part_cursor)
                part_cursor = int(part_ids.max()) + 1
            node['flat'][:, 2] += q
            t['v'] += count[0]; h['v'] += count[0]; spot['v'][spot['v'] >= 0] += count[0]; h['near'][h['near'] >= 0] += count[1]; t['hinge'][t['hinge'] >= 0] += count[1]; h['tri'] += 4*count[2]
            if not use_minkowski:
                half0 = 0 if 'bricks' in x else self.sheets[kinds(x)[0]]['half']
                up = np.array([0, 0, half0], np.float32)
                if 'net' in x and p.shape[1] == 3:           # a wall is thick across itself, wherever that is
                    up = np.zeros((len(p), 3))
                    np.add.at(up, tri.ravel(), np.repeat(np.cross(p[tri[:, 1]]-p[tri[:, 0]], p[tri[:, 2]]-p[tri[:, 0]]), 3, 0))
                    up = (half0*up/np.maximum(np.linalg.norm(up, axis=1), 1e-30)[:, None]).astype(np.float32)[skin['node']]        # 0 on the seam of a garment that lies flat
                pos = node['flat'][skin['node']].astype(np.float32)+np.sign(skin['side'])[..., None]*up
                pos[..., 2] -= q
                if 'strip' in x:
                    a0, a1, a2 = at[tri].transpose(1, 0, 2)
                    normals = np.zeros_like(at)
                    np.add.at(normals, tri, np.cross(a1-a0, a2-a0)[:, None])
                    normals /= np.linalg.norm(normals, axis=1)[:, None]
                    pos = at[skin['node']]+normals[skin['node']]*np.sign(skin['side'])[..., None]*half0
                part_ids = np.full(len(skin), part_cursor, np.int32)
                part_cursor += 1
            normal = np.cross(pos[:, 1]-pos[:, 0], pos[:, 2]-pos[:, 0])
            n = len(skin)
            skins['pos'].append(pos); skins['nrm'].append(np.repeat((normal/np.maximum(np.linalg.norm(normal, axis=1), 1e-30)[:, None])[:, None], 3, 1))
            uv = p[skin['node'], :2]
            if 'bricks' not in x and flat:
                uv = np.concatenate([corners, corners[:, ::-1], np.zeros((len(skin)-2*len(tri), 3, 2))])
            skins['uv'].append(uv/.064); skins['mat'].append(np.full(n, len(mats)))
            skins['body'].append(np.full(n, body)); skins['part'].append(part_ids)
            if x['stuff'] == 'terry' and not surface:
                picture, mean = pile()
                surface['terry'] = len(tex), mean
                tex.append(picture)
            i, mean = surface.get(x['stuff'], (-1, 1))
            if 'faces' in x:
                *pictures, width = x['faces']
                skins['uv'][-1] = p[skin['node'], :2]/width+.5
                skins['mat'][-1][len(tri):2*len(tri)] += 1
                mats = np.concatenate([mats, np.array([[1, 1, 1, x.get('rough', .95), 0, 0, 0, 0, len(tex)+k] for k in range(2)], np.float32)])
                tex += pictures
            else:
                colour, which = np.unique(np.reshape(x.get('colour', (.8, .8, .8)), (-1, 3)), axis=0, return_inverse=True)
                if len(which) > 1:                           # both sides of a triangle, and the strip around, which has the first
                    if owner_tri is not None:
                        skins['mat'][-1] += which.ravel()[owner_tri]
                    else:
                        skins['mat'][-1][:2*len(which)] += np.tile(which.ravel(), 2)
                mats = np.concatenate([mats, np.array([[*c/mean, x.get('rough', .95), -x.get('clear', 0), 0, 0, 0, i] for c in colour], np.float32)])
            skin['node'] += count[0]
            if use_minkowski:
                knd = skin['kind']
                skin['aux'][knd == 1] += count[2]
                skin['aux'][knd == 2] += 4 * count[2]
                skin['aux'][knd == 3] += count[1]
            self.names.append(x['name']); self.parts.append(slice(count[0], count[0]+len(p))); self.start.append(at)
            count = [count[0]+len(p), count[1]+len(h), count[2]+len(t)]
            got.append((node, t, h, spot, skin))
        for k in a:
            new = np.concatenate(skins[k]).astype(a[k].dtype)
            a[k] = np.ascontiguousarray(np.concatenate([a[k], new.reshape(-1, *a[k].shape[1:])]))
        self.arrays = [np.concatenate(x) for x in zip(*got)]
        self.order = np.argsort(self.arrays[3]['v'][:, 1] >= 0, kind='stable')               # nodes first
        self.arrays[3] = self.arrays[3][self.order]
        self.start = np.ascontiguousarray(np.concatenate(self.start), np.float64)
        self.glue = np.zeros(len(self.start), GLUE)      # glue=dict(side=-1, hold=15.): the lower side sticks to what it lies on at the start (closer than .3 mm) and takes 15 J/m2 to peel off, see engine/cuda/glue.h
        for x, part in zip(scene, self.parts):
            if 'glue' in x:
                g = dict(x['glue'])                      # again: J/m2 with which it sticks to what it is pressed on later with more than `press` (Pa); nodes: only these stick
                own = self.glue[part]
                where = np.asarray(g.pop('nodes', np.arange(len(own))))
                line = (g.pop('side'), g.pop('hold'), g.pop('again', 0.), g.pop('press', 1e4))
                if g or line[0] not in (1, -1) or 'bricks' in x or 'strip' in x:
                    raise ValueError('glue: side (1 or -1), hold, again, press, nodes; of a sheet')
                own[where] = line
        self.modes = scene if any('mode' in x for x in scene) else None
        if self.modes and any('mode' not in x for x in scene):
            raise ValueError('use either a bank of bending modes or full soft meshes')
        self.mats = mats
        bodies.append(dict(name='sheets', kind='cable', pose=[0, 0, 0, 0, 0, 0, 1]))

    def make(self, e, bodies, grip):
        """After the engine knows its bodies."""
        if self.modes:
            from engine.spring_contacts import make
            return make(self, e, self.modes, grip)
        # Larger scenes use per-node blocks and a packed contact mask.
        limit = 16384 if self.bricks and not self.dense and all(t[3] for t in self.nets) else 1400
        if len(self.start) > limit:
            raise ValueError(f'{len(self.start)} nodes, the card holds {limit} in a scene: take a coarser grid')
        self.e, stuff = e, np.zeros(len(self.stuffs), STUFF)
        for i, k in enumerate(self.stuffs):
            if k in self.materials:
                m = self.materials[k]
                if m.get('law') == 'neo_hookean':
                    if self.foundation:
                        raise ValueError('a foundation uses linear column stiffness')
                    stuff[i]['shear'] = m['young']/(2*(1+m['nu']))
                    stuff[i]['both'] = 2*stuff[i]['shear']*m['nu']/(1-2*m['nu'])
                stuff[i]['core'] = -1
                stuff[i]['mu'] = m['mu']*grip
                stuff[i]['slow'] = m.get('slow', 0)
                if 'penalty' in m:
                    if self.foundation:
                        stuff[i]['firm'] = m['young']
                        stuff[i]['shear'] = m['young']/(2*(1+m['nu']))
                    stuff[i]['core'] = -2
                    stuff[i]['press'] = m['penalty']
                    stuff[i]['side'] = m['penalty']/(2*(1+m['nu']))
                    continue
                stuff[i]['press'] = 4/3*m['young']/(1-m['nu']**2)*np.sqrt(m['radius'])
                stuff[i]['side'] = m['young']/(2*(1+m['nu'])*m['radius'])
                continue
            m = self.sheets[k]
            if m.get('strip'):
                stuff[i]['press'] = -3 if m.get('tubular') else -2 if m.get('woven') else -1
            for f in 'along across both shear lock slow bends stuck rub grow fold half core firm side'.split():
                stuff[i][f] = m[f]
            room = m['half']-m['core']
            stuff[i]['least'] = room*.04
            if m.get('press'):
                stuff[i]['press'], stuff[i]['least'] = m['press'], (3*m['firm']*room**3/m['press'])**.25
            stuff[i]['bend'] = bending(m)
            stuff[i]['mu'], stuff[i]['yield'], stuff[i]['air'] = m['mu']*grip, m['crease'], AIR
        node, tri, hinge, spot, skin = self.arrays
        bricks = np.concatenate(self.bricks) if self.bricks else np.empty(0, BRICK)
        # The mean volume term is replaced by the current determinant
        # gradient on device. The preconditioner keeps the full rest K.
        for b in bricks:
            if b['rubber_volume']:
                lam = stuff[node['stuff'][b['v'][0]]]['both']
                b['K'] -= lam*b['rubber_volume']*np.einsum('ij,kl->ikjl', b['grad'], b['grad'])
        bricks = bricks.astype(BRICK)
        # Positive body index at the root, negative on the free part.
        # The attached nodes retain their real mass, including the root.
        parent = None
        if self.mounts:
            if len({name for _, name, _ in self.mounts}) > 16:
                raise ValueError('at most 16 moving parents in the soft solve (MOVERS)')
            parent = np.zeros(len(node), np.int32)
            local = np.zeros_like(self.start)
        for q, name, pins in self.mounts:
            b = e.names.index(name)
            if e.bodies[b]['kind'] not in ('free', 'hinge', 'slide'):
                raise ValueError('a moving parent must be a free body, hinge or slider')
            part = self.parts[q]
            pose = e.rest[b].astype(float)
            if not self.nets[q][3]:
                # Only the seam moves in the rigid frame. Free nodes
                # stay in world coordinates even with two moving ends.
                part = part.start+pins
                if np.any(parent[part]):
                    raise ValueError('a node sewn to two things')
                parent[part] = b
            else:
                parent[part] = -b
                parent[part][pins] = b
            local[part] = (self.start[part]-pose[:3]) @ quat_mat(pose[3:])
        rows, inv = compliance(node, self.dense, e.params["dt"]/e.params["substeps"], stuff, parent)
        for part, net in zip(self.parts, self.nets):
            if net[3]:
                rows[part, 0] = part.start  # identify even a matrix-free solid
        # Euler characteristic zero on a closed triangulated surface.
        # Align only the free torus preconditioner with its starting pose.
        # Mounted parts already rotate their inverse on the device.
        if (parent is None and len(self.parts) == 1 and len(inv) and bricks[0]['rubber_volume']
                and stuff[0]['core'] == -1 and 2*len(np.unique(tri['v'])) == len(tri)):
            stuff[0]['core'] = -3
            flat = node['flat'].astype(float)
            u, _, vt = np.linalg.svd((self.start-self.start.mean(0)).T@(flat-flat.mean(0)))
            u[:, -1] *= np.linalg.det(u@vt)
            rotation = u@vt
            inv = (rotation@inv@rotation.T).astype('f4')
        many, *wall = shells.walls(node, tri, hinge, stuff, self.walls, e.params['dt']/e.params['substeps'])
        count = np.array([len(node), len(tri), len(hinge), len(spot), len(stuff), len(bricks), len(inv), *many, self.paired], np.int32)
        flat = shells.angles(node['flat'].astype(float), hinge).astype(np.float32)          # how the hinges are bent at rest
        wide = max(np.linalg.norm(corners-corners.mean(1)[:, None], axis=2).max() for _, corners, *_ in self.nets)
        compact = self.paired or len(node) > 1400
        near = np.zeros((len(spot), (len(tri)+7)//8 if compact else len(tri)), np.uint8 if compact else bool)
        row, col, bend, thick = 0, 0, 0, stuff['half'].max()
        for (own, corners, v, whole, hinges, sewn), part in zip(self.nets, self.parts):          # which triangles are so close to a spot in the net itself that they are no contact
            if compact:
                # One packed row per solid, excluding its own surface.
                mask = np.zeros(len(tri), bool)
                mask[col:col+len(own)] = True
                near[row:row+len(v)] = np.packbits(mask, bitorder='little')
            else:
                near[row:row+len(v), col:col+len(own)] = kin(own, corners, v, wide+1.3*(stuff['half'][node['stuff'][part][v[:, 0]]]+thick), whole)
            if sewn:
                flat[bend:bend+hinges] = 0
            row, col, bend = row+len(v), col+len(own), bend+hinges
        near = near[self.order] if compact else np.packbits(near[self.order], axis=1, bitorder='little')
        near = np.pad(near, ((0, 0), (0, -near.shape[1] % 4))).view(np.uint32)
        ptr = lambda x: np.ascontiguousarray(x).ctypes.data_as(C.c_void_p)
        lib = e.lib
        lib.mesh_soft.argtypes = [C.c_void_p]*21
        lib.mesh_soft_state.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
        lib.mesh_soft_full.argtypes = [C.c_void_p, C.c_void_p]
        e.check(lib.mesh_soft(e.h, C.cast(bodies, C.c_void_p), *map(ptr, (count, stuff, node, tri, hinge, spot, skin.reshape(-1), self.start, flat, near, bricks, rows, inv, *wall))))
        if self.stiff:
            lib.mesh_soft_patch.argtypes = [C.c_void_p]*10
            many, *pieces = shells.patches(tri['v'], node['flat'].astype(float), self.stiff, hinge, node['mass'] > 1e3)
            e.check(lib.mesh_soft_patch(e.h, *map(ptr, (np.array(many, np.int32), *pieces))))
        if self.glue['side'].any():
            lib.mesh_soft_glue.argtypes = [C.c_void_p]*2
            e.check(lib.mesh_soft_glue(e.h, ptr(self.glue)))
        if self.mounts:
            lib.mesh_soft_mount.argtypes = [C.c_void_p]*3
            e.check(lib.mesh_soft_mount(e.h, ptr(parent), ptr(local)))

    def crossed(self, x):
        """In how many places the sheets run through themselves or each other; x: a row of Engine.nodes()."""
        t = self.arrays[1]
        return crossed(x[-len(self.start):, :3], t['v'][np.isin(t['stuff'], [k for k, name in enumerate(self.stuffs) if name in self.sheets])])

    def full(self):
        """An error if, since it was asked last, a sheet has touched in more places than the engine has room for: what is lost then lets it fall through things, or throws it."""
        most = np.zeros(3, np.int32)
        self.e.check(self.e.lib.mesh_soft_full(self.e.h, most.ctypes.data))
        if most.any():
            what = [f'{n} {name}' for n, name in zip(most, ('contacts', 'sharp corners of rigid things (NEAR_CORNERS)', 'things that move (MOVERS)')) if n]
            raise RuntimeError(f'a sheet or a soft thing touches {" and ".join(what)}: more than the engine has room for (soft.h)')

    def reset(self, env=-1):
        self.e.check(self.e.lib.mesh_soft_state(self.e.h, env, 2, None, None))
        if self.modes and any(p.get('deflection') for p in self.modes):
            # bank_state packs positions, velocities, then (q, qdot).
            initial = self.get(max(env, 0))
            amplitudes = [p.get('deflection', 0.) for p in self.modes for _ in p.get('regions', (0,))]
            modes = initial[-8*len(amplitudes):].view(np.float32).reshape(-1, 2)
            modes[:, 0] = amplitudes
            for copy in range(self.e.batch) if env < 0 else [env]:
                self.set(copy, initial)

    def get(self, env=0):
        """Everything one copy has: put it back with `set`, into any copy."""
        n = C.c_longlong()
        self.e.check(self.e.lib.mesh_soft_state(self.e.h, env, 0, None, C.byref(n)))
        x = np.empty(n.value, np.uint8)
        self.e.check(self.e.lib.mesh_soft_state(self.e.h, env, 0, x.ctypes.data_as(C.c_void_p), C.byref(n)))
        return x

    def set(self, env, x):
        self.e.check(self.e.lib.mesh_soft_state(self.e.h, env, 1, x.ctypes.data_as(C.c_void_p), C.byref(C.c_longlong())))

    def push(self, nodes, v, env=0):
        """Gives some nodes (numbers) speeds v: a hand that is not there."""
        s, n = self.get(env), len(self.start)
        s[24*n+SENV:][:16*n].view(np.float32).reshape(-1, 4)[nodes, :3] = v
        self.set(env, s)

    def nodes(self, env=0, name=None):
        """Places of the nodes (n x 3) of one sheet, or of all."""
        x = self.get(env)[:24*len(self.start)].view(np.float64).reshape(-1, 3)
        return x[self.parts[self.names.index(name)]] if name else x

    def pierced(self, env=0):
        """{(body, triangle of the net): metres}: which rigid things the middle of a sheet runs through, and how deep. What starts like that hangs on it for good, however far the jaws open."""
        z, s, x = np.load(self.e.path), self.e.state()[0][env], self.nodes(env)
        P, out = x[self.arrays[1]['v']], {}
        k = 8
        within = np.array([(i, j, k-i-j) for i in range(k+1) for j in range(k+1-i)])/k
        for b in np.unique(z['body']):
            w = (z['pos'][z['body'] == b].reshape(-1, 3) @ quat_mat(s[b, 3:7]).T+s[b, :3]).reshape(-1, 3, 3)
            for t in np.flatnonzero(((P.max(1) > w.min((0, 1))) & (P.min(1) < w.max((0, 1)))).all(1)):
                near = w[((w.max(1) > P[t].min(0)) & (w.min(1) < P[t].max(0))).all(1)]
                if not len(near):
                    continue                             # no surface near: wholly outside, or it started inside
                q = within @ P[t]
                a, c, d = (w[None]-q[:, None, None]).transpose(2, 0, 1, 3)
                l = [np.linalg.norm(y, axis=2) for y in (a, c, d)]
                turn = np.arctan2((a*np.cross(c, d)).sum(2), l[0]*l[1]*l[2]+(a*c).sum(2)*l[2]+(c*d).sum(2)*l[0]+(d*a).sum(2)*l[1]).sum(1)/(2*np.pi)
                q = q[turn > .5]
                if len(q):
                    out[self.e.names[b], int(t)] = max(far(p, w) for p in q)
        return out
