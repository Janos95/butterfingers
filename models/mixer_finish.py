"""Assembly101 9085-b05c. Original colour maps in mm for the toy's moulded details."""
from math import atan2, cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from models import kit as K


class Finish:
    """Lay out several projections on one map. Leave the back and mating faces plain."""

    def __init__(self, name, color, width, height, scale=7):
        self.name = name
        self.scale = scale
        self.size = width, height
        self.im = Image.new('RGB', (width*scale, height*scale), color)
        self.draw = ImageDraw.Draw(self.im)
        self.color = color

    def tint(self, gain):
        return tuple(round(min(255, b*gain)) for b in self.color)

    def panel(self, x, y, w, h, r, gain=1., inset=False, lip=.42):
        """Fine edge light and darker return on the mould lines and ejector marks."""
        k = self.scale
        for dz, c in [(-lip, 1.18 if inset else .69), (lip, .64 if inset else 1.24), (0, gain)]:
            self.draw.rounded_rectangle(((x-w/2)*k, (y-h/2-dz)*k, (x+w/2)*k, (y+h/2-dz)*k),
                                        radius=r*k, fill=self.tint(c))

    def ring(self, x, y, r, gain=.89, lip=.36):
        self.panel(x, y, 2*r, 2*r, r, gain, True, lip)
        self.panel(x, y, 2*r-1.35, 2*r-1.35, r-.675, gain*.94, False, lip*.8)

    def apply(self, parts, project, rough=.31):
        path = K.TEX/f'mixer_{self.name}.png'
        im = self.im.filter(ImageFilter.GaussianBlur(self.scale*.115))
        # Low contrast flow marks and tiny scuffs in the glossy plastic.
        rng = np.random.default_rng(9085)
        noise = rng.normal(0, 1.5, (im.height, im.width, 1))
        rgb = np.clip(np.asarray(im) + noise, 0, 255).astype('uint8')
        Image.fromarray(rgb).save(path)
        mat = K.material('mixer_'+self.name, rough=rough, image=path)
        w, h = self.size
        for ob in parts:
            mesh = ob.data
            mesh.materials[0] = mat
            if len(mesh.materials)>1:
                # The cutter has its own material slot on the bore walls.
                mesh.materials[1] = K.material(self.name+'_bore', tuple(x/255 for x in self.tint(.87)), rough)
            uv = (mesh.uv_layers.get('UVMap') or mesh.uv_layers.new(name='UVMap')).data
            for face in mesh.polygons:
                paint = project(ob.name.split('.')[0], face.normal, face.center*1000)
                for i in face.loop_indices:
                    p = mesh.vertices[mesh.loops[i].vertex_index].co*1000
                    x, y = paint(*p) if paint else (1, 1)
                    uv[i].uv = x/w, 1-y/h
            # Two-step radii on the moulded panels turn through 45 degrees
            # per step. Keep real 90 degree corners and cut edges sharp.
            if ob.name.split('.')[0] in ('roof','bonnet','door','pillar','rear','sill',
                                         'frame','plate','step','running_board','fork',
                                         'sole','cheek','post') and len(mesh.vertices)>16:
                K.finish(ob, angle=50)
                mesh.normals_split_custom_set([c.vector for c in mesh.corner_normals])
        return parts


def chassis(parts, deck):
    f = Finish('platform' if deck else 'base', (248, 183, 8), 150, 104)
    # Top of each chassis moulding, with rings around the through holes.
    for s in (-1, 1):
        f.panel(75, 35+20*s, 129, 1, .45)
        for y in (-44, -5, 49):
            u, v = 75+y, 35-13*s
            if deck:
                f.ring(u, v, 5.2)
            else:
                f.panel(u, v, 21, 10, 1.2, .95, True)
                f.panel(u, v, 1.3, 9, .55)
        f.ring(75, 35+15*s, 6.6)
        # Blocks of non-slip ribs along the step and running board.
        for y in range(-63, 65, 3):
            f.panel(75+y, 35+28*s, 1.55, 5.5, .62, 1.06, lip=.29)
    f.ring(98, 35, 6.65)
    for y in (-57, -40, -23, 10, 38, 60):
        f.panel(75+y, 35, 1.45, 12, .65)
    for y in (-49, -31, -7, 24, 48):
        f.panel(75+y, 35, 14, 12, 1.8, .95, True)
    # Side mouldings. The ladder is at the front end of the yellow tank.
    for v in (77, 86, 92):
        f.panel(75, v, 32, 1.5, .55, 1.04)
    for i in range(3):
        f.panel(65, 80+5*i, 8.6, 3.8, .5, .82, True)
    for x in (59.8, 70.2):
        f.panel(x, 85, 1.3, 18, .45, 1.07)
    f.panel(81, 81, 17, 6, .95, .98, True)
    f.panel(77, 79.7, 3.5, 1, .4, 1.08)
    for i in range(5):
        f.panel(9+i*7, 95, 5, 7, .9, .88, True)
    for row in (92, 97):
        f.panel(120, row, 34, 2.4, .6, .95, True, lip=.23)

    def project(name, n, c):
        if n.z > .8 and name in ('plate','frame','running_board'):
            return lambda x,y,z: (75+y, 35-x)
        if abs(n.x) > .85 and abs(c.x) > 21 and name == 'step':
            return lambda x,y,z: (75+y, 89-z)
        if not deck and n.y < -.85 and c.y < -67:
            return lambda x,y,z: (120+x, 101-z*.8)
        if deck and n.y < -.85 and c.y < -67:
            return lambda x,y,z: (23+x, 100-z*.7)
    return f.apply(parts, project)


def cab_trim(parts):
    f = Finish('cab', (247, 243, 227), 66, 94, 9)
    # Three raised white flashes in front of the screw seat on the roof.
    for x in (-12, 0, 12):
        f.panel(33+x, 36, 6, 9, 2.6, 1.03, lip=.9)
        f.panel(33+x, 38.6, 4.6, 2.3, 1., .79, True)
    f.ring(33, 19, 7.65)
    f.panel(33, 19, 12.5, 12.5, 6.25, .94, True)
    f.ring(33, 19, 2.6, .89, .22)
    # Door pressings, handle, and bumper surround.
    f.panel(35, 59, 25.3, 11, 1.3, .99, True, .24)
    f.panel(43, 55.6, 6, 1.45, .65, 1.05, lip=.55)
    for x in (19, 47):
        f.panel(x, 81, 10, 6.9, 2.2, .94, True)
        f.panel(x, 81, 8.3, 5.3, 1.9, 1.06)
        for i in range(-2, 3):
            f.panel(x+i*1.4, 81, .65, 3.5, .3, .94, lip=.12)
    for i in range(5):
        f.panel(33, 77+i*2.15, 14, 1.1, .48, .78, True)

    def project(name, n, c):
        if name=='roof' and n.z > .7:
            return lambda x,y,z: (33+x, 29-y)
        if name in ('door','sill') and abs(n.x) > .8 and n.x*c.x > 20:
            return lambda x,y,z: (32+y, 69-z)
        if n.y < -.8 and c.y < -20:
            return lambda x,y,z: (33+x, 89-z)
    return f.apply(parts, project, .27)


def cradle_trim(parts):
    f = Finish('bearing', (30, 141, 163), 90, 52)
    for s in [-1, 1]:
        u = 45+s*31.5
        f.panel(u, 30, 7.75, 17.2, 1.55, .96, True)
        f.ring(u, 29, 3.2)
        f.ring(u, 13, 3.5)
        for i in (-1, 1):
            f.panel(u+i*2, 37, 1.1, 1.1, .55, 1.1)
    f.panel(45, 44, 51, 4.1, 1.4, .89, True)
    for u in (22, 68):
        f.ring(u, 44, 2.)
    return f.apply(parts, lambda name,n,c: (lambda x,y,z: (45+y, 48-z)) if abs(n.x)>.98 else None)


def bowl(parts, top):
    f = Finish('upper' if top else 'lower', (238, 116, 52), 144, 120, 6)
    # The slanted band of short orange ribs wraps around both halves.
    for i in range(31):
        x = 4 + i*4.35
        for off, gain in [(.58,.68), (-.55,1.17), (0,1.01)]:
            f.draw.line([(k*f.scale,(v+off)*f.scale) for k,v in [(x,28.2),(x+2.2,35.8)]],
                        f.tint(gain), width=round(1.95*f.scale))
    for y in (27.4, 36.6):
        f.panel(72, y, 140, .89, .41, 1.03)
    for y in (9,55):
        f.panel(72, y, 126, .62, .25, .89, lip=.17)
    if top:
        for x,y in ((-13,-9),(13,9)):
            f.ring(72+x, 32-y, 4.74)
        f.ring(72, 32, 9.4)
    else:
        for x,y in ((-13,-9),(13,9)):
            f.ring(32+x, 92-y, 4.25)
        f.ring(32, 92, 8.4)

    def project(name, n, c):
        if name != 'shell':
            return
        if n.z>.99 and not top:
            return lambda x,y,z: (32+x, 92-y)
        if abs(n.y)<.15 and (abs(c.x)>18 or abs(c.z)>20) and not (top and n.z<-.99):
            # Continue the band around the outer corners. The flat pinch
            # faces use the far ends of the map, clear of the circular marks.
            def band(x, y, z):
                d = max(0, 24-abs(z))
                u = x if abs(x)<11 else np.sign(x)*(11+np.hypot(abs(x)-11, d))
                return 72+u, 32-y
            return band
    f.apply(parts, project, .34)
    round_shoulders(parts[0])
    return parts


def tyres(parts):
    # Dark navy rubber with paired tread blocks and a double bead. Keep the
    # tread envelope and every point touched by the jaws on the original mesh.
    f = Finish('tread', (42, 49, 64), 132, 66, 7)
    for i in range(10):
        x = 9.3 + 12.6*i
        for z in (8.8, 15.2):
            f.panel(x, z, 9.6, 4.95, .75, .47, True, .55)
            f.panel(x, z, 8.3, 3.75, .65, .67)
        f.panel(x+6.3, 12, 1.7, 10.5, .8, 1.14)
    for r, gain in [(19.85, .7), (18.8, 1.01), (17, 1.28), (16.3, .75), (15.3, 1.07),
                    (13, .71), (12.5, 1.24), (11.6, .83), (10.65, .46)]:
        f.panel(32, 44, r*2, r*2, r, gain, lip=.33)
    for i in range(10):
        a = i*2*pi/10
        f.draw.polygon([((32+r*cos(a+b))*f.scale,(44+r*sin(a+b))*f.scale)
                        for r,b in [(19,-.18),(19,.18),(17.6,.155),(17.6,-.155)]],f.tint(.72))

    def project(name, n, c):
        if abs(n.z)>.4:
            return lambda x,y,z: (32+x, 44-y)
        if abs(c.x)**2 + abs(c.y)**2 > 15**2:
            center = atan2(c.y,c.x) % (2*pi)
            return lambda x,y,z: (3+126*(center+(atan2(y,x)-center+pi)%(2*pi)-pi)/(2*pi), 19-z)

    f.apply(parts[:1], project, .45)
    f = Finish('rim', (46, 53, 63), 24, 24, 11)
    f.ring(12, 12, 9.7)
    f.ring(12, 12, 8.4, 1.14)
    f.panel(12,12,14.4,14.4,7.2,.46)
    f.draw.regular_polygon((132,132,75),6,rotation=30,fill=(132,149,160))
    f.draw.regular_polygon((132,132,70),6,rotation=30,fill=(101,119,138))
    f.apply(parts[1:],lambda name,n,c: (lambda x,y,z:(12+x,12-y)) if n.z>.8 else None, .36)
    return parts


def round_shoulders(ob):
    """The two exposed arcs beyond the pinch flats. Keep x, y and every
    original corner. Between (19,20) and (25,12) mm the real drum curves
    much more than we can follow. Limit the rise above that chord to 90 µm.
    The flat sides, hole rims, pin seats and the entire seam stay untouched.
    """
    import bmesh

    K.finish(ob)
    mesh = ob.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    old = {tuple(v.co) for v in bm.verts}
    edges = []
    for edge in bm.edges:
        a, b = sorted((v.co*1000 for v in edge.verts), key=lambda p: abs(p.x))
        if a.x*b.x < 0 or a.z*b.z < 0:
            continue
        if np.allclose(np.abs([a.x,a.z,b.x,b.z]), [19,20,25,12], atol=.0001):
            edges.append(edge)
    assert len(edges) == 6
    bmesh.ops.subdivide_edges(bm, edges=edges, cuts=3, use_grid_fill=True)
    added = [v for v in bm.verts if tuple(v.co) not in old]
    assert len(added) == 18
    for v in added:
        # The last quarter remains coplanar right up to the jaw edge.
        u = min(1., (abs(v.co.x)*1000 - 19)/4.5)
        v.co.z += np.sign(v.co.z)*.00009*4*u*(1-u)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts)>3])
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    # Interpolate the normals across the shoulder, without softening the
    # boundary of the grip, the diagonal end trims or the drilled surfaces.
    normals = [c.vector[:] for c in mesh.corner_normals]
    for face in mesh.polygons:
        if abs(face.normal.y) > .01 or abs(face.normal.z) < .4 or abs(face.normal.x) < .4:
            continue
        for i in face.loop_indices:
            p = mesh.vertices[mesh.loops[i].vertex_index].co*1000
            x, z = abs(p.x), abs(p.z)
            if x >= 18.99 and z >= 11.99:
                u = (x-19)/6
                theta = (1-u)*atan2(12,14) + u*atan2(20,6)
                normals[i] = (np.sign(p.x)*sin(theta), 0, np.sign(p.z)*cos(theta))
    mesh.normals_split_custom_set(normals)
