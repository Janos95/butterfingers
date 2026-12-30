"""Validate a sewn webbing strip and pack its winding parameters."""
import ctypes as C
import math

# Padding keeps Params compatible with libraries selected via MESH_LIB.
FIELDS = [('reel', C.c_int), ('_reel_pad', C.c_int), ('outer', C.c_float),
          ('layer', C.c_float), ('tail', C.c_float), ('_reel_end_pad', C.c_int)]


def configure(e, p):
    """The hidden roll feeds a single strip, sewn to the exit and loose clip."""
    scene = e.sim.scene
    spec = scene.get('reel')
    if not spec:
        return
    p.reel = e.names.index(spec['hub'])
    hub = e.bodies[p.reel]
    if hub['kind'] != 'hinge' or not hub.get('on') or hub.get('drive') or hub.get('driver'):
        raise ValueError('A reel needs a free-running hub on a loose post')
    strip, = scene['sheets']
    sewn = strip['stitches']
    base = e.names[hub['on']]
    if (len(sewn) != 2 or base not in sewn or not strip['strip'].get('woven')
            or strip.get('period') or scene.get('solids')):
        raise ValueError('Sew the webbing to the reel post and the terminal')
    flat = strip['net'][0]
    lanes = len(sewn[base])-1
    end = next(name for name in sewn if name != base)
    stride = lanes+1
    if (stride < 3 or len(flat)%stride or len(flat) < 2*stride or
            len(strip['net'][1]) != 2*lanes*(len(flat)//stride-1) or
            list(sewn[base]) != list(range(stride)) or
            list(sewn[end]) != list(range(len(flat)-stride, len(flat))) or
            e.bodies[e.names.index(end)]['kind'] != 'free'):
        raise ValueError('Sew one complete end to the reel post and the opposite end to a free body')
    p.tail = float(flat[:,0].max())
    axial = C.c_float(strip['strip']['along']*(flat[:,1].max()-flat[:,1].min())).value
    p.layer, p.outer = spec['layer'], spec['outer']
    a,b = hub['limits']
    if (not all(map(math.isfinite, (p.outer, p.layer, axial, p.tail, a, b)))
            or lanes%2 or not p.layer > 0 or p.outer-b*p.layer/math.tau <= 0
            or p.tail+a*p.outer-a*a*p.layer/(2*math.tau) < .001):
        raise ValueError('Use even lanes and positive winding radius and free length throughout travel')
