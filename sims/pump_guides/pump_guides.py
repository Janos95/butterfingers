"""Source: https://archive.org/details/sailfilm_pump | 121–238 s | Licence: CC BY 2.5

Stanford Artificial Intelligence Laboratory, CC BY 2.5.
https://archive.org/details/sailfilm_pump 121-238 s. Own path for the six
assembly and alignment operations. Omit powered driver and fasteners.
White body treated as located against stops, stand and tray fixed.
From the frontal and overhead views estimate 145 mm flange, 70 mm bore,
88 x 8 mm guides, .36 mm radial body play and .8 mm through clearance.
Assume 1 mm rigid fibre gasket, 27 degree stand, hollow casting masses.
"""
import numpy as np
from engine.materials import loose

scene=dict(task='pump_guides',clearance=.36,exposure=.72,
    physics=dict(iterations=12),  # Resolve the light gasket sandwiched under the casting.
    title='Use both steel pins in the two opposite holes of the white pump to guide the tan gasket and black cover into place. Leave both layers flat with all holes aligned, both pins back in the blue rack, and let go.',
    objects=[
        dict(name='body',model='pump_body',at=[.071,.035,0]),
        dict(name='stands',model='pump_jigs',at=[0,0,0]),
        dict(name='pin1',model='pump_guides',at=[.191,-.145,.004],**loose('metal',.034)),
        dict(name='pin2',model='pump_guides',at=[.255,-.145,.004],**loose('metal',.034)),
        dict(name='seal',model='seal',at=[-.030,-.168,.035],**loose('paper',.009)),
        dict(name='cover',model='impeller',at=[-.169,.032,.088],
             quat=[.23344536,0,0,.97236992],**loose('metal',.61)),
        dict(name='table',model='white_desk',at=[0,0,0]),
        dict(name='room',model='loft',at=[0,0,-.75])],
    views=[dict(eye=(-.5,-.61,.59),target=(0,-.03,.07),fov=48)])


def success(r):
    pins=('pin1','pin2')
    holes=np.array([[0,48],[0,-48],[-80,-19],[-80,19],[41,24],[41,-24]])*.001
    def fit(obj,z,i=-1):
        R,p=r.frame(obj,i)
        err=holes@R[:2,:2].T+p[:2]-[.071,.035]-holes
        return (np.linalg.norm(err,axis=1).max()<.00081 and abs(p[2]-z)<.0006
                and r.tilt(obj,i)<.65)
    def guided(i):
        p,q=(r.frame(n,i)[1] for n in pins)
        return (all(abs(v[0]-.071)<.001 and abs(v[2]-.023)<.002 for v in (p,q))
                and np.max(np.abs(np.sort([p[1],q[1]])-[-.013,.083]))<.001
                and max(r.tilt(n,i) for n in pins)<1.4
                and fit('seal',.060,i) and fit('cover',.061,i))
    def docked():
        feet=np.array([r.frame(o)[1] for o in pins])
        return (np.max(abs(np.sort(feet[:,0])-[.191,.255]))<.001
                and np.max(abs(feet[:,1:]-[-.145,.004]))<.001
                and max(r.tilt(n) for n in pins)<2)
    return dict(guided=any(guided(i) for i in range(0,len(r.states),5)),
                sealed=fit('seal',.060),covered=fit('cover',.061),returned=docked(),
                released=min(np.linalg.norm(r.points(o,of="hand"),axis=1).min()
                             for o in (*pins,"cover","seal"))>.03,
                still=max(r.speed(o) for o in (*pins,'cover','seal'))<.015)
