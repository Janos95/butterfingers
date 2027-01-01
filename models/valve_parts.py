"""Oil valve in an engine cover: plunger, washer, long spring, screwed cap ("Reassembling the Engine", US Office of Education, public domain). Dimensions in mm in the calls."""
import numpy as np
from models import kit as K
from models.metric_thread import metric_stud

TOP, FLOOR = 80., 35.                                    # boss and bottom of the bore over the table
SEG, N = 19., 32                                         # length of one of the five pieces of the spring; sides of the round parts


def around(r, n=N): return r/np.cos(np.pi/n)
def rev(name, pts, mat, n=N): return K.revolve(name, np.asarray(pts, float)*.001, mat, n)
def ring(r0, r1, z0, z1, c=.4): return [(around(r0), z0+c), (around(r0+c), z0), (r1-c, z0), (r1, z0+c), (r1, z1-c),
         (r1-c, z1), (around(r0+c), z1), (around(r0), z1-c)]


def colours():
    return dict(black=K.material('valve_black', (.035, .036, .040), .38),
                steel=K.material('valve_steel', (.60, .61, .62), .32, .8),
                copper=K.material('valve_copper', (.80, .42, .24), .35, .8),
                brass=K.material('valve_cap', (.70, .69, .64), .30, .8),
                spring=K.material('valve_spring', (.45, .46, .48), .30, .8),
                bench=K.material('valve_bench', (.62, .60, .55), .7),
                paper=K.material('valve_light', (1., .985, .96), .5, emit=12.))


@K.model
def valve_bench():
    c = colours()
    return [K.box('light', (-.44, -.62, 1.28), (.36, .08, 1.29), c['paper']),
                           K.box('top', (-.60, -.50, -.03), (.60, .50, 0), c['bench']),
                           K.box('wall', (-.7, .50, -.6), (.7, .53, .9), c['bench'])]


@K.model
def valve_cover():
    """The cover lies on its rim; the valve's bore is at the origin, in a boss at the edge. The thread is a part of its own (metric_nut)."""
    c = colours()
    m = c['black']
    body = K.move(K.extrude('casting', K.circle(.105, 72), .0, .068, m, .004, 2), (.087, 0, 0))
    body = K.cut(body, K.extrude('place', K.circle(.0225, 48), -.01, .09, m))
    p = [body, rev('boss', [(0, 0), (22, 0), (22, 69), (19, 71), (16.5, 72), (16.5, TOP-.4), (16.1, TOP),
                            (around(13.7), TOP), (around(13.7), TOP-10.1), (around(8.6), TOP-10.1), (around(8.6), FLOOR),
                            (0, FLOOR)], m)]
    p.append(K.move(rev('mouth', ring(33, 43, 66, 73, .8), c['steel'], 64), (.062, -.052, 0)))
    for k, (x, y, r, h) in enumerate([(.105, .050, 26, 105),
            (.160, .020, 17, 96)]): p.append(K.move(rev(f'stub{k}', [(0, 67), (r, 67), (r, h-3), (r-3, h), (0, h)], m, 48),
            (x, y, 0)))
    for k, a in enumerate(np.radians(range(0, 360, 30))):
        if abs(a-np.pi) > .3: p.append(K.move(K.extrude(f'bolt{k}', K.hexagon(.008), .067, .073, c['steel']), (.087+.097*np.cos(a), .097*np.sin(a), 0)))
    return p


@K.model
def valve_plunger(r=8., long=30., pocket=5.6, deep=24.):
    """Steel cup, closed end at z = 0, open end up."""
    return [rev('cup', [(0, 0), (r-.8, 0), (r, .8), (r, long-.5), (r-.5, long), (around(pocket+1.2), long),
                        (around(pocket), long-1.6), (around(pocket), long-deep), (0, long-deep)], colours()['steel'])]


@K.model
def valve_washer(): return [rev('washer', ring(10.4, 15.2, 0, 1.5, .25), colours()['copper'], 20)]


@K.model
def valve_spring(r=4.75, wire=1.1, turns=3, n=8):
    """95 mm long when nothing presses it. Five pieces, each slides on the one below against a quarter of the spring: it gets shorter all along, but cannot bow."""
    m = colours()['spring']
    parts, joints = [], {}
    q = r-wire/2
    w = wire/2
    for k in range(5):
        z0 = 0. if k else w
        z1 = SEG if k < 4 else SEG-w
        loops = []
        for i in range(turns*n+1):
            a, z = 2*np.pi*i/n, z0+(z1-z0)*i/(turns*n)
            loops.append([((q+x*w)*np.cos(a)*.001, (q+x*w)*np.sin(a)*.001, (z+y*w)*.001) for x, y in ((-.7, -.7), (.7, -.7), (.7, .7), (-.7, .7))])
        p = [K.loft('coil', loops, m)]
        if k in (0, 4): p.append(rev('end',
                                     [(q-w, 0), (r, 0), (r, wire), (q-w, wire)] if not k else [(q-w, SEG-wire), (r, SEG-wire), (r, SEG), (q-w, SEG)],
                                     m, n))
        g = K.group(f'coil{k}' if k else 'foot', p)
        if k: g.location = 0, 0, k*SEG*.001; joints[f'coil{k}'] = dict(joint='slide', axis=[0., 0., 1.],
                limits=[-.0187, 0.], q0=0., **(dict(on=f'coil{k-1}') if k > 1 else {}))
        parts.append(g)
    return parts, joints


@K.model
def valve_cap(d=20., pitch=3., length=8., lead=3., hollow=5.6, flats=22., high=14.):
    """Origin under its flange, +z towards the thread's end, as engine/threads.py wants it. Hollow from below: the spring goes in."""
    c = colours()['brass']
    shank, tooth = metric_stud(d=d*.001, pitch=pitch*.001, length=length*.001)
    r = d/2-3*np.sqrt(3)*pitch/16
    root = r-.25*pitch
    neck = rev('neck', [(around(hollow), -4), (root, -4), (root, length), (8.2, length), (8.2, length+lead-1.2),
                        (7.2, length+lead), (around(hollow+1.2), length+lead), (around(hollow), length+lead-1.4)], c, 72)
    collar = rev('collar', [(root-.3, -.1), (9.8, -.1), (9.8, .7), (9.5, 1.0), (root-.3, 1.0)], c, 24)                  # keeps the washer in the middle
    head = [rev('flange', [(root-.3, -3), (14.5, -3), (14.5, -.3), (14.2, 0), (root-.3, 0)], c, 48),
            K.extrude('hex', K.hexagon(flats*.001), -(3+high)*.001, -.0031, c, .0008, 2)]
    head[1] = K.cut(head[1], K.revolve('room', [(0, 0), (around(hollow)*.001, 0), (around(hollow)*.001, -.0045), (0, -.0045)][::-1], c, 24))
    return [neck, tooth, collar, *head]
