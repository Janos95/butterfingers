"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0171/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=7884.840,7905.560 | 7884.840–7905.560 s | Licence: CC BY 4.0

Pick up the wired mouse and put it down again. Recording: hifi3_pick_up_and_put_down_the_mouse.

The jaws come down around the front half of the mouse, close on it at 7 s, lift it 40 cm with its cable hanging down, and set it on the desk at 16 s.
Measured: the mouse fills a gap of 69.7 mm and is 136 mm long; its cable, 1.3 m to the plug, was traced on the desk in the head video.
The small coil in the middle of the real tangle is left out.
"""
import numpy as np

YAW, PLACE = -14., np.array([.1792, .0477])
HEIGHT, R = .008, .0017                                      # where the cable leaves the mouse, and its radius
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
mouth = PLACE+[c*-.013-s*.066, s*-.013+c*.066]

TRACE = np.array([[186, 134], [167, 141], [143, 135], [110, 123], [76, 117], [55, 121], [39, 135], [34, 156], [43, 184], [66, 199], [97, 204], [122, 198], [138, 181],
                  [144, 164], [132, 150], [114, 151], [94, 162], [70, 187], [50, 203], [43, 216], [59, 230], [87, 234], [110, 217], [117, 183], [109, 139], [95, 99], [69, 59],
                  [42, 36], [20, 35], [-6, 53], [-31, 82], [-44, 114], [-43, 156], [-44, 206], [-50, 255], [-69, 281], [-93, 281], [-109, 259], [-103, 233], [-85, 216], [-58, 198],
                  [-29, 197], [6, 211], [35, 228]])*1e-3


def lay(trace, step=.004):
    """Points along the traced cable; where it crosses itself the later turn lies on top."""
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(trace, axis=0), axis=1))]
    q = np.arange(0, way[-1], step)
    p = np.stack([np.interp(q, way, trace[:, k]) for k in (0, 1)], 1)
    for _ in range(6):
        p[1:-1] = (p[:-2]+2*p[1:-1]+p[2:])/4
    z = np.full(len(p), R)
    for i in range(len(p)):
        under = [z[j] for j in range(max(0, i-8)) if np.linalg.norm(p[i]-p[j]) < .0062]
        if under:
            z[i] = max(under)+2.1*R
    lift = np.array([max(z[j]-.12*abs(q[i]-q[j]) for j in range(max(0, i-12), min(len(p), i+13))) for i in range(len(p))])
    return np.c_[p, lift]


cable = lay(TRACE)
cable[:, 2] = np.maximum(cable[:, 2], HEIGHT-.16*np.arange(len(cable))*.004)     # down from the mouse to the desk
last = cable[-1, :2]-cable[-4, :2]
tail = np.degrees(np.arctan2(last[1], last[0]))
plug = cable[-1, :2]+.010*last/np.linalg.norm(last)

scene = dict(
    title='Pick up and put down the mouse', task='hifi3_pick_up_and_put_down_the_mouse', exposure=1.35,
    objects=[
        dict(name='mouse', model=('gaming_mouse', dict(width=.0715)), at=[*PLACE, 0], yaw=YAW, mass=.115, friction=.6),
        dict(name='plug', model='usb_plug', at=[*plug, .0041], yaw=tail-90, mass=.008, friction=.5),
        dict(name='desk', model=('desk', dict(x0=-.585, x1=1.55, y0=-.215, y1=.365)), at=[0, 0, 0]),
        dict(name='screen', model=('block', dict(size=(1.15, .012, .62), rgb=(.33, .37, .37), rough=.8)), at=[-.02, .374, -.33]),
        dict(name='screen_2', model=('block', dict(size=(.80, .012, .62), rgb=(.33, .37, .37), rough=.8)), at=[1.10, .374, -.33]),
        dict(name='grommet', model='cable_grommet', at=[.478, .298, 0]),
        dict(name='card', model=('block', dict(size=(.095, .060, .0015), r=.0004, rgb=(.78, .70, .22))), at=[.655, .222, 0], yaw=-20),
        dict(name='bottle', model='cola_bottle', at=[-.155, .312, 0], yaw=30),
        dict(name='chair', model='office_chair', at=[1.05, -.75, -.74], yaw=160),
        dict(name='room', model=('work_hall', dict(floor='grey_planks', y1=1.6)), at=[0, 0, 0]),
    ],
    cables=[dict(name='cable', radius=R, density=.016, EI=6e-5, friction=.45, step=.0098, rgb=(.035, .037, .04),
                 start=dict(to='mouse', at=[-.013, .0665, HEIGHT], dir=[0, 1, 0]), end=dict(to='plug', at=[0, -.001, 0], dir=[0, -1, 0]), points=cable.tolist())],
    views=[dict(eye=(.56, -.40, .50), target=(.12, .08, .08), fov=54), dict(eye=(-.36, -.34, .42), target=(.14, .08, .10), fov=54)],
)


def success(r):
    p = r.points('mouse')
    return dict(lifted=r.track('mouse')[:, 2].max() > .03, flat_on_desk=r.tilt('mouse') < 12 and abs(p[:, 2].min()) < .003, put_down=r.falls('mouse') < 1., still=r.speed('mouse') < .02,
                released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .05)
