"""Source: https://hd-epic.github.io/ (dataset) | 20.5–24.5 s | Licence: CC BY-NC 4.0

Plug the charging cable into the back of the vacuum cleaner. HD-EPIC P03-20240218-094452, 20.5 to 24.5 s (CC BY-NC 4.0, NON-COMMERCIAL).

The person holds the plug by its grip and pushes it straight into the small socket in the dark back of the vacuum cleaner that lies on the floor. The hand covers the socket.
From the film: grip 11 mm thick, metal some 5 mm, battery about 100 mm high (a few pixels each: +-20 %). Taken for the common 5.5/2.1 plug, 10 mm long. NOT seen, so assumed: the socket's bore (6.0 mm: .25 mm to spare all round,
a .4 mm bevel), its post (1.9 in 2.1 mm), the bronze spring in it (a stiff leaf on a sprung hinge, .3 mm in the way, about 1.2 N), its place on the back, weight of the vacuum (1.65 kg). The tied bundle of the cable is left out, its free part is there. The path is ours.
"""
import numpy as np

from engine.materials import loose

JACK = .0681                                             # height of the socket over the floor
LONG = .010                                              # the plug's metal
START = (-.108, .078, .151)                              # its tip

scene = dict(
    title='Seat the plug of the charging cable all the way in the socket in the back of the vacuum cleaner. Let go of the plug and move the gripper clear of it',
    task='charger_in_vacuum', exposure=1., holding=.0108, start_over='path first',
    objects=[
        dict(name='plug', model='charger_barrel', at=list(START), quat=[0, -.70710678, 0, .70710678], **loose('rubber', .006)),
        dict(name='vacuum', model='vacuum', at=[0, 0, .0001], **loose('plastic', 1.65),
             joints={'leaf': dict(mass=.0005, friction=0., damping=3e-5, mu=.2, stiffness=.145, rest=0.)}),
        dict(name='hall', model='oak_hall', at=[0, 0, 0]),
        dict(name='lights', model='vacuum_lamps', at=[0, 0, 0]),
    ],
    cables=[dict(name='lead', radius=.00155, density=.014, EI=5e-5, friction=.45, step=.008, rgb=(.09, .09, .10), start=dict(to='plug', at=[0, 0, .042], dir=[0, 0, 1]),
                 points=[[-.20, .078, .151], [-.26, .10, .118], [-.32, .17, .072], [-.32, .22, .05], [-.28, .25, .058], [-.21, .26, .10]], end=dict(to='world', at=[-.202, .27, .143], dir=[0, 0, -1]))],
    views=[dict(eye=(-.34, -.44, .46), target=(-.01, .035, .07), fov=49), dict(eye=(-.46, .12, .21), target=(0, 0, .065), fov=40)],
)


def success(r):
    R, tip = r.frame('plug')
    e = r.local(np.array([tip, tip+.008*R[:, 2]]), 'vacuum')
    side = np.linalg.norm(e[:, 1:]-[0, JACK-.0001], axis=1).max()
    return dict(all_the_way_in=LONG-.0015 < e[0, 0] < LONG+.0005 and side < .0006, still=max(r.speed('plug'), r.speed('vacuum')) < .012,
                released=np.linalg.norm(r.points('plug', 'hand'), axis=1).min() > .03, in_mm=1e3*e[0, 0], side_mm=1e3*side)
