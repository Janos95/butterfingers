"""Source: https://holoassist.github.io/ (dataset) | 5.5–25.5 s | Licence: CDLA-Permissive-2.0

HoloAssist z187-sep-09-22-marius_disassemble 5.5-25.5 s (CDLA Permissive 2). Stool turned over on its seat, the M6 nut in the middle of the cross is loosened with a short ring spanner and taken off.
Measured in the film on the seat (320 mm): spanner 94 mm long, ring 18 mm, six-sided hole for 10 mm flats, places of spanner and screwdriver (+-15 mm). Estimated: thread M6 x 1, preload 150 N, masses, splay of the legs. The two tubes of the cross lie in one plane here, one above the other in reality. The stool stands loose. In the film the other hand steadies a leg; the path does without.
THE PATH IS OURS: the ring over the nut, 16 degrees anticlockwise, ring laid back, then 20 strokes of 120 degrees with the finger tips: a person would leave the ring on for longer. Stool turned by 12 degrees, spanner moved by 14 mm from the film's places so that the arm gets by the legs."""
import numpy as np

from engine.materials import loose

scene = dict(
    title='Use the ring spanner to loosen the nut in the middle of the upturned stool, then take the nut off and leave it on the table beside the stool',
    task='stool_nut', exposure=.55, metric_contacts=True,
    objects=[
        dict(name='nut', model='metric_nut', at=[.47, 0, .0251], yaw=7.82526, **{**loose('metal', .0025), 'friction': .55, 'roll': 1e-9, 'thread_mu': .15}),
        dict(name='stool', model='metric_stool', at=[.47, 0, .0001], yaw=42, **loose('metal', 1.95)),
        dict(name='spanner', model='short_ring_spanner', at=[.77, -.053, .0001], yaw=-81, **loose('metal', .018)),
        dict(name='driver', model='ring_driver', at=[.93, -.03, .0141], quat=[-.664463, -.241845, .241845, .664463], **loose('plastic', .105)),
        dict(name='desk', model='spray_desk', at=[0, 0, 0])],
    views=[dict(eye=(.66, -.61, .82), target=(.6, 0, .06), fov=52),
           dict(eye=(.47, -.30, .55), target=(.52, 0, .03), fov=55)])


def success(r):
    # while the nut is still down on the cross and inside the ring, both turn together against the stool
    used, prev = False, None
    for i in range(len(r.states)):
        N, p = r.frame('nut', i)
        S, W = r.frame('stool', i)[0], r.frame('spanner', i)[0]
        x, y, z = r.local(p+.0025*N[:, 2], 'spanner', i)
        if np.hypot(x, y) < .0015 and -.0025 < z < .0065 and r.local(p, 'stool', i)[2] < .0275:
            now = np.array([np.arctan2(*(S.T @ M)[1::-1, 0]) for M in (N, W)])
            if prev is None:
                prev = now
            turn = np.angle(np.exp(1j*(now-prev)))
            if min(turn) > .1 and abs(turn[0]-turn[1]) < .1:
                used = True
                break
        else:
            prev = None
    p = r.points('nut')
    return dict(loosened_with_spanner=used, on_table=p[:, 2].min() < .0008,
                off_stud=np.linalg.norm(r.local(p.mean(0), 'stool')[:2]) > .16,
                released=r.released('nut', hands=('hand',), clearance=0), still=r.speed('nut') < .01)
