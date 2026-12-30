"""Source: https://huggingface.co/datasets/IPEC-COMMUNITY/furniture_bench_dataset_lerobot (dataset) | 59.5–126.5 s | Licence: Apache-2.0 + MIT

The back of a printed chair onto two posts, two nuts over them: FurnitureBench, episode 1662 of the port IPEC-COMMUNITY, 59.5-126.5 s (Apache-2.0; chair CAD of clvrai/furniture-bench, MIT). One Franka does it in the film.
Measured in the CAD: holes 16.9 mm over shoulders 15.6 mm, 70 mm apart; thread 14.6 mm thick, 6 mm pitch, two turns, .75 mm deep in each other; the nuts' holes are blind, so a nut that sits stands 2.5 mm over the back. Where the nuts lie: the recorded hand. The back lies 57 mm further from the chair than its record says, since the hand beside it would stand in the chair.
STAND-IN: the round ridges touch each other along the helix by calculation (engine/threads.py); the nut's ridge has the pitch of the post's (in the CAD 5.6 mm). Guessed: weights (a third of full plastic), friction. The printed tags are left out. The legs are screwed in already.
It fails when one hole hangs on its post, when a nut lies on the post or has caught askew without having gone all the way down (6 mm higher), or when the chair falls over."""
import numpy as np
from engine.threads import seat
from engine.materials import loose

scene = dict(
    title='Put the back of the chair onto the two posts of the seat, and screw both nuts on until they do not go any further. The chair stays standing. Let go of everything.',
    task='chair_two_nuts', start_over='path first', exposure=.45, metric_contacts=True,
    objects=[
        dict(name='chair', model='chair_seat', at=[0, 0, .03560], quat=[-.010415, 0, 0, .999946], **loose('plastic', .175), **seat(.004, 1e6, .25)),
        dict(name='back', model='chair_back', at=[-.198, -.022, .01505], yaw=-2, **loose('plastic', .11)),
        dict(name='first', model='chair_nut', at=[.179, .095, .01405], yaw=-9.5, **loose('plastic', .011), thread_mu=.25),
        dict(name='second', model='chair_nut', at=[.106, .107, .01405], yaw=-33, **loose('plastic', .011), thread_mu=.25),
        dict(name='bench', model='plain_bench', at=[0, 0, 0])],
    views=[dict(eye=(.23, -.5, .56), target=(-.03, 0, .045), fov=50), dict(wrist=1)])


def success(r):
    R, t = r.frame('back'); A, a = r.frame('chair')
    axes = np.array([[x, .032473, z] for x in (-.035, .035) for z in (-.015, .015)])
    off = r.local(axes@R.T+t, 'chair')-(axes+[0, -.032973, .04975])
    nuts = np.array([r.local(r.track(n)[-1], 'chair') for n in ('first', 'second')]); nuts = nuts[np.argsort(nuts[:, 0])]
    d = nuts-[[-.035, -.0005, .08125], [.035, -.0005, .08125]]
    return dict(back_seated=bool(np.linalg.norm(off, axis=1).max() < .0016), nut_left=bool(np.abs(d[0]) .max() < .0012), nut_right=bool(np.abs(d[1]).max() < .0012),
                square=bool(all(A[:, 2]@r.frame(n)[0][:, 2] > .998 for n in ('first', 'second'))), standing=bool(A[2, 2] > .999),
                released=bool(all(np.linalg.norm(r.points(n, 'hand'), axis=1).min() > .01 for n in ('first', 'second', 'back'))), still=bool(all(r.speed(n) < .012 for n in ('first', 'second', 'chair', 'back'))),
                high_left=float(round(1e3*d[0, 2], 2)), high_right=float(round(1e3*d[1, 2], 2)))
