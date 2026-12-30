"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0313/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=4374.680,4383.800 | 4374.680–4383.800 s | Licence: CC BY 4.0

Lift the apple off the glass plate. Recording: hifi3_take_the_apple_out_of_the_dinner_plate. Test only: held-out recording.
Simple World Lab, HiFi-UMI-2K, episode 0313_400, head camera.

The jaws hold it at a gap of 85 mm. A ball 85 mm wide, seen by the wrist camera at that moment, lies 5 mm from the middle of the pads, and
the same ball fits the pictures before the grasp; plate and coaster are those of apple_plate, the plate's rim gives the table's height."""
import numpy as np

scene = dict(
    title='Take the apple off the dinner plate', task='hifi3_take_the_apple_out_of_the_dinner_plate', exposure=0.7,
    objects=[
        dict(name='apple', model=('apple', dict(width=.0862)), at=[.0540, .2190, .0053], yaw=140, mass=.21, friction=.7),
        dict(name='plate', model=('glass_plate', dict(r=.072)), at=[.061, .221, 0], mass=.35, friction=.5),
        dict(name='coaster', model='coaster', at=[-.030, -.075, 0], mass=.05),
        dict(name='table', model=('table', dict(x0=-.60, x1=0, y0=-.80, y1=0, white=True)), at=[.26, .728, 0], yaw=17.9),
        dict(name='room', model=('white_room', dict(x0=-2.6, x1=.02, depth=3.4, ledge=None, hall=-.95)), at=[.254, .747, 0], yaw=17.9),
    ],
    views=[dict(eye=(.52, -.42, .52), target=(.05, .22, .10), fov=58), dict(eye=(-.42, -.18, .36), target=(.05, .22, .08), fov=58)],
)


def success(r):
    # The text names no place: held up to the end counts, and so does laid on the table beside the plate, if the jaws lifted it off (not knocked off).
    n = min(50, len(r.states))
    held = np.array([r.local(r.frame('apple', i)[1], 'hand', i) for i in range(-n, 0)])
    z, p = r.track('apple')[:, 2], r.points('apple')
    in_jaws = lambda i: np.linalg.norm(r.points('apple', 'hand', i), axis=1).min() < .05 and np.linalg.norm(r.frame('apple', i)[1]-r.frame('hand', i)[1]) < .08
    up = z[-n:].min() > z[0]+.03 and z[-n:].max() < .60 and np.ptp(held, axis=0).max() < .005 and in_jaws(-1)
    beside = np.linalg.norm((r.track('apple')[-1]-r.track('plate')[-1])[:2])
    # let go, an apple rocks on the spot for some seconds
    laid = abs(p[:, 2].min()) < .004 and beside > .095 and np.ptp(r.track('apple')[-n:], axis=0).max() < .03 and np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03
    return dict(others_stay=all(np.linalg.norm(r.track(n)[-1]-r.track(n)[0]) < .06 and abs(r.tilt(n)-r.tilt(n, 0)) < 30 for n in ('plate', 'coaster')),
                taken=any(r.points('apple', i=i)[:, 2].min() > .03 and np.linalg.norm(r.points('apple', 'hand', i), axis=1).min() < .05 for i in range(0, len(z), 5)), held_up_or_laid_beside=bool(up or laid), beside_mm=1e3*beside, height_mm=1e3*p[:, 2].min())
