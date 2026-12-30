"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0272/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=15264.600,15274.680 | 15264.600–15274.680 s | Licence: CC BY 4.0

Take the ear of corn out of the small plate. Recording: hifi3_take_the_corn_out_of_the_dinner_plate.

The jaws are open by 61.0 mm on the way down and by 60.3 mm while they carry the corn: that gives its thickness to half a millimetre.
Where it lies comes from the wrist camera and from the hand at 5.9 s. The table height is 30 mm more than the wrist camera says;
higher up the finger tips would go through the plate. Table edge, wall and chair come from the cameras, to about 40 mm.
"""
import numpy as np

from engine.success import in_jaws

WIDTH = .0596
TURN, SPOT = -18, (.1436, .5317)

scene = dict(
    title='Take the corn out of the plate and hold it up', task='hifi3_take_the_corn_out_of_the_dinner_plate', exposure=1.9,
    back=.013,                                           # the ear is thick: the Franka's palm lay 11 mm deep on it and turned it out of the jaws
    objects=[
        dict(name='corn', model=('corn', dict(width=WIDTH)), at=[*SPOT, .0092], yaw=TURN, mass=.12, friction=.7),
        dict(name='plate', model=('bread_plate', dict(r=.088, height=.019)), at=[.152, .528, 0], mass=.33, friction=.5),
        dict(name='table', model='gingham_table', at=[0, .70, 0]),
        dict(name='wall', model='ribbed_glass_wall', at=[.25, 1.22, 0], yaw=-25),
        dict(name='chair', model='chair', at=[.86, .40, -.74], yaw=-60),
        dict(name='room', model='white_hall', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.62, -.10, .48), target=(.10, .52, .02), fov=60), dict(eye=(-.36, .06, .34), target=(.14, .54, .03), fov=58)],
)


def success(r):
    p, q = r.points('corn'), r.frame('plate')[1]
    return dict(firm=np.ptp([r.local(r.frame('corn', i)[1], 'hand', i) for i in range(-50, 0)], axis=0).max() < .005,
                out=p[:, 2].min() > r.points('corn', i=0)[:, 2].min()+.03, in_hand=r.distance('hand', 'corn') < .04 or in_jaws(r, 'corn'), plate_flat=r.tilt('plate') < 30,
                plate_stays=((r.track('plate')[-1]-r.track('plate')[0])**2).sum()**.5 < .06, corn_height_mm=1e3*p[:, 2].min(), plate_moved_mm=1e3*((r.track('plate')[-1]-r.track('plate')[0])**2).sum()**.5)
