"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0116/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=9887.400,9897.080 | 9887.400–9897.080 s | Licence: CC BY 4.0

Pick up the glasses case, left hand. Recording: hifi3_pick_up_the_glasses_case.

The jaws close across the near half of the case at 2.9 s, turned 29 degrees about its long axis, and hold it at a gap of 62.4 mm.
Its ends and the tissue box come from points in the wrist video;
within their error the case was moved 2.5 mm across its length, where it is held best. The lower jaw's tip is 4 mm above the table then; the table's
height is known to about 5 mm. The recording ends with the case held in the air.
"""
from engine.success import in_jaws

scene = dict(
    title='Pick up the glasses case', task='hifi3_pick_up_the_glasses_case', exposure=1.3,
    objects=[
        dict(name='case', model='zip_case', at=[-.0038, .1052, 0], yaw=-42.5, mass=.11, friction=.6),
        dict(name='tissues', model='tissue_box', at=[-.235, .395, 0], yaw=11),
        dict(name='table', model=('table', dict(x0=-.44, x1=.66, y0=-.11, y1=.49, white=True)), at=[0, 0, 0]),
        dict(name='grommet', model='cable_grommet', at=[.255, .420, 0]),
        dict(name='cupboard', model=('block', dict(size=(.42, .30, 1.6), rgb=(.88, .90, .90))), at=[.95, .36, .06]),
        dict(name='chair', model='chair', at=[-.95, -.35, -.74], yaw=60),
        dict(name='room', model=('work_hall', dict(back='red_brick', y1=.54)), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.52, -.52, .48), target=(-.02, .12, .10), fov=60), dict(eye=(-.55, -.30, .36), target=(.0, .12, .08), fov=58)],
)


def success(r):
    p = r.points('case')
    return dict(lifted=p[:, 2].min() > .03, held=r.distance('hand', 'case') < .10 or in_jaws(r, 'case'), still_in_hand=r.speed('case') < .10)
