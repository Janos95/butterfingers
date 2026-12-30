"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0203/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=5844.000,5870.800 | 5844.000–5870.800 s | Licence: CC BY 4.0

Stack three small bowls. Recording: hifi_stack_the_bowls_together, TABLE_Z .641.

The wrist camera, fitted to the recorded path, gives the table's height, the far bowl's place and the bowls' size: 117 to 122 mm wide.
The jaws close on the rim of the middle bowl at 6.3 s and of the near one at 16.3 s; each bowl's axis lies its radius away along the jaws.
Both are let go some 15 mm above their seat, at 10.3 and 22.2 s, and drop into the bowl below, as in the video.
"""
from engine.success import stacked

middle, near, far = [.0105, .0440, 0], [.0050, -.0725, 0], [-.0305, .1685, 0]

scene = dict(
    title='Stack the bowls so that each one sits all the way down in the one below', task='hifi_stack_the_bowls_together', exposure=1.6,
    objects=[
        dict(name='far', model='rim_bowl', at=far, mass=.065, friction=.45),
        dict(name='middle', model='rim_bowl', at=middle, mass=.065, friction=.45),
        dict(name='near', model='rim_bowl', at=near, mass=.065, friction=.45),
        dict(name='desk', model='white_desk', at=[.033, .121, 0]),
        dict(name='cup', model='strap_cup', at=[-.300, .352, 0], yaw=0),
        dict(name='strip', model='folded_strip', at=[-.206, .274, 0], yaw=-51),
        dict(name='puck', model='puck', at=[.255, -.040, 0]),
        dict(name='extinguisher', model='extinguisher', at=[.98, .27, -.74], yaw=-60),
        dict(name='extinguisher_box', model='extinguisher_box', at=[1.300, .282, -.74], yaw=-8),
        dict(name='side_table', model='side_table', at=[1.78, -.02, -.74], yaw=12),
        dict(name='room', model='brick_corner', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.42, -.40, .42), target=(-.01, .07, 0), fov=60), dict(eye=(-.33, -.33, .30), target=(0, .08, .01), fov=60)],
)


def success(r):
    names, nested, step = stacked(r, ('far', 'middle', 'near'), .004, (.004, .009))           # in any order; the first is the lowest
    return dict(nested=nested, upright=max(map(r.tilt, names)) < 4, on_desk=abs(r.points(names[0])[:, 2].min()) < .002, still=max(map(r.speed, names)) < .02,
                released=min(r.distance('hand', n) for n in names) > .10, step_mm=1e3*min(step))
