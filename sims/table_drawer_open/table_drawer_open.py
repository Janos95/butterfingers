"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0200/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=9601.640,9618.120 | 9601.640–9618.120 s | Licence: CC BY 4.0

Pull open the drawer of a coffee table, right hand. Recording: hifi2_open_the_drawer_of_the_coffee_table.

The drawer has no knob. From 9.0 s one jaw reaches under its front board, which hangs a little below the box, the other stays in front of it;
so they pull it 10 cm towards the body until 10.6 s and let go at 11.3 s. The place of the front follows from where the jaws meet it, on
both sides and from below; how high the table stands above the floor is a guess to about 2 cm. Table and floor lie 9 mm lower than that: there the
lower finger of the glove-shaped hand catches the front board too.
THE FRANKA'S PATH IS OURS, not the recorded one (python -m the drawer path table_drawer_open; tools.retarget would overwrite it). The sim had none before: at the recorded height the arm reaches the front board in no way that comes from above.
The hand comes from below (the fingers point upwards, 40 degrees over level) and takes the same front board at its lower edge, one jaw behind it and one in front, pulls it 10.5 cm and lets go.
`ready --physics` is DOUBTFUL, "start 24/32 with the hand off by 5 mm": the front hangs only a little below the box. The Franka holds in 32 of 32 with the hand up to 3 mm off.
The board has no handle and there are two drawers side by side, so the title says which.
"""
import numpy as np

YAW, FACE, H, LOWER = -25., (.174, .449), .420, .009     # the closed front of the right drawer, at its middle; height of the table


def at(x, y, z=0.):
    """A place given in the table's own frame."""
    a = np.radians(YAW)
    return [FACE[0]+x*np.cos(a)-y*np.sin(a), FACE[1]+x*np.sin(a)+y*np.cos(a), z-LOWER]


scene = dict(
    title='Open the right drawer of the coffee table at least 8 cm', task='hifi2_open_the_drawer_of_the_coffee_table', exposure=1.1,
    objects=[
        dict(name='table', model='oval_coffee_table', at=at(0, 0), yaw=YAW, joints={'drawer': dict(mass=1.6, damping=4, friction=1.5, mu=.5), 'left_drawer': dict(mass=1.6, damping=4, friction=1.5, mu=.4)}),
        dict(name='cola', model='cola_bottle', at=at(.12, .30, H+.0003)),
        dict(name='cup', model='strap_cup', at=at(-.66, .30, H+.0003), yaw=120),
        dict(name='room', model=('storage_hall', dict(floor='marble', x0=-2.6, x1=2.6, y0=-2.4, y1=2.0, left='windows')), at=at(0, 0, .74), yaw=YAW+25),
    ],
    views=[dict(eye=at(.75, -.95, 1.05), target=at(-.08, .05, .32), fov=52), dict(eye=at(-.55, -.75, .55), target=at(.02, .0, .32), fov=50)],
)


def success(r):
    travel = [r.angle('table/drawer', i) for i in range(-50, 0)]
    return dict(hand_clear=np.linalg.norm(r.points('table/drawer')-r.frame('hand')[1], axis=1).min() > .05,
                open=travel[-1] > .08, still=np.ptp(travel) < .002, released=r.distance('hand', 'table/drawer') > .10, travel_m=travel[-1])
