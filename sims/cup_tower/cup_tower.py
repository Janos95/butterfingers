"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0059/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=5902.760,5927.640 | 5902.760–5927.640 s | Licence: CC BY 4.0

Build a tower of six cups. Recording: hifi4_stack_three_layers_of_paper_cups_into_a_tower__0059_344, right hand, 24.8 s, TABLE_Z .5866.

Six thin clear plastic cups (the title says paper; they are not) stand upside down on a table with a pink cloth. One hand grips each just below its foot and builds:
4.8 to 6.1 s   yellow, left in the bottom row          13.2 to 15.0 s   the front blue one on yellow and red
7.4 to 8.8 s   red, middle                             16.4 to 18.4 s   the back blue one on red and green
10.0 to 11.5 s green, right                            20.2 to 23.1 s   the far red one on top

Measured by a fit of 260 clicks in 6 wrist and 5 head frames, .9 px: starts +-2 mm (to the hand 5 to 10 mm), rim 75 mm (+-3) and foot 45 mm across flats (+-3). Height 78 mm (+-1.5) from how much higher the hand lets go in the
second and third layer; the pictures alone say 72 to 74. Cloth .70 x .70 m, the table a little larger. Guesses: walls .4 mm (certain is only: under 1 mm), 7 g a cup, table 74 cm high, the turn of the cups' octagons.
The clear drinks cup with the straw at the back right stands there too (rim 88, height 95 mm). It is loose.

NOT FINISHED: the real cups give way in the jaws, the back blue one by about 10 mm. Here they are stiff bodies of the true shape, and the jaws sink 1 mm into their thin walls.
The recorded path knocks over the green cup and fails.
The path that passes is worked out by hand, not recorded: rims 15 mm apart in the bottom row, as in the video (12 to 17). The Franka builds the tower three times of three, 16 of 16 with the hand up to
3 mm off, and with eight rests of 10 s.
Rule: three cups stand with their rims on the table, two one cup height up, one two heights up (+-6 mm), all upside down, at rest, and the hand is 5 cm away. Which colour goes where is free.
Left out: the people, the cable on the floor, and the small cups on the round stool far to the right.
"""
import numpy as np

from engine.materials import loose

GROUND = -.74
RED, BLUE, YELLOW, GREEN = (.84, .05, .03), (.02, .33, .84), (.93, .90, .20), (.42, .88, .28)
START = dict(red=(-.2189, .1347, RED), blue=(-.1034, .2778, BLUE), yellow=(.0422, .2752, YELLOW), red2=(.1258, .1897, RED), green=(.2289, .2234, GREEN), blue2=(.0340, .0769, BLUE))
CUPS, TALL = tuple(START), .078

scene = dict(
    title='Build a tower of the six plastic cups, all upside down: three side by side on the table, two on top of them and one on the very top', task='hifi4_stack_three_layers_of_paper_cups_into_a_tower__0059_344', exposure=1.6,
    objects=[
        *[dict(name=n, model=('tower_cup', dict(rgb=c)), at=[x, y, .0002], yaw=17*i, **loose('plastic', .007)) for i, (n, (x, y, c)) in enumerate(START.items())],
        dict(name='beaker', model='clear_beaker', at=[.320, .411, .0002], **loose('plastic', .012)),
        dict(name='table', model='white_cloth_table', at=[0, 0, 0]),
        dict(name='chair', model='office_chair', at=[-1.15, .62, GROUND], yaw=100),
        dict(name='chair2', model='office_chair', at=[-.52, 1.55, GROUND], yaw=170),
        dict(name='stool', model=('white_round_table', dict(r=.22, height=.50)), at=[2.0, 1.15, GROUND+.50]),
        dict(name='room', model=('white_hall', dict(floor='dark')), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.55, -.45, .50), target=(.03, .18, .05), fov=60), dict(eye=(-.50, -.35, .45), target=(.03, .18, .05), fov=60)],
)


def success(r):
    low = {n: r.points(n)[:, 2].min() for n in CUPS}
    row = sorted(CUPS, key=low.get)
    level = [0, 0, 0, TALL, TALL, 2*TALL]
    return dict(three_layers=all(abs(low[n]-z) < .006 for n, z in zip(row, level)), upside_down=all(r.frame(n)[0][2, 2] > .99 for n in CUPS), still=max(r.speed(n) for n in CUPS) < .02,
                released=min(np.linalg.norm(r.points(n)-r.frame('hand')[1], axis=1).min() for n in CUPS) > .05)
