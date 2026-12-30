"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0258/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=10556.440,10603.880 | 10556.440–10603.880 s | Licence: CC BY 4.0

Stand the four bottles from the top of the small black refrigerator inside it. Recording: hifi4_put_the_drinks_into_the_refrigerator__0258_551.

One after the other, from the front with level fingers: tea (3.5 to 9.5 s), blue drink (14 to 20 s), cola (24 to 30 s), water (35 to 44 s); each is held at the neck under its cap,
drawn forward off the top, lowered in front of the opening and put in. At the end they stand in one row, 6 to 7 cm from middle to middle.
World: the refrigerator, x to the right along its front, y into it, z from the ground.

Measured: from the glove's path the places of all bottles before and after (+-1 cm), the widths of the necks (36 to 39 and 28 to 30 mm), 370 mm (+-5) from the shelf up to the top. By eye in two films: outside 38 x 50 x 43 cm
(+-3), opening 32 x 32 cm (+-2.5), heights of the bottles (+-1 cm), door swung open by about 235 degrees. Guesses: weights (water half empty as seen), friction, everything behind the opening, the room.
Between the walls four bottles leave 63 mm in all, 13 mm each if spread evenly.
Stand-ins: the bottles are stiff and what is in them does not slosh; water and tea are not clear.
THE PATH IS OURS, the bottles go to the recorded places.
"""
import numpy as np

from engine.materials import loose

SHELF, TOP, INNER, BACK = .130, .500, .320, .330         # as in models/number_puzzle_and_bottles.py
KINDS = ('tea', 'blue', 'cola', 'water')
START = dict(tea=(-.0594, .078), blue=(.1173, .114), cola=(.043, .1175), water=(-.063, .211))
WEIGHT = dict(tea=.50, blue=.63, cola=.33, water=.32)

scene = dict(
    title='Take the four bottles from the top of the black refrigerator and stand all of them upright inside it, so far in that none sticks out at the front', task='four_bottles_in_fridge', exposure=1.2,
    objects=[dict(name=k, model=('fridge_bottle', dict(kind=k)), at=[*START[k], TOP+.0002], yaw=20.*i, **loose('plastic', WEIGHT[k])) for i, k in enumerate(KINDS)]+[
        dict(name='fridge', model='small_fridge', at=[0, 0, 0]),
        dict(name='room', model='fridge_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.75, -.75, .95), target=(.0, .10, .36), fov=48), dict(eye=(.15, -.95, .62), target=(.0, .12, .36), fov=45)],
)


def success(r):
    out = {}
    for k in KINDS:
        p = r.points(k)
        out[f'{k}_inside'] = bool(p[:, 0].min() > -INNER/2-.002 and p[:, 0].max() < INNER/2+.002 and p[:, 1].min() > -.002 and p[:, 1].max() < BACK+.002 and abs(p[:, 2].min()-SHELF) < .004)
        out[f'{k}_upright'] = bool(r.tilt(k) < 4)
    return dict(**out, still=max(r.speed(k) for k in KINDS) < .03, released=min(np.linalg.norm(r.points(k, 'hand'), axis=1).min() for k in KINDS) > .02)
