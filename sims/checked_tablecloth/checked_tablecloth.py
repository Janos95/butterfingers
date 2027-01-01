"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0225/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=10047.32,10078.32 | 10047.32–10078.32 s | Licence: CC BY 4.0

Simple World Lab, HiFi-UMI-2K 0225_583. Pull the gathered pink checks out
across the square table, then smooth the remaining folds at the sides.
Estimated from the open jaws and roughly ten checks across: 70 cm cloth,
63 by 61 cm table. Plain woven cotton (246 g/m2), friction and exact folds
are estimates. The starting nodes are a loose gathered sheet settled under
gravity on the table. The robot motions are scripted.
"""
from pathlib import Path

import numpy as np

from tools.run import path

SIDE = .70
STEP = .035
saved = Path(__file__).with_suffix('.npz')


start = np.load(saved)['start']
assert start.shape == ((round(SIDE/STEP)+1)**2, 3)


def checks():
    y, x = np.indices((600, 600))
    colours = np.array([[248, 234, 227], [192, 111, 129]])
    return colours[(x//60 + y//60) % 2].astype(np.uint8)


print_side = checks()
scene = dict(
    title='Spread the pink checked tablecloth flat over the whole tabletop. Smooth out the bunches, cover all four sides and let go. The extra cloth can hang down.',
    task='checked_tablecloth', hands=2,
    objects=[dict(name='table', model='butter_table', at=[0, 0, 0]),
             dict(name='room', model='room', at=[0, 0, 0])],
    sheets=[dict(name='cloth', stuff='trousers', size=(SIDE, SIDE), grid=STEP,
                 start=start, faces=(print_side, print_side, SIDE))],
    views=[dict(eye=(.04, -.64, 1.05), target=(0, 0, .01), fov=49),
           dict(eye=(-.32, -.87, .56), target=(0, 0, .02), fov=55)])


def success(r):
    c = r.sheet('cloth')
    cover = c.covers('table')
    high = c.p[:, 2].max()
    layers = c.above((-.30, -.29), (.30, .29))
    return dict(covered=cover > .97, flat=high < .022, unfolded=(layers > 1).mean() < .025,
                released=c.let_go(), settled=c.still() < .01,
                cover_pct=100*cover, high_mm=1000*high, folded_pct=100*(layers > 1).mean())


def demo():
    def hand(s):
        keys = []
        rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])

        def at(t, x, y, z):
            keys.append((t, (s*x, y, z), rot, .076))

        at(0, .25, -.24, .18)
        for i, (x, y, dx, dy) in enumerate([
                (.145, -.151, .072, -.024),
                (.188, .185, .018, .014)]):
            t = i*1.42
            at(t+.48, x, y, .055)
            at(t+.65, x, y, .008)
            at(t+.77, x, y, .008)
            at(t+1.10, x+dx, y+dy, .008)
            at(t+1.22, x+dx, y+dy, .008)
            at(t+1.42, x+dx, y+dy, .091)
        at(3.20, .25, -.1, .18)
        at(3.50, .25, -.1, .18)
        return path(keys, soft=.04)
    return np.concatenate([hand(1), hand(-1)], axis=1)
