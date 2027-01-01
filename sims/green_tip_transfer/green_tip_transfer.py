"""Source: https://huggingface.co/datasets/robot-lev/rh20t_cfg1/resolve/main/videos/observation.images.cam_750612070851/chunk-000/file-139.mp4#t=796.7,922 | 796.7–922.0 s | Licence: CC BY-SA 4.0

RH20T, Fang et al., cfg1 episode 3189, task 204, 51–176.3 s. Start after the
loaded box has turned and the first two tips have been transferred. Also used
the overhead (035622060973) and wrist (043322070878) views. The reach order is estimated.
The loaded rack sits next to the other throughout instead of sliding up
to it during the first reach.
Seven by four square wells, tips in alternating holes, boxes at right angles.
Estimated from the large tips and gripper: pitch 19 mm, wells 14 mm, shoulder
16 mm across, point 89 mm below it, box 103 mm high. Positions, obscured
holes, masses and friction estimated. Open lids modelled rigid with each box.
The path is scripted. Any free well is fine.
"""
import numpy as np

from engine.materials import loose
from tools.run import path

PITCH, TOP = .019, .103
SOURCE, DEST = (.532, -.010), (.404, .015)
LOADED = [(c, r) for r in range(4) for c in range(7) if (c+r)%2 == 0 and (c, r) not in ((0, 0), (2, 0), (4, 0))]
STARTED = [(0, 3), (1, 3)]
NAMES = [f'tip_{i}' for i in range(len(LOADED)+len(STARTED))]


def hole(box, col, row):
    u, v = (col-3)*PITCH, (row-1.5)*PITCH
    x, y = (-v, u) if box == SOURCE else (u, v)
    return box[0]+x, box[1]+y


scene = dict(
    title='Move the eleven remaining pipette tips one at a time to the green rack that already has two. Leave all thirteen standing point down in separate holes and withdraw the hand.',
    task='green_tip_transfer', exposure=.45, start_over='path first',
    objects=[
        *(dict(name=n, model='macro_tip', at=[*hole(box, *cell), TOP+.0001], **loose('plastic', .003))
          for n, (box, cell) in zip(NAMES, [(SOURCE, h) for h in LOADED]+[(DEST, h) for h in STARTED])),
        dict(name='source', model='green_well_box', at=[*SOURCE, .0001], yaw=90, **loose('plastic', .155)),
        dict(name='destination', model='green_well_box', at=[*DEST, .0001], **loose('plastic', .155)),
        dict(name='table', model='marble_table', at=[0, 0, 0]),
        dict(name='room', model='pipette_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.46, -.43, .52), target=(.46, -.015, .09), fov=39),
           dict(eye=(.57, .46, .43), target=(.47, 0, .085), fov=39)],
)


def success(r):
    occupied = set()
    for n in NAMES:
        x, y, z = r.local(r.track(n)[-1][:3], 'destination')
        c, w = x/PITCH+3, y/PITCH+1.5
        i, j = round(c), round(w)
        if (0 <= i < 7 and 0 <= j < 4 and max(abs(c-i), abs(w-j))*PITCH < .0025
                and abs(z-TOP) < .003 and r.tilt(n) < 12):
            occupied.add((i, j))
    return dict(all_seated=len(occupied) == len(NAMES), seated=len(occupied),
                boxes_upright=max(r.tilt(b) for b in ('source', 'destination')) < 5,
                still=all(r.speed(n) < .03 for n in NAMES), released=r.released(*NAMES))


def demo():
    # Along the row of seven, close across the row. Turn a quarter turn
    # for the two staggered rows to keep the pads out of occupied wells.
    across = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    targets = [(c, 3) for c in range(2, 7)]+[(c, 2) for c in (1, 3, 5)]+[(c, 1) for c in (0, 2, 4)]
    wide, grip = .021, .014
    keys = [(0., (.47, -.125, .27), across, wide)]

    for k, (src, dst) in enumerate(zip(LOADED, targets)):
        rot = across if k < 5 else np.eye(3)
        a, b = hole(SOURCE, *src), hole(DEST, *dst)

        def move(dt, xy, height, gap):
            keys.append((keys[-1][0]+dt, (*xy, height), rot, gap))

        move(.95 if k == 5 else .67, a, .25, wide)
        move(.50, a, .114, wide)
        move(.18, a, .114, wide)
        move(.20, a, .114, grip)
        move(.18, a, .114, grip)
        move(.61, a, .25, grip)
        move(.72, b, .25, grip)
        move(.65, b, .12, grip)
        move(.17, b, .12, grip)
        move(.19, b, .12, wide)
        move(.18, b, .12, wide)
        move(.46, b, .25, wide)
    move(.55, (.46, -.16), .29, wide)
    return path(keys)
