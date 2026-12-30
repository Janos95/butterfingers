"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0338/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=16802.640,16814.040 | 16802.640–16814.040 s | Licence: CC BY 4.0

HiFi-UMI-2K insert_the_storeroom_door_key__0338_1030, CC BY 4.0.
Existing store_room_key fit of the same lock and bow. Blade edge-on in
the initial wrist view. Flat at entry. Hidden blank and keyway estimated.
0–11.4 s. The Franka path is ours. The hand starts holding the key, rolls
90 degrees and pushes the blade horizontally under the lever. No unlocking.
From the 19-frame fit in store_room_key, the head is 22 x 2.5 mm and the
lever 69 mm above the lock. Assume a 9 x 2.5 mm uncut blade, 9.5 x 2.94 mm
slot 29.6 mm deep, 23 g and ordinary metal friction. Bitting, warding and
pin springs are unseen and omitted. Full insertion leaves under 4 mm to
the end of the slot with the last 25 mm of blade aligned and at rest.
Normal and 10 s pauses between moves pass. Before the first move, holding
the key edge-on for 10 s lets its tip sag about 3 mm in the pads.
"""
import numpy as np
from engine.materials import hinge, loose

START = [-.105, -.319, .89, .70710678, 0, 0, .70710678, .0025]
scene = dict(task='hifi4_insert_the_storeroom_door_key__0338_1030', holding=.0025, floor=0,
             title='Put the key fully into the lock under the storeroom door handle',
             objects=[dict(name='key', model='store_lock_key', at=[-.105, -.26, .89],
                           quat=[0, .70710678, 0, .70710678], **loose('metal', .023)),
                      dict(name='door', model='keyway', at=[0, 0, .99],
                           joints=dict(lever=hinge(.35, .12, stiffness=2., rest=.3)))],
             exposure=0.9,
             views=[dict(eye=(0.295, -0.74, 1.17), target=(-0.035, -0.14, 0.997), fov=51),
                    dict(eye=(-.28, -.49, 1.13), target=(0, -.08, .98), fov=45)])
scene['objects'].append(dict(name='lights', model='store_lamps', at=[0, 0, .99]))


def success(r):
    rot, tip = r.frame('key')
    ends = r.local(np.array([tip, tip-.025*rot[:, 1]]), 'door')
    return dict(inserted=.012 < ends[0, 1] < .0165,
                centred=abs(ends[:, 0]).max() < .0003 and abs(ends[:, 2]).max() < .00025,
                flat=abs(rot[2, 0]) < .055, still=r.speed('key') < .01)
