"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0325/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=12699.240,12712.640 | 12699.240–12712.640 s | Licence: CC BY 4.0

A white store-room door with a long steel lock plate under its lever handle, a small key in the lock. The hand takes the key by its flat head, turns it counterclockwise with one roll of the wrist and lets go. Nothing is loose; the key is all there is to hold: 22 mm wide, 2.5 mm thick.

Rebuilt from hifi4_turn_the_storeroom_door_key__0325_942 (right hand): 6.8 to 7.0 s the jaws shut on the key 40 mm off the plate, 7.2 to 11.0 s the hand rolls by 152 degrees, 11.4 s it lets go. Ours does the same.
The key lies flat at the start (its right end 5 degrees low) and turns by about 160 degrees, +-7, in the pictures. The rule asks for 120, clearly past upright and more than a push from one side gives, and the key at rest; a hand that stays at the key is no fault.
Camera and door fitted together to 19 wrist frames, 1 to 4 px: door edges, three grooves, sign, plate, boss, lever and key. From the key's axis on the door's face: door from -90 to +800 mm, plate +-34 mm wide, from -139 to +195 mm,
its front 12 mm off the door, lever 55 to 71 mm off it and 69 mm above the key, the door's top 1.05 m above it. The recording's floor is not seen: the door is taken to be 2.04 m high, the key's axis then stands at .99 m.
The pads do not hold the key square: in the video the jaws are forced from 7.4 to 13.6 mm apart while they turn it, so the key leans by some 30 degrees between them.
Guessed: how hard the lock turns: .2 N m, no click. The jaws forced apart by a 22 mm wide key at 10 to 20 N, a usual grip, mean .2 to .4. How far it could turn (180), the lever's spring, the key's play in the lock (none), its .03 kg, everything behind the camera. The lever turns when pushed but the door stays locked.
Path: recorded, --lean .0203 -.0334. The Franka's: the same with three changes, put into the .npz by hand: 11 mm farther out and 4 mm to the left and down, for its palm is broader than the glove and else pushes the lever by 12 degrees as it rolls; and the jaws press from 6.9 to 11.4 s."""
import numpy as np

from engine.materials import hinge

KEY, YAW = (.1079, .3396, .9903), -5.84                  # the key's axis on the face of the door, and where the door looks

scene = dict(
    title='Turn the key in the lock under the door handle counterclockwise by at least 120 degrees', task='hifi4_turn_the_storeroom_door_key__0325_942', exposure=.5, floor=0, start_over='path first',
    real={'door/key': 160.},
    objects=[
        dict(name='door', model='store_room_door', at=list(KEY), yaw=YAW, joints={'key': hinge(.03, .011, friction=.2, damping=.004), 'lever': hinge(.35, .12, stiffness=2., rest=.3)}),
        dict(name='room', model=('loft', dict(x0=-2.2, x1=2.4, y0=-3.0, y1=.12, h=2.64, floor='epoxy', back='white', left='white', right='windows')), at=[KEY[0], KEY[1], 0], yaw=YAW),
    ],
    views=[dict(eye=(.55, -.45, 1.45), target=(.12, .30, 1.02), fov=52), dict(eye=(-.45, -.35, 1.35), target=(.12, .30, 1.02), fov=52)],
)


def success(r):
    q = r.angle('door/key')
    return dict(turned=q > 120, was_level=abs(r.angle('door/key', 0)) < 3, still=abs(q-r.angle('door/key', -30)) < 2, turned_deg=float(q))
