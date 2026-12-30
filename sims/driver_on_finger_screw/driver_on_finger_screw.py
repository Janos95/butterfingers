"""Source: https://huggingface.co/datasets/flex-pi/self_repair_gripper_bc (dataset) | 38.5–51 s | Licence: CC BY 4.0

Pick up the blue electric screwdriver and drive the screw home that stands loose in the white gripper finger. A robot did that to its own other hand.

Recording: Flex-pi self_repair_gripper_bc, episode_000003, 38.5 to 51 s (CC BY 4.0). World: on the table below the screw hole, x towards the driver.

The finger, its hole and the screw are those of `screw_in_finger` (same recording, measured with the wrist cameras' depth, +-1 mm): white face 178 mm over the table, counterbore 9.1 wide and 5 deep, screw 4.9 mm thick, 20 long, head 8.5 across and
5 high, so M5. The driver: 176 mm long, handle 36 across, about 210 g with its battery. The screw begins on its first turn and stands 4.2 mm proud, as a hand leaves it. Its recess is 4.14 mm across flats and 3 deep, the bit 4.00: .07 mm to spare
on each side, and with the bit's worn edges and the countersunk mouth it slides in from about 1.5 mm off. It turns by itself when it is pressed on with more than 3 N, clockwise, 250 turns a minute, and stops at .15 N m
. No picture shows the bit in the recess when the hand stands over it: the handle hides it, the outside camera has to do.
The head's seat 5 mm down is part of the thread's calculation (bearing, engine/threads.py): it takes a real clamping force, about 140 N at .15 N m, and stays tight. The faces under the head and round the shank lie free, out of sight.
Assumed, not measured: pitch .8 (the usual one for M5), the recess (ISO 4762), force, speed and torque of the motor, weights, friction. Left out: 3.5 degrees of roll of the finger, so the screw stands upright.
STAND-IN: the other robot hand is stiff and stands on a post, the driver has no switch or light.
THE PATH IS OURS, found with the Franka: grip at the handle's middle, bit down, over the screw, down into the recess, follow the sinking screw pressing until it stops, lift.
"""
import numpy as np
from engine.materials import loose
HOLE = .178                                              # height of the white face with the screw's counterbore, over the table
TIP, REST = np.array([.17, .17]), .0181                  # where the bit's tip lies; height of the driver's axis
PITCH = .0008
SEAT = (.015, .0036, 200e9*14.2e-6/.015, 2.5e9*33e-6/.015, .15)      # the head's seat over the insert, its radius, stiffness of the steel shank and of the printed sleeve under the head, friction (engine/threads.py)

scene = dict(title='Pick up the blue electric screwdriver and tighten the black screw in the white gripper finger with it, until the screw head is level with the white face, then lift the bit off the screw. The driver turns by itself, clockwise, while its bit is pressed on', task='driver_on_finger_screw', metric_contacts=True, exposure=.5, objects=[
    dict(name='driver', model='blue_driver', at=[*TIP, REST], quat=[0, -.70710678, 0, .70710678],
         joints=dict(bit=dict(mass=.012, friction=.0002, damping=.00001, mu=.2, motor=dict(rpm=-250, trigger=3., stall=.15))), **loose('plastic', .21)),
    dict(name='screw', model='m5_screw', at=[0, 0, HOLE-.0008], quat=[1, 0, 0, 0], thread_mu=.15, bearing=SEAT, **loose('metal', .0048)),
    dict(name='finger', model='gripper_finger', at=[0, 0, HOLE], thread_fixed=True),
    dict(name='table', model='gripper_table', at=[.1, 0, 0]),
    dict(name='room', model=('piggy_room', dict(ground=-.75)), at=[0, 0, 0])],
    views=[dict(eye=(.20, -.16, .30), target=(.02, .03, .19), fov=42)])


def success(r):
    R, p = r.frame('screw')
    tip = r.frame('driver/bit')[1]
    turns = np.unwrap([np.arctan2(a[1, 0], a[0, 0]) for a in (r.frame('screw', i)[0] for i in range(len(r.states)))])
    # With its head on the floor of the counterbore the screw's origin (under the head) stands 5 mm below the white face; a fifth of a turn less is .16 mm.
    return dict(tight=np.hypot(p[0], p[1]) < .0004 and abs(p[2]-HOLE+.005) < .00016, straight=np.degrees(np.arccos(np.clip(-R[2, 2], -1, 1))) < 1.5, screwed=turns[0]-turns[-1] > 2*np.pi*5,
                bit_off=tip[2] > HOLE+.005 or np.hypot(tip[0], tip[1]) > .02, still=r.speed('screw') < .01, high_mm=1e3*(p[2]-HOLE+.005), turns=(turns[0]-turns[-1])/2/np.pi)
