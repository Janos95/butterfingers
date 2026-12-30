"""Source: https://archive.org/download/MITRES.5.0001/MeltingPoint_MitDigitalLabTechniquesManual.mp4 | 318–334 s | Licence: CC BY-NC-SA 3.0 US

Stand the thin glass tube in a slot of the melting point heater, down in its short chimney.

From: MIT OpenCourseWare, Digital Lab Techniques, melting point (MITRES.5.0001), 318 to 334 s, licence CC BY-NC-SA 3.0 US (not for sale, same licence). A person lowers a tube with powder in its closed end into a Mel-Temp and lets go.
Measured in the film, scale from the Fluke 51 meter beside it (76 mm wide), about 1.15 mm a pixel: grey tube 31 across and 92 high, chimney 20 across and 47 high, the tube stands 55 mm out of the chimney.
From data sheets: tube 90 x 1.6 mm (1.5 to 1.8 are sold), 1.2 bore; the heater takes three tubes side by side.
Guessed: slots 2.2 x 2.2 mm, 23 deep, 4.3 apart, their mouths 12 mm under the rim (the film never looks down the chimney); weights and friction.
Hard: .3 mm of room on each side, and the rim hides the slots from the outside camera; beside a slot the tube stands on the block between chimney and slot and looks right from the side, 23 mm too high.
Stand-ins: the tube weighs 10 g and not .25: below 4 g the engine cannot hold so thin a rod between jaws that press with 40 N (tried .25 to 30 g; it is shot out). Its bore is not there, glass does not break, the heater is off and stands fast, the meter has no cable.
THE PATH IS OURS, found with the Franka: turn the hand until the tube stands straight, over the slot, down, let go. Checked: the path 1 mm off still passes (16 of 16), 1.5 mm off 5 of 16, 2 mm off 0 of 16.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

RIM, BLOCK, FOOT, SLOTS = .189, .177, .154, (-.0043, 0., .0043)      # as in models/gripper_screw_and_meter.py
START, UP, SWAY = np.array([.120, -.030, .300]), .084, np.radians(4.)      # the hand at the start; how far up the tube it holds it; how the tube hangs askew between the jaws, as in the film
OFF = np.array([.005, 0, 0])      # the pads have a cross of grooves 2.8 wide and 1.4 deep: the tube lies on the flat beside the upright one
AXIS = np.array([-np.sin(SWAY), 0, np.cos(SWAY)])        # the jaws close along y
R = np.stack([np.cross([0, 1., 0], AXIS), [0, 1., 0], AXIS], 1)

scene = dict(
    title='Lower the thin glass tube into the short metal chimney of the melting point heater and into one of the three narrow slots down in it, so that it stands upright in the slot, and let go of it',
    task='melting_tube_in_slot', exposure=2., holding=.0012,
    objects=[
        dict(name='tube', model='melting_tube', at=(START+OFF-UP*AXIS).tolist(), quat=mat_quat(R).tolist(), **loose('glass', .010)),
        dict(name='heater', model='melting_point_heater', at=[0, 0, .0001]),
        dict(name='meter', model='temperature_meter', at=[-.091, .030, .0001], **loose('rubber', .30)),
        dict(name='room', model='black_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.30, -.35, .42), target=(0, 0, .19), fov=40), dict(eye=(.06, -.09, .33), target=(0, 0, .18), fov=40)],
)


def success(r):
    p = r.points('tube')
    x, y, z = r.track('tube')[-1][:3]                    # its lower end
    # On the block or on the chimney's rim, beside a slot, its lower end stays 23 mm higher or more.
    return dict(in_a_slot=min(np.hypot(x-s, y) for s in SLOTS) < .0015 and FOOT-.002 < z < FOOT+.003, upright=r.tilt('tube') < 4, still=r.speed('tube') < .03, released=np.linalg.norm(r.points('tube', 'hand'), axis=1).min() > .015,
                high_mm=1e3*(z-FOOT), lean=r.tilt('tube'))
