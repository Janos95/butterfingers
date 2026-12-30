"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0359/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=483.840,499.320 | 483.840–499.320 s | Licence: CC BY 4.0

Put the glass plate into the microwave onto its hub. Recording: hifi4_put_in_the_turntable__0359_26.

The clear plate lies on a small white desk, a quarter of it over the edge. The empty hand takes it there by the rim (5.6 s), carries it to the open microwave and lets it go inside (10.3 s).
IN THE VIDEO THE PLATE ENDS 20 mm IN FRONT OF THE HUB, its rim over the oven's edge and the roller ring pushed forward with it; the task asks for what was meant.

Measured by one fit of head camera, wrist camera and hand path (1.9 pixels): plate 255 mm across (+-3), roller ring 179 mm (+-4), desk 60 x 80 cm, cable hole 62 mm, opening 281 x 175 mm (+-4), hub 122 to 128 mm behind it
(+-5). The oven is compact_microwave (models/cold.py), measured in another video: 272 x 168 and 133 mm; both have the same plate, so its numbers are kept. The hub's three arms reach 19 mm (+-2), the knobs under the
plate stand 18 mm from its middle (+-1) and out of its underside. Seen but not measurable, so guessed: height of the knobs 4.5 mm, width 9 mm, glass 4.5 mm thick, weights, friction.
Play: with the knobs between the arms the middle can be up to 6 mm off, and the plate turned by up to 24 degrees either way; the plate passes the opening with 8 mm on either side.
The three rollers turn on their axles.

THE PATH IS OURS, for the reason above and because the arm does not reach the video's first 1.6 s: the plate is taken by its near rim, brought in tilted by 11 degrees, laid down on the far roller and let down by opening the jaws slowly.
It slides 5 mm to the left while the jaws open, so it is let go 4 mm to the right of the hub and 9 mm behind it; 0 to 8 mm to the right and 6 to 12 mm behind also work. Let go 5 mm nearer or 3 mm to the left, a knob stays on an arm.
"""
import numpy as np

SILL, FLOOR, WHEEL, HUB, KNOB = .044, .030, .007, .133, .018      # as in models/cold.py and fridge_shelves.py: the oven's sill and floor above the desk, radius of the rollers, the hub behind the opening
DESK, OVEN = np.radians(36.1), np.radians(-21.9)         # directions
corner, mouth = np.array([-.0172, -.0071]), np.array([.0117, .4790])      # the desk's near corner; the middle of the oven's opening


def on_desk(x, y, z=0.):
    c, s = np.cos(DESK), np.sin(DESK)
    return [float(corner[0]+c*x-s*y), float(corner[1]+s*x+c*y), z]


def in_oven(x, y, z=0.):
    c, s = np.cos(OVEN), np.sin(OVEN)
    return [float(mouth[0]+c*x-s*y), float(mouth[1]+s*x+c*y), z]


scene = dict(
    title='Put the glass plate into the microwave onto the roller ring, so that the three knobs under its middle sit between the three arms of the brown hub and it lies level',
    task='hifi4_put_in_the_turntable__0359_26', exposure=.6,
    objects=[
        dict(name='plate', model='clear_glass_plate', at=on_desk(.1737, .0685, .0046), yaw=86., mass=.60, friction=.25, roll=.0002),
        dict(name='ring', model='brown_roller', at=in_oven(0, HUB, FLOOR+.0001), yaw=-21.9, mass=.025, friction=.25, roll=.0002,
             joints={f'wheel_{k}': dict(mass=.0013, friction=.0008, damping=.0001) for k in range(3)}),
        dict(name='oven', model='glass_microwave', at=in_oven(0, 0), yaw=-21.9),
        dict(name='desk', model='fridge_desk', at=on_desk(0, 0), yaw=36.1),
        dict(name='white_chair', model='shell_chair', at=[-1.15, 1.25, -.73], yaw=150),
        dict(name='room', model=('loft', dict(x0=-2.6, x1=.70, y0=-2.6, y1=2.4, floor='planks', back='white', left='white')), at=[0, 0, -.73], yaw=33.8),
    ],
    views=[dict(eye=(.45, -.50, .75), target=(.03, .35, .05), fov=55), dict(eye=(-.35, -.30, .50), target=(.05, .55, .08), fov=45)],
)


def success(r):
    x, y, z = r.local(r.track('plate')[-1][:3], 'oven')  # the middle of its flat underside, seen from the oven
    off, high = np.hypot(x, y-HUB), z-(FLOOR+2*WHEEL)
    u, v, w = r.local(r.track('ring')[-1][:3], 'oven')
    # With its knobs between the arms the middle can only be up to 6 mm off, and the glass lies on the rollers; with a knob on an arm it stands 4 mm higher or tilts by 2 degrees and more;
    # beside the hub it lies flat only from 16 mm on. The hub is only .5 mm lower than the rollers, so the plate could balance on it with the ring pushed away: all three rollers are under the glass (radius 127,
    # they stand 90 mm from the ring's middle) while the ring is less than 30 mm off.
    return dict(on_the_hub=off < .010, on_the_rollers=abs(high) < .002 and np.hypot(u-x, v-y) < .030 and abs(w-FLOOR) < .005, level=r.tilt('plate') < 1., still=r.speed('plate') < .03, released=np.linalg.norm(r.points('plate', 'hand'), axis=1).min() > .03,
                off_mm=1e3*off, high_mm=1e3*high)
