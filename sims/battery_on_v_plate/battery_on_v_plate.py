"""Source: https://holoassist.github.io/ (dataset) | 316–326.5 s | Licence: CDLA-Permissive-2.0

Slide a V-mount battery down into the wedge of its plate in the free bay of a scanner's foot until it catches.

Recording: HoloAssist R115-10Aug-Navvis-Part1, 316 to 326.5 s (CDLA-Permissive-2.0). Batteries "V98" with a wedge on their back; black plates with a wedge shaped pocket on the white sheets between the bays, open above, their
release button in a notch of the sheet. The person puts the battery in, comes down before the plate, lifts it again, presses it against the plate and slides it down, then pushes on its top with the thumb.

Sizes: battery 91 x 55 x 120 mm and 0.70 kg (listing of a V-mount battery of that name, 98 Wh); bay 104 mm wide and 105 deep, plate's upper edge about 1 cm under that of the sheet, by proportion to the battery in frames at 317, 322 and 327 s.
Guesses: the wedge (46 to 33 mm wide, 52 long, 5.9 thick; seen on the battery's back but not to be measured), its room in the pocket (.35 mm to each side, .4 mm between the lips), the catch (under the release button, above the wedge, 3 mm out, spring 1.4 to 3.6 N), depth of the bay (165 mm), friction.
STAND-IN: the release button does not move; no electric contacts that spring.
The M6 upper body and wheels follow the product silhouette. The open transit case, dark striped carpet, V98 print and laser housing follow frames of the recording.
Wheel spacing, unseen hardware, small print, room and lights are estimates. The Franka sets the battery on the wheel cover to regrip it.
THE PATH IS OURS.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import loose
from tools.run import SIMS

SEATED = np.array([0., -.0127, -.125])                   # middle of the lower edge of the battery's back when it hangs in the plate
IN_HAND = np.array([[0, -1., 0], [1., 0, 0], [0, 0, 1]])  # the battery's axes in the hand: its back to the hand's -x
SPOT = np.array([-.0275, 0., -.1109])                    # and where that edge is: the fingers reach 18 mm down from its top
hand = np.load(SIMS/'battery_on_v_plate/battery_on_v_plate.npz')['initial_hand']
H = quat_mat(hand[3:7])

scene = dict(
    title='Slide the black battery down into the free bay so that the wedge on its back runs into the plate behind it, and push it down until it catches, level with the battery in the bay behind it; then let go of it',
    task='battery_on_v_plate', exposure=.85, holding=.055, clearance=.35,
    objects=[
        dict(name='battery', model='v_mount_battery', at=(hand[:3]+H @ SPOT).tolist(), quat=mat_quat(H @ IN_HAND).tolist(), **loose('plastic', .70)),
        dict(name='other', model='v_mount_battery', at=(SEATED+[0, .108, 0]).tolist()),
        dict(name='scanner', model='mobile_scanner', at=[0, 0, 0], joints=dict(latch=dict(mass=.010, friction=.1, damping=.8, mu=.3, stiffness=700., rest=-.002))),
        dict(name='room', model='navvis_lab', at=[0, 0, -.385]),
    ],
    views=[dict(eye=(.10, -.52, .42), target=(.01, -.03, -.01), fov=45), dict(eye=(.42, -.30, .36), target=(0, -.03, .01), fov=42)],
)


def success(r):
    d = r.track('battery')[-1][:3]-SEATED
    R = r.frame('battery')[0]
    return dict(all_the_way_down=abs(d[2]) < .0012, in_the_plate=abs(d[0]) < .0012 and abs(d[1]) < .0012, straight=min(R[0, 0], R[2, 2]) > np.cos(np.radians(1.5)),
                still=r.speed('battery') < .02, released=np.linalg.norm(r.points('battery', 'hand'), axis=1).min() > .03,
                x_mm=1e3*d[0], y_mm=1e3*d[1], z_mm=1e3*d[2])
