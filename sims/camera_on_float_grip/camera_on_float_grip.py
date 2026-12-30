"""Source: https://holoassist.github.io/ (dataset) | 144–241 s, 66–199 s | Licence: CDLA-Permissive-2.0

Make a small action camera ready and put it on its float grip. A chain in ROUGH form.

Recording: HoloAssist R005-7July-GoPro, 144 to 241 s, and R073-20July-GoPro, 66 to 199 s (CDLA-Permissive-2.0). The micro SD card is pushed into its slot, the battery into its hole, the side door is folded shut; then the camera, standing on its
side, goes with its two fingers between the three prongs of the yellow grip and the thumb screw is pushed down through all five. Both people get it wrong first: one needs four goes for the card and twice cannot shut the door, the other puts the
battery in upside down, sees that the door stays open, takes it out and turns it. Left out: switching the camera on and off; the last turns of the thumb screw.
What looks right and is not: a card that is in but has not clicked (it stands 1.8 mm higher, then the door hides it); a battery turned round (it goes in all the same, its lip stands 2.2 mm too high and the door will not shut).
The try starts after the first failed go at the card (R005, 72 s): it stands in its slot, not clicked.
Smallest gaps: battery .5 mm each side; fingers and prongs .1 mm each side; screw .2 mm all round in five holes that must lie in line.
Sizes: camera 71 x 55 x 33.6 and card 11 x 15 from the makers' sheets; prongs and fingers 3 mm, hole 5 mm: the usual mount. From the pictures (+-1 mm): recess, cap, door. GUESSED: the lip that tells the battery's sides apart, travel of the
card's catch (1.8 mm), springs (card 2 to 5 N, battery contacts 2.5 to 4 N), the force that shuts the door (8 N), play everywhere, weights.
STAND-INS: the card is guided in its slot and cannot be pulled out; the door has a rigid plug instead of a rubber seal; the grip lies in a firm foam bed whose height puts its prongs level with the camera's fingers (in the film the other hand holds it level); the screw stands in a pit of the white tray.
"""
import numpy as np

from engine.materials import catch, hinge, loose

GRIP = np.array([0., -.085, .0357])                      # the grip's hole
CAM = np.array([0., 0., .0001])
HOLE = np.array([0., -.0380, .0355])                     # of the camera's fingers, in its frame
scene = dict(
    title="Get the camera ready and mount it: the red memory card is clicked down in its narrow slot beside the big hole, the battery sits in the big hole with its blue cap level, the camera's side door is shut flat all round, and the camera's two black fingers are between the three yellow prongs of the grip, with the black thumb screw stuck down through all of them",
    task='camera_on_float_grip', exposure=1.1, floor=-.75, clearance=.1,
    objects=[
        dict(name='camera', model='small_action_camera', at=CAM.tolist(), **loose('plastic', .118),
             joints=dict(door=dict(hinge(.007, .054, 'plain'), friction=.003, **catch(8., .054, near=.012)), card=dict(mass=.001, friction=.2, damping=5., stiffness=1500., rest=.0033, **catch(1.5, toggle=True, bottom=-.0002)),
                         contacts=dict(mass=.001, friction=.1, damping=5., stiffness=1250., rest=.0032))),
        dict(name='battery', model='action_battery', at=[.135, .035, .0067], quat=[0., -.70710678, 0., .70710678], **loose('plastic', .038)),
        dict(name='grip', model='float_grip', at=GRIP.tolist(), **loose('plastic', .075)),
        dict(name='screw', model='mount_screw', at=[.105, -.085, .0221], **loose('plastic', .006)),
        dict(name='bed', model='grip_bed', at=[*GRIP[:2], .0001]), dict(name='tray', model='camera_tray', at=[.105, -.085, .0001]), dict(name='bench', model='brown_lab_bench', at=[0, 0, 0])],
    views=[dict(eye=(.26, -.30, .26), target=(.03, -.03, .04), fov=42), dict(eye=(-.24, -.20, .20), target=(0, -.03, .05), fov=42)],
)


def success(r):
    (Rc, c), (Rb, b), (Rg, g), (Rs, s) = (r.frame(n) for n in ('camera', 'battery', 'grip', 'screw'))
    card, batt = r.angle('camera/card'), Rc.T@(b-c)
    a, d = Rs.T@(Rc@HOLE+c-s), Rs.T@(g-s)                # both holes in the screw's frame; its shoulder is at 0, the shank below
    return dict(card_clicked=bool(card < .0005), battery_right=bool(abs(batt[2]-.0278) < .0010 and (Rc.T@Rb)[0, 0] > .99), door_shut=bool(abs(r.angle('camera/door')) < .7),
                fingers_in=bool(abs(d[2]-a[2]) < .0012 and np.hypot(*(a-d)[:2]) < .0012), screw_through=bool(np.hypot(*a[:2]) < .0012 and np.hypot(*d[:2]) < .0012 and -.0125 < d[2] < -.0070), stands=r.tilt('camera') < 3,
                released=r.released('screw', hands=('hand',), clearance=.010), still=max(r.speed('camera'), r.speed('screw')) < .01, card_mm=1e3*float(card), battery_mm=1e3*float(batt[2]-.0278))
