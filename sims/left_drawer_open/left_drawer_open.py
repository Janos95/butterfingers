"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-10-19/Thu_Oct_19_00%3A55%3A42_2023/recordings/MP4/25455306.mp4 | 0–3.45 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pull the kitchen drawer next to the dishwasher open. Recording: DROID PennPAL+c5f808b7+2023-10-19-00h-55m-42s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. The drawer stands 8.5 cm open; the open hand comes down, one finger goes into it behind its front and pulls it 32 cm out, then leaves upwards; nothing is gripped.
Both room cameras were fitted anew to the arm's outline. The kitchen is plates_kitchen, the same real one, measured on 24 October 2023; its place was fitted to all clicks in both cameras (within 5 pixels). An earlier fit used
sink_basket_kitchen, whose counter stands out 24 mm in front of the drawers: at the counter's edge that is 5 pixels off in both cameras, with 3 mm it is 1.6, and the drawer sat 9 mm too high. The drawer runs on ball bearings of
engine.materials. Guesses: its weight, the drawer's depth, the oven, the cabinets behind, all of the room. In the replay the drawer rolls on to 43 cm, in the video it stops at 40. The cooktop's and the towels' clutter, the wire rack
and the cables are left out.
The Franka's path is ours, not the recorded one, which only hooked: it closes on the handle of the drawer (fitting the path again would overwrite it).
"""
from models.scenes.robot_views import arm, views
from engine.materials import loose, slide

TOP, YAW = .0995, 16.8                                   # the counter's upper side and the direction of the wall, seen from the arm
scene = dict(
    title='Pull the open kitchen drawer all the way out', task='left_drawer_open', arm=arm(),
    objects=[
        dict(name='kitchen', model='plates_kitchen', at=[-.025, -.025, TOP], yaw=YAW, joints={'drawer': dict(slide(3., 'bearing'), q0=.085)}),
        dict(name='clutter', model='clutter', at=[-.0078, -.002, TOP], yaw=14.5),
        dict(name='can', model='red_can', at=[.7467, .1186, TOP+.0003], yaw=150, **loose('metal', .37)),
        dict(name='mug', model='white_mug', at=[.7995, .3041, TOP+.0003], **loose('metal', .30)),
        dict(name='basket', model='red_basket', at=[.8981, .0619, TOP+.0003], yaw=106.5, **loose('paper', .25)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('left_drawer_open'), real={'kitchen/drawer': .317},
)


def success(r):
    q = r.angle('kitchen/drawer')
    return dict(open=q > .40, still=r.speed('kitchen/drawer', last=.3) < .03, others_stand=all(r.tilt(n) < 30 for n in ('can', 'mug', 'basket')), open_cm=100*q)
