"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-17/Tue_Oct_17_13%3A55%3A37_2023/recordings/MP4/29431508.mp4 | 0–3.13 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the raised lever of the kitchen tap between the jaws and swing it down over the spout. Recording: DROID TRI+52ca9b6a+2023-10-17-13h-55m-37s (13 s; a person teleoperates a Franka, CC-BY 4.0).

The white tiled kitchen with the double sink and the lever tap of kitchen_lever_shut (white_sink_room, steel_lever_tap), a week earlier, with other things round the sink. There a closed fist pushes the lever forward;
here the jaws come from above and behind (they begin far away, the lever is not in the first wrist picture), take the lever's flat end (7 to 9 s, 14 mm) and swing it down and to the side (9.7 to 10.5 s), let go at 10.9 s.
Cameras: both room cameras fitted to the arm's outline (FINE .82 and .76). Measured: kitchen frame from the tap's plate, wall, drains and front edge; tiles .095 m; the lever's tip and neck, open and shut, from both cameras.
They turn about one slanting axis (.62, .73, -.10 in the tap's frame, 27 degrees) within 5 mm of the tip's places and 6 mm of the hand's arc: the ball in such a tap lets the lever lean both ways, here it has only this one hinge.
At 27 degrees it meets its stop. Outline of tap and lever as in steel_lever_tap; seen here they fit within 1 cm.
Loose: bottle, soap, scrubber, sponge. Not there: the running water, the camera on its stand. Guessed: how stiff the lever is (materials.hinge 'stiff'), the room behind the cameras.
Outside camera chosen by hand (tools.view.keep): from the arm's side, where the lever stands before pale tiles; from the usual place it hid before the purple bottle."""
from models.scenes.slate_kitchen import sink_scene

scene = sink_scene('tap_lever_gripped_shut', 'Take hold of the raised lever of the tap and swing it down to shut the tap', real={'tap/lever': 28})


def success(r):
    q = r.angle('tap/lever')
    return dict(shut=q > 22, still=abs(q-r.angle('tap/lever', -min(30, len(r.states)))) < 1, turned_deg=q)
