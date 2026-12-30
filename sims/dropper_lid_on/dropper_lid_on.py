"""Source: https://rh20t.github.io/ (dataset) | 0.1–37.3 s | Licence: CC BY-SA 4.0

Screw the black dropper lid, which lies crooked on its small glass jar, onto it.

Recording: RH20T (Fang and others), cfg1 episode 2519 (task 42, scene 4), .1 to 37.3 s; scenes 1 to 5 of RH20T are CC BY-SA 4.0. A Flexiv arm with a Dahuan AG-95 gripper did it: it straightens the lid (10 to 20 s), presses on it
with 8 to 12 N and turns it by 104 degrees (29 to 33 s), and lets go. World: the base of the recorded robot, x forward, top of the mat as in ring_in_pig.

What makes it hard: the lid must be lifted, straightened and set down level before its thread catches (.3 mm of play on each side); the jar stands loose, so it tips, shifts or turns along; the hand hides the edge of the lid from
the wrist camera; a turn of the hand is not enough, it has to grip again without tilting the lid; whether it sits tight shows only by its height.

Sizes: the grip on the lid from the gripper (22.0 mm), lid 53 and jar 49 mm wide from it in the outside pictures (+-2), heights from the same pictures at 45 degrees (+-5: jar 92, lid 47 over the rim). A glass pipette can be seen in the
jar. The threads cannot be seen: taken from the standard for such a jar, GPI 48-400 (neck 45.1, thread 47.5, 6 turns an inch), so it needs a turn and more from where it catches. The film ends after 104 degrees and does not show
whether the lid is tight; the text here asks for that. At the start the lid leans by 13 degrees in both; here it is where such a lid comes to rest when it is dropped on. Guesses: weights (jar 110 g, lid 28 g), friction, room.
Checked: doing nothing 0, random moves up to 2 cm and 15 degrees beside the path 0 of 32, the path 2.5 cm aside 0 of 8, 1 mm aside 8 of 8, 2 and 3 mm 6 of 8, 5 mm 2 of 8; with 15 rests of 10 s it passes; no contact lost.
STAND-IN: the black grip is stiff; on a dropper it is rubber. The outside camera stands closer than the real ones. The path is ours.
"""
import numpy as np

from engine.materials import loose

MAT, HIGH = -.0170, .092                                 # top of the mat in the recorded robot's frame (as in ring_in_pig); height of the jar's rim over it
JAR = (.477, .277)
LID = [.00403, -.00007, .00764, .00984, .11577, .00188, .99323]          # the lid at the start, seen from the jar: where it comes to rest when it is dropped on crooked, leaning by 13.3 degrees

scene = dict(
    title='The black lid lies crooked on the small glass jar. Screw it on until it sits tight all round. In the end the jar stands upright on the mat and nothing touches it', task='dropper_lid_on', start_over='path first', exposure=.4, clearance=.3,
    objects=[
        dict(name='lid', model='dropper_lid', at=[JAR[0]+LID[0], JAR[1]+LID[1], MAT+HIGH+LID[2]+.0001], quat=LID[3:], **loose('plastic', .028)),
        dict(name='jar', model='small_jar', at=[*JAR, MAT+HIGH+.0001], **loose('glass', .110)),
        dict(name='mat', model='wide_mat', at=[0, 0, MAT-.002]),
        dict(name='table', model='aluminium_table', at=[0, 0, MAT-.0021]),
        dict(name='room', model='piggy_room', at=[0, 0, MAT-.0021]),
    ],
    views=[dict(eye=(.86, .02, .30), target=(.477, .277, .045), fov=36)],
)


def success(r):
    R, t = r.frame('lid')
    J, _ = r.frame('jar')
    z, lean = 1e3*r.local(t, 'jar')[2], np.degrees(np.arccos(np.clip((J.T @ R)[2, 2], -1, 1)))
    return dict(lid_down=z < .4, lid_straight=lean < .8, jar_stands=r.tilt('jar') < 3, still=max(r.speed('lid'), r.speed('jar')) < .02, lid_over_seat_mm=z, lid_leans_deg=lean)
