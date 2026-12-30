"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/REAL/success/2023-05-19/Fri_May_19_12%3A10%3A53_2023/recordings/MP4/20540549.mp4 | 0–5.2 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the small steel lid lying on the tray onto the open steel pot. Recording: DROID REAL+de601749+2023-05-19-12h-10m-53s (a person teleoperates a Franka, CC-BY 4.0).

White tray with toy cookware on a round table. The jaws take the lid by its knob (18 mm, 13.3 s), carry it over to the open pot and let go as it sits in the lip (20.5 s); beside the pot stands a pan that has its lid on.
Measured: rims of lid, pot, pan and mug as circles in both room cameras (1 to 3 px), the lid also in the closed jaws and at the end; the knob sits 7 mm beside the middle of the pads, at the grip and at the release.
The lid starts where the jaws close on it: in the video the finger tips first drag it there, 15 mm over the tray, and with our straight jaws they do not touch it. The rest of the path is as recorded.
Lid and pot are those of knob_lid_on_pot (the same set of toys, another tray, table and day), its knob 1.8 mm higher.
Guesses: masses (lid 45 g, pot 110 g). Left out: knife and fork in the red mug, a measuring cup, a tomato, chairs and desk behind. Plate, white mug, towels and everything beside the tray are fixed.
Room camera 20540549 is only DOUBTFUL (.60) by `droid fix`; the drawn arm lies within 2 px in both pictures at the grip and at the release.
The recording ends as the jaws have opened: the hand is then led up by 6 cm (`then`).
The lid has 2.3 mm of room on each side in the lip (`clearance`, as in knob_lid_on_pot: same lid, same pot). With pot and lid off by 5 mm and 4 deg 16 of 32 pass; with the Franka 1 mm off 32 of 32, 3 mm off 28 (recorded hand 24).
Rule: as there: the lid's middle within 9 mm of the pot's, at the height of the lip, flat, let go and put down; it lay beside it; the pot stands and was moved less than 5 cm.
"""
from models.scenes.cupboard_and_kettle import tray_scene, toy_seated

scene = tray_scene('tray_lid_on_pot', 'Put the small steel lid lying on the tray onto the open steel pot')
success = toy_seated('lid', 'pot')
