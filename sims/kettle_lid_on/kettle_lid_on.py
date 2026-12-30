"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-07-23/Sun_Jul_23_21%3A59%3A21_2023/recordings/MP4/22008760.mp4 | 0–4.233 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the lid onto the steel kettle. Recording: DROID AUTOLab+5d05c5aa+2023-07-23-21h-59m-21s (a person teleoperates a Franka, CC-BY 4.0).

Workshop table with a pepper, a spice jar and a box of crackers. The jaws take the lid by its round black knob (26 mm, 7 s), lift it, look for the kettle, press it down and pull the kettle 2 cm along with it (open at 16 s).
Measured: rims of lid and kettle, feet of the other things and the four screw holes of the table in both room cameras; the kettle's place also from the hand where it lets go (cameras 3 mm off against the arm there).
The kettle is moved 18 mm in the replay, 18 to 20 in the video. The lid sits in the mouth with a ring of 3.5 mm.
Guesses: masses (lid 70 g, kettle 260 g), depth of the ring, back side of the things; the lens of the wrist camera is that of another recording of July (picture about 25 px off). Left out: a blue glove, the shelves.
Room camera 22008760 is only DOUBTFUL (.65) by `droid fix`; the drawn scene lies on both pictures.
Weak: with the lid 5 mm and 4 degrees off at the start the recorded hand wins 22 of 32 (DOUBTFUL); wide starts do not work (0 of 10), usual starts only.
Rule: the lid lies level in the kettle's mouth, within 4 mm of its middle, let go and put down; it lay beside it at the start; the kettle stands and was moved less than 6 cm.
"""
from models.scenes.cupboard_and_kettle import KETTLE_SEAT, kettle_scene, seated

scene = kettle_scene('kettle_lid_on', 'Put the lid onto the steel kettle so that it sits level in the opening')
success = seated('lid', 'kettle', KETTLE_SEAT, .004)
