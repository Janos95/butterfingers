"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-11-29/Wed_Nov_29_21%3A00%3A11_2023/recordings/MP4/23804457.mp4 | 0–7.167 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open the second cabinet door from the left.
Recording: DROID WEIRD+d5edb57c+2023-11-29-21h-00m-11s (a person teleoperates a Franka, CC-BY 4.0).
Wall cupboards of cherry wood over a black counter with sink, toaster and a box of paper cups.
The jaws come from the side, close on the upright bar handle (16 mm) and swing the door open by about 104 degrees.
A recording 47 s later shuts this door; there the bar slips out of the jaws at 10.5 s and shut fingers push the door, so its sibling that opens it is built.
Measured: gaps between the doors, their lower edge, handles and the hinge's axis (hidden hinges, from the arc of the hand) in both room cameras; counter and what stands there as in models (wk_*), moved by some cm.
Room camera 28834630 is called WRONG (.33) by `droid fix` in this recording: the fit of 21h-00m-58s is used (same cameras, FINE .60 and .56); the drawn arm lies on the arm in four frames, rays meet within 1 to 3 mm.
In the replay of the recorded hand the door ends at 96 degrees (video 104), overlap 1.26 mm.
Guesses: mass of the door (4.3 kg), friction of its hinge; left out: films in the reflections, small things behind the sink.
Rule: the door stands open by 75 degrees or more and rests; it was shut at the start.
"""
from models.scenes.cupboard_and_kettle import cupboard_scene, door_open

scene = cupboard_scene('cup_door_second', 'Open the second cabinet door from the left at least 75 degrees', 'door_2')
success = door_open('door_2')
