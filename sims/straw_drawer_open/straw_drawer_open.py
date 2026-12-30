"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-05-31/Wed_May_31_10%3A14%3A51_2023/recordings/MP4/23404442.mp4 | 0–3.767 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pull the slightly open white drawer all the way out by its handle.
Recording: DROID IRIS+ef107c48+2023-05-31-10h-14m-51s (a person teleoperates a Franka, CC-BY 4.0).
White kitchen under a dark counter; one drawer with paper straws stands 5 cm open.
The jaws close round its steel bar (11 to 12 s), pull it out by another 21 cm and let go at 14.3 s.
Measured: fronts, bars and counter in both room cameras; the drawer's way from the hand while it holds the bar (258 mm open at the end, 272 in the replay).
The bar lies 3.5 mm higher and the front 3 mm nearer than the
clicks had it, within their error: in a map of 37 places the recorded hand passed at 29 of the first height and at all 37 here.
Guesses: weight of the drawer (3.2 kg with the straws, one solid piece with it), its bearings, what is behind the other fronts.
The Franka holds the bar from both sides for the whole way in the demonstration.
Rule: the drawer is more than 20 cm open and at rest; it was open by no more than 6 cm at the start.
"""
from models.scenes.cupboard_and_kettle import AJAR, straw_scene

scene = straw_scene('straw_drawer_open', 'Pull the slightly open white drawer all the way out by its handle')


def success(r):
    q = r.angle('kitchen/drawer_3')
    return dict(open=q > .200, still=abs(q-r.angle('kitchen/drawer_3', -min(30, len(r.states)))) < .01, was_ajar=r.angle('kitchen/drawer_3', 0) < AJAR+.01, open_mm=1e3*q)
