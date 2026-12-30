"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-12-20/Wed_Dec_20_13%3A20%3A41_2023/recordings/MP4/27432424.mp4 | 0–3.75 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pull the dishwasher's upper rack out. Recording: DROID IPRL+edf28ef3+2023-12-20-13h-20m-41s (a person teleoperates a Franka, CC-BY 4.0).

Kitchen and rack of dish_rack_in, five minutes later. The open jaws come down before the rack's front bars at 5.5 s and push it 2 cm in, try again at 8 s, and at 10 s one finger is behind the bars; it pulls the rack
out from 10.8 to 12.9 s and lets it roll, comes back with it a little and leaves at 13.8 s.
Measured in both cameras: as in dish_rack_in; the rack starts .016 m out rolls to .406 m and ends at .359 m (nine pictures).
Guessed: weight (rack and boxes 4 kg), the roller friction ('runner'), the room behind the cameras.
Not as in the video: between 11.5 and 12.5 s the finger hangs up to 20 mm behind its way, pressed on the wires, so the rack is let go a little faster and rolls 4 cm
further out before it is pushed back; what lies in the rack is part of it, the clear boxes are pale and solid. Rule: more than 30 cm out and still.
Second recordings, same scene and rule: 13h-15m-07s, 13h-15m-56s and 13h-19m-46s pass (rack ends .36 to .39 m out) once the rack starts where their first picture shows it (.08, .08, .065 m out;
from .016 m the hand misses it and all three fail). 13h-21m-44s fails: 22 cm; its cameras or the cart moved, the scene was not measured again for it.
The Franka's path is ours, not the recorded one, which only hooked: it grips the front rail of the rack (fitting the path again would overwrite it).
"""
from models.scenes.dishwasher import scene as kitchen
from engine.materials import slide

scene = kitchen('dish_rack_out', 'Pull the upper rack out of the dishwasher, at least 30 cm', slide(4., 'runner', q0=.016), real={'dishwasher/rack': .390})


def success(r):
    q = r.angle('dishwasher/rack')
    return dict(pulled_out=q > .30, still=abs(q-r.angle('dishwasher/rack', -min(50, len(r.states)))) < .002, pulled_mm=1e3*(q-r.angle('dishwasher/rack', 0)))
