"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-12-04/Mon_Dec__4_11%3A51%3A05_2023/recordings/MP4/20252535.mp4 | 0–3.32 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Press the left one of two round buttons on a coffee machine. Recording: DROID TRI+52ca9b6a+2023-12-04-11h-51m-05s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0), 14 s.

The shut jaws press the "1-4" button of the row knob, button, button, knob, and go back.
Measured: panel, buttons and knobs by both outside cameras (rays 3 to 5 mm apart), counter, plate and bowls likewise.
Not as in reality: the machine, plate and bowls are fixed (the machine slid 2 cm in the recording before).
Guesses: how far a button goes in and what force it takes, the back of the machine, the room behind the arm.
"""
from models.scenes.air_conditioner import button_in, coffee_scene

AT = .6284, .1259                                        # the middle of the machine's panel
WHAT = 'Press the {} of the two round buttons between the black knobs of the coffee machine'
scene = coffee_scene('coffee_left_button', WHAT.format('left one'), AT)
success = button_in('left_button')
