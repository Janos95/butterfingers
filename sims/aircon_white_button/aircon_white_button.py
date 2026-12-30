"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-17/Tue_Oct_17_15%3A36%3A46_2023/recordings/MP4/28451778.mp4 | 0–3.17 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Press the middle one of three white buttons of an air conditioner. Recording: DROID TRI+52ca9b6a+2023-10-17-15h-36m-46s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0), 14 s.

The shut jaws press the button from above and go back.
Measured: the unit's edges, panel and buttons by both outside cameras; the panel's height was then set 2 mm higher, within the error of the cameras, so that the recorded finger presses as deep as it did.
Guesses: a button goes in 1.6 mm (the picture shows only that it is flat), the way of the hose, the small table and the floor behind the unit, sofa and room out of the pictures.
"""
from models.scenes.air_conditioner import aircon_scene, cap_pressed

scene = aircon_scene('aircon_white_button', 'Press the middle one of the three white buttons between the red button and the display of the air conditioner')


def success(r):
    return cap_pressed(r, 'white')
