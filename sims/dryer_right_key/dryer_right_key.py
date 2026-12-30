"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-12-07/Thu_Dec__7_11%3A08%3A19_2023/recordings/MP4/28451778.mp4 | 0–3.483 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Press the arrow key at the right of the dial on the dryer's panel. Recording: DROID TRI+52ca9b6a+2023-12-07-11h-08m-19s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

The closed jaws come over the dryer, land on the slanted panel (4 s), slide 15 mm along it to the key (6 s) and press on it till 9.7 s, then go back.
Measured: the panel from 14 printed signs that both room cameras see (.1 to 4 mm apart): it leans by 20 degrees from upright; the closed finger tips, computed from the recorded joints, run along that plane within 3 mm.
The key from the wrist pictures: the ring's right arrow, 32 mm beside the dial's middle and 18 mm below it. Dryer's edges, salt, vinegar, shaker, shelf with both cameras, basket within 2 cm.
Not as in reality: the panel is a foil whose keys hardly move; here three keys (the arrows and "off") stand 1.6 mm out and go in by 1.4 mm against a spring of about 1 N (guess), the other signs are printed. The console's top slopes
down to the wall by 20 degrees. The basket's bottles are one piece with it and simplified, its two handles are left out; the room beside the machines is made up.
"""
from models.scenes.press_and_knife import press_scene, pressed_only

scene = press_scene('dryer_right_key', 'Press the arrow button just below and to the right of the dryer dial')


def success(r):
    d = pressed_only(r, 'right')
    return dict(d, let_go=d['let_go'])
