"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-08-21/Mon_Aug_21_17%3A16%3A44_2023/recordings/MP4/25916956.mp4 | 0–5.22 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the glass lid by its knob, lift it off the small packet and put it down on the table beside it. Recording: DROID IPRL+2fe9715d+2023-08-21-17h-16m-44s (22 s; a person teleoperates a Franka, CC-BY 4.0).

A pot's lid with a tall steel band stands over a small packet and a sleeve of plastic cutlery on a long birch table. The jaws take its black knob (5.8 to 6.7 s, 54 mm), lift it over the packet, carry it in a bow 20 cm on
and let go 1 to 2 cm above the table (18.8 s). In the video the band catches the packet and shifts it 2 to 3 cm; the lid's edge ends beside it or just on it, here too.
Cameras: both room cameras fitted to the arm's outline (FINE .63 and .77). The table's height (-.040 m) is where a corner of the pink case, seen by both, meets within 1 mm; knob, cup, case, table edges from both, within 1 to 3 cm.
The wrist camera of this recording sits 3.5 cm off against the two room cameras (they agree with each other and with the grip): lid, packet and cutlery are measured from it and shifted by that.
Size: lid 204 mm, knob 54 mm wide, its top 83 mm above the table, all from the pictures. Fixed: boiler, mug, snack bag, paper towels. Guessed: weights (lid .38 kg), the glass dome's height, walls and stove behind the cameras; packet and cutlery are stiff
here, soft in reality. Not there: the second machine and the cables beside the arm."""
import numpy as np

from engine.success import settled
from models.scenes.slate_kitchen import BIRCH, birch_scene

scene = birch_scene('glass_lid_off_packet', 'Lift the glass lid off the small packet and put it down beside it')


def success(r):
    lid, pack = r.frame('lid')[1], r.frame('packet')[1]
    return dict(beside=np.hypot(*(lid-pack)[:2]) > .10, on_table=lid[2]-BIRCH < .016, put_down=r.falls('lid') < 1.3, flat=settled(r, 'lid'), still=r.speed('lid') < .01, released=np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min() > .03,
                cup_stands=r.tilt('cup') < 30, moved_mm=1e3*np.linalg.norm(lid[:2]-r.frame('lid', 0)[1][:2]), off_packet_mm=1e3*np.hypot(*(lid-pack)[:2]), tilt_deg=r.tilt('lid'), falls_m_s=r.falls('lid'))
