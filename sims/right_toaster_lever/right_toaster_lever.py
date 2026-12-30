"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-11-30/Thu_Nov_30_16%3A16%3A02_2023/recordings/MP4/23804457.mp4 | 0–4.083 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Push the right one of a toaster's two levers down. Recording: DROID WEIRD+5a211037+2023-11-30-16h-16m-02s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).
Toaster and kitchen were measured for grinder_in_rack, recorded two minutes later. The lever goes 64 mm down in the recording (66 at most here); the slits are 31 mm apart.
Camera 28834630 shows the left lever already latched and the right one
returning after release. Friction holds the left carriage. The right has
a preloaded return spring (estimated 24 N/m, 30 mm preload). The replay
reaches about 60 mm of travel. After pressing, the Franka lifts
its wider palm clear of the shaker box as it withdraws.
"""
import numpy as np

from models.scenes.toaster import toaster_scene

scene = toaster_scene('right_toaster_lever',
                      'Push the raised toaster lever all the way down, then let it spring back up. Leave the other lever down.')


def success(r):
    right, left = [1000 * r.states[:, r.index('toaster/'+side), 13] for side in ('right', 'left')]
    return dict(pressed=right.max() > 56, returned=right[-1] < 3,
                still=np.ptp(right[-30:]) < 1, left_stays_down=left.min() > 56,
                released=r.released('toaster/right', clearance=.03),
                others_stand=all(r.tilt(n) < 15 for n in ('tumbler', 'cup')),
                down_mm=right.max(), final_mm=right[-1])
