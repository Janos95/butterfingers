"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-27/Mon_Nov_27_10%3A39%3A12_2023/recordings/MP4/20252535.mp4 | 0–4.05 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the silver lid on the glass jar. Recording: DROID TRI+52ca9b6a+2023-11-27-10h-39m-12s
(a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

The arm takes the recorded joint angles (leveled with counter slope -0.018, -0.032 from wall tile grout lines and box top corners;
the four top corners of the wooden box lie within 1.0 mm of z = 0.0795 and a 440 mm horizontal wall grout line lies within 0.5 mm).
The gripper descends onto the shiny steel lid resting on an open square wooden box, pinches its 42 mm central knob at 6.6 s (measured jaw width 41.8 mm),
lifts and tilts it over to the slanted-mouth glass coffee-bean jar (mouth tilted 41.7 deg from vertical), seats the lid onto the jar mouth at 13.7 s,
and opens and lifts clear by 15.8 s.

Measurements: candidate room cameras are pre-fitted (cal 0.94, 0.93). Sink corner (0.1 mm), spoon bowl (2.4 mm), wooden box corners (0.6-3.8 mm),
lid knob start/end (1.5 mm), and jar mouth rim points (0.6-2.2 mm) were triangulated in both room cameras; the jar mouth center and tilt were
cross-checked against rigid transport of the gripper pads from grip (frame 95) to release (frame 200) and overlaid on both room views.
Guesses: underside gasket plug depth (12 mm), jar interior cavity depth, masses (lid 0.13 kg, filled glass jar 1.4 kg, wooden box 0.25 kg),
background props (paper towel roll, wooden coffee rack, foam tray, clear bin), lower cabinets and floor. Not there: loose coffee beans on the napkin and in the foam tray.
"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, base, views
from engine.materials import MU

# Counter local frame in leveled world (origin on wall line at COUNTER_Z, +x into wall, +y right->left along counter)
COUNTER_Z = -.0065
YAW = -29.50
O = np.array([.7502, -.4245, COUNTER_Z])
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(x, y, z=0.):
    """Place in counter frame: x into wall (wall at +0.065, front edge at -0.575), y right->left along counter, z above countertop."""
    return [float(O[0]+c*x-s*y), float(O[1]+s*x+c*y), float(COUNTER_Z+z)]


# Measured start pose of lid (on wooden box rim at z = 0.0860 above counter) and jar mouth pose
LID_XY = .7600, .2175                                    # world xy under gripper pads at frame 95
BOX_C = -.311, .571                                      # counter xy of 126x126x86 mm wooden box
JAR_XY = .7800, .0040                                    # world xy directly below slanted jar mouth center
JAR_YAW = -12.1                                          # jar -x (mouth) points along azimuth 167.9 deg ([-0.650, +0.140, +0.747])
JAR_TILT = 41.7
MOUTH_Z = COUNTER_Z+.1685                                # world z of slanted jar mouth seating center (.1620)
MOUTH_N = np.array([-np.sin(np.radians(JAR_TILT))*np.cos(np.radians(JAR_YAW)),
                    -np.sin(np.radians(JAR_TILT))*np.sin(np.radians(JAR_YAW)),
                    np.cos(np.radians(JAR_TILT))])

R_BASE, _ = base('jar_lid_on')

scene = dict(
    title='Put the silver lid on the glass jar',
    task='jar_lid_on',
    exposure=.4,
    arm=arm(grip=.042),
    objects=[
        dict(name='counter', model='candy_kitchen_counter', at=at(0, 0), yaw=YAW),
        dict(name='clutter', model='jar_lid_clutter', at=at(0, 0), yaw=YAW),
        dict(name='wood_box', model='open_wood_box', at=[LID_XY[0], LID_XY[1], COUNTER_Z+.0002], yaw=YAW, mass=.25, friction=MU['wood']),
        dict(name='jar', model='penny_candy_jar', at=[JAR_XY[0], JAR_XY[1], COUNTER_Z+.0002], yaw=JAR_YAW, mass=1.40, friction=MU['glass']),
        dict(name='lid', model='steel_jar_lid', at=[LID_XY[0], LID_XY[1], COUNTER_Z+.0864], mass=.13, friction=MU['metal']),
        dict(name='spoon', model='big_spoon', at=at(-.48, .22, .0016), yaw=YAW+42, mass=.045, friction=MU['metal']),
        dict(name='stand', model='robot_stand', at=[0, 0, 0], quat=mat_quat(R_BASE).tolist()),
    ],
    views=views('jar_lid_on'),
)


def success(r):
    # Jar mouth center and normal in the jar's current frame (in case the jar shifted slightly)
    Rj, pj = r.frame('jar')
    mouth = pj+Rj @ np.array([0., 0., .1685])
    n_jar = Rj @ np.array([-np.sin(np.radians(JAR_TILT)), 0., np.cos(np.radians(JAR_TILT))])
    Rl, pl = r.frame('lid')
    n_lid = Rl[:, 2]
    d = pl-mouth
    axial = float(np.dot(d, n_jar))
    radial = float(np.linalg.norm(d-axial*n_jar))
    ang_deg = float(np.degrees(np.arccos(np.clip(np.dot(n_lid, n_jar), -1., 1.))))
    hand_p = r.frame('hand')[1]
    lid_pts = r.points('lid')
    jt = r.track('jar')
    return dict(
        put_down=r.falls('lid') < 1.,
        on_jar=radial < .020 and -.008 < axial < .018 and ang_deg < 15.,
        jar_stays=np.linalg.norm(jt[-1]-jt[0]) < .06 and r.tilt('jar') < 30,
        still=r.speed('lid') < .03 and r.speed('jar') < .02,
        hand_clear=np.linalg.norm(lid_pts-hand_p, axis=1).min() > .03,
        lid_radial_mm=round(1e3*radial, 1),
        lid_axial_mm=round(1e3*axial, 1),
        lid_ang_deg=round(ang_deg, 1),
    )

# things.py: steel_jar_lid | silver jar lid | kitchen | handle
# things.py: penny_candy_jar | glass jar | kitchen | body
# things.py: open_wood_box | wooden box | kitchen | rim
