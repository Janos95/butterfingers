"""Source: https://huggingface.co/datasets/FraunhoferIPK/IndEgo/resolve/main/Mistake_Detection/Task_15/mp4_480/15_u01_r02_c_01_480.mp4 | 10–80 s | Licence: CC BY 4.0

IndEgo, Mistake_Detection Task 15, take 15_u01_r02_c_01, 10-80 s (Fraunhofer IPK, CC BY 4.0). A chain for two arms: a camera gets its lens and its quick release plate and is clamped on a tripod.
In the film: lens on the body and turned until it locks; the small plate held under the body, its screw started and turned by the ring on its head, the plate set straight; camera set on to the head of the tripod, lever closed.
In the lists of the same set people do the plate wrong (turned) or leave it loose in 26 of about 60 wrong takes of the tripod job and do not see it.
Sizes: body 120 x 67 x 53 and mount as on small system cameras (46.1 mm throat, turn of 60 degrees), thread 1/4-20, plate 52 x 42, all usual sizes; lens 70 x 77 from the picture, +-10 %.
Guessed: weights, the three uneven lugs with .14 mm of play at the radius and 1.5 degrees at their ends, lock pin 2.4 mm with about 1 N, 4 mm of thread in the camera, slopes of the plate (35 degrees), .4 to .5 mm of room on either side in the closed head.
Changed: a small tripod stands on the table instead of a tall one on the floor; two caps are set aside at the back of the bench, strap and lens hood are left out; the camera stands upright at the start; the plate's screw is not held by a clip, it lies in the plate and falls out when that is turned over.
Inferred from the video: dial legends, optical finish, tripod below the clamp, rack contents, distances to furniture and lights.
Hidden: lugs and pin under the lens (a lens 3 degrees before the lock looks finished); the arrow on the underside of the plate, which fits either way round and is covered by the head; the ring that must be folded or the plate does not go down."""
import numpy as np
from scipy.spatial.transform import Rotation

from engine.materials import loose

T = .0002
HIGH, THICK, FACE, AXIS, SKIN = .150, .0115, .017, .0335, .0025          # as in models/tripod_camera.py
HEAD, YAW = (.050, .100), 40.                                            # the tripod, where the lens looks to (from -y, against the clock)
BODY, PLATE, LENS = (-.110, -.150, 0.), (.115, -.190, 65.), (.245, -.040, 200.)
ROLL = Rotation.from_euler('x', 180, degrees=True)
turned = lambda a: (Rotation.from_euler('z', a, degrees=True)*ROLL).as_quat().tolist()
scene = dict(
    title='The camera stands on the tripod with the lens locked on it. The black plate is screwed tight and flat under the camera with its white arrow to the side of the lens, it sits all the way down in the head of the tripod with the lever turned over it, and both hands have let go',
    task='camera_on_tripod', hands=2, head=[0, -.62, .72], exposure=.9, metric_contacts=True,
    objects=[dict(name='camera', model='tripod_camera_body', at=[*BODY[:2], T], yaw=BODY[2], mass=.41, friction=.45, roll=.0005, thread_mu=.15,
                  joints=dict(pin=dict(mass=.002, stiffness=600., rest=-.0018, damping=.4, friction=.05, mu=.15))),
             dict(name='lens', model='camera_lens', at=[*LENS[:2], .0053], yaw=LENS[2], **{**loose('plastic', .32), 'friction': .5}),
             dict(name='plate', model='camera_plate', at=[*PLATE[:2], T], quat=turned(PLATE[2]), mass=.055, friction=.4, roll=.0005),
             dict(name='screw', model='camera_screw', at=[*PLATE[:2], .0067+T], quat=turned(PLATE[2]), mass=.014, friction=.25, roll=.0005,
                  joints=dict(ring=dict(mass=.004, friction=.004, damping=.0004, mu=.4))),
             dict(name='tripod', model='camera_tripod', at=[*HEAD, 0], yaw=YAW, friction=.3, joints=dict(lever=dict(mass=.04, friction=.05, damping=.01, mu=.3))),
             dict(name='table', model='camera_table', at=[0, 0, 0]),
             dict(name='room', model='camera_workshop', at=[0, 0, -.74])],
    views=[dict(eye=(.10, -.66, .55), target=(.03, .0, .10), fov=44), dict(eye=(.62, -.36, .45), target=(.03, .02, .10), fov=42)])


def angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2, -1, 1))))


def success(r):
    C, c = r.frame('camera')
    A, a = r.frame('lens')
    M = C @ np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])                 # the mount: z out of the camera, y to its top
    x, m = M.T @ (a-c-C @ [0, -FACE, AXIS]), M.T @ A
    up, off, turn = 1e3*x[2], 1e3*np.hypot(x[0], x[1]), np.degrees(np.arctan2(m[1, 0], m[0, 0]))
    P, p = r.frame('plate')
    y, q = C.T @ (p-c), C.T @ P
    S, s = r.frame('screw')
    z = C.T @ (s-c)
    under, twist = -1e3*y[2], float(np.degrees(np.arctan2(q[1, 0], q[0, 0])))
    H = Rotation.from_euler('z', YAW, degrees=True).as_matrix()
    w = H.T @ (p-[*HEAD, HIGH+THICK])
    lever = np.degrees(float(r.states[-1, r.index('tripod/lever'), 13]))
    parts = ('camera', 'lens', 'plate', 'screw')
    return dict(lens_on=bool(abs(up) < .6 and off < .6 and m[2, 2] > .9995), lens_locked=bool(abs(turn+60) < 1.6),
                plate_flat=bool(under < .25 and q[2, 2] > .9998 and np.hypot(y[0], y[1]) < .001), arrow_to_lens=bool(abs(twist) < 6), screw_tight=bool(-1e3*z[2] < 1e3*SKIN+.15),
                in_the_head=bool(abs(w[2]) < .0012 and abs(w[0]) < .0015 and abs(w[1]) < .012 and (H.T @ P)[2, 2] > .9994), lever_closed=bool(lever > 65),
                still=bool(max(r.speed(n) for n in parts) < .02), released=bool(min(r.distance(h, n) for h in ('hand', 'hand2') for n in parts) > .008),
                lens_up_mm=float(up), lens_off_mm=float(off), lens_turn_deg=float(turn), plate_gap_mm=float(under), plate_twist_deg=twist, screw_mm=float(-1e3*z[2]), head_x_mm=1e3*float(w[0]), head_y_mm=1e3*float(w[1]), head_z_mm=1e3*float(w[2]), lever_deg=float(lever))
