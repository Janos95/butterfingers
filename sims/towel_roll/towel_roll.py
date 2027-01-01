"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0007/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=3297.58,3323.58 | 3297.58–3323.58 s | Licence: CC BY 4.0

Simple World Lab, HiFi-UMI-2K, episode 168. The square spans about half
the round tabletop. Assume a 36 cm hand towel and the stock cotton terry.
The small plate, saucer and bowl approximate the dishes around the cloth.
Their positions, masses and materials are estimates. The recording shows
two hands rolling the near edge away, leaving a strip about a fifth of the
original depth. The Franka motion is reconstructed from estimated fingertip poses.
"""
import numpy as np

from engine.materials import loose
from engine.sheet_mesh import grid

# Resolve the curling direction at 18 mm and sample across the width at 45 mm.
vertices, faces = grid((.144, .36), .018)
vertices[:, 0] *= 2.5

scene = dict(
    title='Roll the red towel from the near edge to the far edge into one long, compact roll. Leave it rolled up on the table and let go.',
    task='hifi_towel_roll_0007_168', hands=2, exposure=.32, physics=dict(substeps=3, searches=3),
    objects=[dict(name='table', model='round_table', at=[.055,.045,0]),
             dict(name='plate', model='small_white_plate', at=[.285,.102,.0001], **loose('glaze',.18)),
             dict(name='saucer', model='white_saucer', at=[.269,-.105,.0001], **loose('glaze',.12)),
             dict(name='bowl', model='towel_bowl', at=[.16,.318,.0001], **loose('plastic',.084)),
             dict(name='room', model='room', at=[0,0,0])],
    sheets=[dict(name='towel', stuff='terry', net=(vertices, faces),
                 at=(0,0,.00295), colour=(.56,.055,.105))],
    views=[dict(eye=(.17,-.48,.73), target=(0,0,0), fov=48), dict(wrist=1)])


def success(r):
    c = r.sheet('towel')
    p = c.p.reshape(9, 21, 3)
    axis = p[-1].mean(0)-p[0].mean(0)
    length = np.linalg.norm(axis[:2])
    # Count signed turns of the tangent in each cross-section. Alternating
    # folds cancel, even if they have the same footprint as a roll.
    normal = np.array([-axis[1], axis[0]])/max(length, 1e-9)
    q = p[:, :, :2] @ normal + 1j*p[:, :, 2]
    tangent = np.diff(q, axis=1)
    turns = np.angle(tangent[:, 1:]*tangent[:, :-1].conj()).sum(1)/(2*np.pi)
    return dict(median_turns=np.median(turns), width_mm=np.ptp(q.real)*1000,
                wound=np.mean(turns > 1.4) > .80, long=length > .30,
                compact=np.ptp(q.real) < .105 and np.ptp(q.imag) < .09,
                down=c.touches('table'), released=c.let_go(), still=c.still() < .006)


# Time (seconds), Y, Z of the fingertips during the first forward strokes.
STROKES = [
    (0,-200,42), (.16,-195,9.5), (.23,-195,9.5), (.43,-155,9.5),
    (.51,-146,24), (.60,-137,27), (.70,-122,19), (.81,-105,18),
    (.97,-150,34), (1.1,-151,12), (1.21,-129,17), (1.32,-108,27),
    (1.46,-78,25), (1.66,-40,24), (1.8,-65,53), (2,-124,45),
    (2.15,-120,30), (2.26,-105,24), (2.41,-86,22), (2.57,-72,19),
    (2.72,-58,19), (2.94,-80,45), (3.12,-110,25), (3.25,-89,23),
    (3.4,-67,23), (3.55,-41,22), (3.8,-12,27), (4,-30,70),
]

# The remaining tuples add jaw gap, pitch, optional yaw, X and Y offset.
CURL = [
    (0, -61, 89, 72, 0),
    (0.3, -70, 12, 78, 0),
    (0.42, -70, 12, 78, 0),
    (0.67, -64, 12, 9, 0),
    (0.76, -64, 16, 6, 0),
    (1.12, -55, 83, 6, -12),
    (1.54, 0, 95, 6, -38),
    (1.95, 52, 56, 6, -57),
    (2.24, 70, 32, 9, -58),
    (2.53, 86, 45, 31, -42),
    (3.06, 46, 92, 66, 0),
    (3.72, 46, 92, 66, 0),
]

TURN = [
    (0, 6, 90, 6, -40),
    (0.26, 39, 62, 6, -47),
    (0.5, 58, 36, 6, -41),
    (0.68, 63, 31, 9, -38),
    (0.88, 68, 35, 39, -30),
    (1.28, 51, 100, 64, 0),
    (1.51, 51, 100, 64, 0),
]

WITHDRAW = [
    (0, 60, 34, 9, -38, -90, 110),
    (0.18, 55, 32, 24, -38, -90, 142),
    (0.38, 50, 32, 24, -35, -90, 189),
    (0.54, 51, 51, 23, -32, -90, 220),
    (0.67, 51, 54, 23, -32, -90, 252),
    (0.95, 50, 98, 45, -24, -90, 240),
    (1.38, 72, 105, 55, 0, -90, 110),
    (1.62, 72, 105, 55, 0, -90, 110),
]

DRAPE = [
    (0, 72, 105, 55, 0, -90, 110, 0),
    (0.41, 192, 64, 71, 0, -90, 112, -5),
    (0.64, 192, 9.35, 71, 0, -90, 112, -5),
    (0.71, 192, 9.35, 71, 0, -90, 112, -5),
    (0.96, 177, 9.549999999999999, 2, 0, -90, 112, -5),
    (1.06, 177, 15, 2, 0, -90, 112, -5),
    (1.3399999999999999, 174, 87, 2, 14, -90, 112, -5),
    (1.7799999999999998, 97, 109, 3, 37, -90, 112, -5),
    (2.21, 27, 66, 4, 45, -90, 112, -5),
    (2.49, 12, 31, 4, 40, -90, 112, -5),
    (2.7, 14, 39, 38, 28, -90, 112, -5),
    (3.06, 52, 105, 61, 0, -90, 112, -5),
    (3.4899999999999998, 52, 105, 61, 0, -90, 112, -5),
]


def segment(keys, soft=.06):
    from scipy.spatial.transform import Rotation
    from tools.run import path

    def hand(sign):
        poses = []
        for t, y, z, width, pitch, *extra in keys:
            yaw, x, dy = extra + [-90, 110, 0][len(extra):]
            rotation = (Rotation.from_euler('x', pitch, degrees=True).as_matrix()
                        @ Rotation.from_euler('z', yaw, degrees=True).as_matrix())
            poses.append((t, (sign*x/1000, (y+sign*dy)/1000, z/1000), rotation, width/1000))
        return path(poses, soft=soft)
    return np.concatenate([hand(1), hand(-1)], axis=1)


def approach():
    # Slow the wrist turn and preserve the original single-precision approach.
    keys = [(t, y, z, 78, 0, 0) for t, y, z in STROKES]
    keys.extend([(4.18, -62, 90, 72, 0), (4.5, -68, 50, 68, 0)])
    goals = segment(keys, soft=.05)
    clock = np.interp(np.arange(len(goals)), [0, 400, 450], [0, 400, 570])
    samples = [np.interp(np.arange(500), clock, column)
               for column in goals.reshape(len(goals), 16).T]
    out = np.stack(samples, axis=1).reshape(-1, 2, 8)
    out[:, :, 3:7] /= np.linalg.norm(out[:, :, 3:7], axis=-1, keepdims=True)
    return out.astype(np.float32)


def drape(positive_x=85, positive_y=0, negative_y=0, narrow=0,
          pickup_z=.85, pickup_pitch=.55, pickup_yaw=0):
    """The hand at positive X passes closest to the bowl."""
    def hand(j):
        keys = []
        for i, row in enumerate(DRAPE):
            t, y, z, width, pitch, yaw, x, offset = row
            if j == 0 and i in (1, 2, 3):
                y -= narrow / 2
                width -= narrow
            if 1 <= i <= 5:
                if j == 0:
                    x = positive_x
                    y += positive_y
                    yaw += pickup_yaw
                    if i in (2, 3, 4):
                        z += pickup_z
                        pitch += pickup_pitch
                else:
                    y += negative_y
            keys.append((t, y, z, width, pitch, yaw, x, offset))
        return segment(keys)[:340, j]
    return np.stack([hand(0), hand(1)], axis=1)


def squeeze(x=38, y=65, gap=59, z=15, pitch=13, width=78):
    """The hands straddle the roll, with splayed fingers and wrists angled out."""
    def hand(j):
        sign = 1 - 2*j

        def point(t, reach, distance, height, angle=0):
            return (t, y - sign*distance, height, width, sign*angle, 0, reach)

        keys = [
            (0, 52, 105, 61, 0, -90, 112, -5),
            point(.58, 110, 115, 111), point(1.27, 67, 119, 110),
            point(1.64, x, 115, 70), point(1.96, x, 113, z, pitch),
            point(2.06, x, 110, z, pitch), point(2.38, x, 59, z, pitch),
            point(2.56, x, gap/2, z, pitch), point(2.76, x, gap/2, z, pitch),
            point(2.99, x, gap/2 + 33, 24, pitch),
            point(3.33, 75, 110, 93), point(4.07, 100, 110, 97),
        ]
        return segment(keys)[:, j]
    return np.stack([hand(0), hand(1)], axis=1)


def withdraw(start_z=33, positive_release=55, negative_release=55):
    """Set the initial negative-X hand height and the fore-aft release positions."""
    def hand(j):
        keys = list(WITHDRAW)
        if j == 1:
            keys[0] = (*keys[0][:2], start_z, *keys[0][3:])
        y = positive_release if j == 0 else negative_release
        keys[1] = (keys[1][0], y, *keys[1][2:])
        return segment(keys)[:160, j]
    return np.stack([hand(0), hand(1)], axis=1)


def settle(press_y=8, press_z=36, press_x=128):
    """The negative-X hand presses the outer corner of the far hem flat."""
    return segment([
        (0, 175, 97, 78, 0, 0, 100),
        (.57, press_y, 86, 78, 0, 0, press_x),
        (.84, press_y, press_z, 78, 0, 0, press_x),
        (.97, press_y, press_z, 78, 0, 0, press_x),
        (1.24, press_y, 95, 78, 0, 0, press_x),
        (1.98, press_y, 95, 78, 0, 0, press_x),
    ])


def demo(pickup=None, compression=None, exit_motion=None, finish=None):
    main = np.concatenate([
        approach(), segment(CURL, soft=.07)[:160], segment(TURN)[:60],
        withdraw(**(exit_motion or {})), drape(**(pickup or {})), squeeze(**(compression or {})),
    ])
    end = settle(**(finish or {}))
    end[:, 0] = main[-1, 0]
    return np.concatenate([main, end])
