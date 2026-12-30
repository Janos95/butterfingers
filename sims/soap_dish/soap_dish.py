"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0121/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=17110.360,17124.440 | 17110.360–17124.440 s | Licence: CC BY 4.0

Put the soap into the soap dish. Recording: hifi_put_the_soap_into_the_soap_dish.

The left hand holds a lilac soap by its waist when the recording starts and lays it into a pink tray beside the tap of a laundry sink.
Seen from the wrist the soap does not move in the jaws, so its place in the hand is measured there: middle between the pads, long side level
when the hand is lowest. The soap's width lies between the gap while held (42.3 mm) and the gap at the release (43.0 mm). Sink, tray and
tap were measured by following fixed points in the wrist video; the tray stands 4 mm nearer than that, clear of the glove's lower finger.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from tools.run import SIMS

SEAT, WAIST = 7.6, .0426                                 # when the soap is lowest, and its width between the jaws
g = np.load(SIMS/'soap_dish/soap_dish.npz')['source_goals'][:, 0]
hand = lambda t: (quat_mat(g[round(100*t), 3:7]), g[round(100*t), :3].astype(float))
(R, p), (R0, p0) = hand(SEAT), hand(0)
along = np.cross([0, 0, 1], R[:, 0])
along /= np.linalg.norm(along)
B = np.column_stack([R[:, 0], along, np.cross(R[:, 0], along)])      # soap: x across the jaws, y its long side, z its top
H = R0 @ R.T @ B
middle = p0+R0 @ R.T @ (-.003*along)                     # the jaws hold it 3 mm in front of its middle
SINK, YAW = np.array([-.125, .262]), 18.
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
at = lambda x, y, z=0.: [SINK[0]+c*x-s*y, SINK[1]+s*x+c*y, z]        # from the sink's own frame
from_hand = lambda deg, r, z=-.74: [-.12+r*np.cos(np.radians(deg)), -.13+r*np.sin(np.radians(deg)), z]

scene = dict(
    title='Put the soap into the soap dish', task='hifi_put_the_soap_into_the_soap_dish', exposure=1.3, holding=WAIST,
    objects=[
        dict(name='soap', model='soap_bar', at=(middle-H[:, 2]*.014).tolist(), quat=mat_quat(H).tolist(), mass=.10, friction=.5),
        dict(name='tray', model='soap_tray', at=at(-.006, .114, .0002), yaw=YAW+90, mass=.06, friction=.5),
        dict(name='sink', model=('laundry_sink', dict(left=.060, shelf=.030, legs=.53)), at=at(0, 0), yaw=YAW),
        dict(name='tote_a', model='tote', at=from_hand(157, .95), yaw=60),
        dict(name='tote_b', model='tote', at=from_hand(107, 1.30), yaw=20),
        dict(name='pillar', model='column', at=from_hand(133, 1.25)),
        dict(name='chair', model=('padded_chair', dict(rgb=(.62, .63, .64))), at=from_hand(82, 1.62), yaw=150),
        dict(name='desk', model='white_desk', at=[*from_hand(55, 2.3)[:2], 0], yaw=20),
        dict(name='room', model=('glazed_hall', dict(balcony='back')), at=[0, 0, 0], yaw=18),
    ],
    views=[dict(eye=(.30, .02, .36), target=(-.12, .36, .02), fov=50), dict(eye=(-.52, .16, .40), target=(-.12, .36, .02), fov=50)],
)


def success(r):
    b, t = r.points('soap'), r.points('tray')
    x, y = np.array([c, s]), np.array([-s, c])
    inside = min(min((t[:, :2] @ u).max()-(b[:, :2] @ u).max(), (b[:, :2] @ u).min()-(t[:, :2] @ u).min()) for u in (x, y))
    return dict(tray_stays=np.linalg.norm(r.track('tray')[-1]-r.track('tray')[0]) < .10,
                in_tray=inside > .001 and t[:, 2].min() < b[:, 2].min() < t[:, 2].min()+.012, tray_flat=r.tilt('tray') < 2, still=r.speed('soap') < .02, released=r.distance('hand', 'soap') > .16,
                inside_mm=1e3*inside, low_mm=1e3*b[:, 2].min())
