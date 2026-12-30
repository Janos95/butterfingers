"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-12-13/Wed_Dec_13_15%3A32%3A56_2023/recordings/MP4/20252535.mp4 | 0–3.167 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the red baseball bat from the edge of the bed and lay it down between the film case and the remote control. Recording: DROID TRI+52ca9b6a+2023-12-13-15h-32m-56s (a person teleoperates a Franka, CC-BY 4.0).

The toy bat (53 cm) lies along the edge of a wide bed. The jaws take it by the barrel, 19 cm from its fat end (7.0 s), lift it, turn it by a quarter turn and lay it down further in, between a grey film case and
the remote control that lies on a folded shirt (12.6 s).
Measured: both ends and the neck of the bat, before and after, from both room cameras; pattern and turn of the cover, case, remote, shirt, hanger and pillow from a view from above that was made of the room pictures.
Different from the video: the bat is of foam and the jaws press it to 41 mm; ours is firm and 49 mm thick there
(ready --physics: DOUBTFUL, width 7.3-12.5 s: jaws 48.2 mm apart, recorded 40.3). The bed gives way under the bat; ours is a flat firm plane 2 mm under the jaws' lowest point.
Guesses: masses, the room behind the cameras; the print on the bat is a drawing of our own."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

BED = -.128

scene = dict(
    title='Lay the red baseball bat down on the bed between the remote control and the grey case with the white label', task='red_bat_across_bed', exposure=1.5,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0490, full=True, points=.005))),
    objects=[
        dict(name='bat', model='red_bat', at=[.4428, -.0091, BED+.0003], yaw=-68.8, **loose('plastic', .150)),
        dict(name='remote', model=('black_remote', dict(size=(.045, .222, .020))), at=[.7360, .1200, BED+.0147], yaw=-87., **loose('plastic', .120)),
        dict(name='case', model='grey_case', at=[.7820, .3900, BED+.0003], yaw=26., **loose('paper', .220)),
        dict(name='room', model=('grey_bedroom', dict(bed=BED)), at=[0, 0, 0]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('red_bat_across_bed'),
)


def success(r):
    p = r.points('bat')
    turn, at = r.frame('bat')
    fat, end = turn @ (0, 0, .033)+at, turn @ (.530, 0, .014)+at                   # the middle of both ends
    along = (end-fat)[:2]/np.linalg.norm((end-fat)[:2])
    side = lambda name: float(np.array([-along[1], along[0]]) @ (r.track(name)[-1][:2]-fat[:2]))      # > 0: left of the bat, looking from the fat end to the handle
    reach = lambda name: 0 < along @ (r.track(name)[-1][:2]-fat[:2]) < .53
    a, b = side('case'), side('remote')
    return dict(between=bool(a*b < 0 and max(abs(a), abs(b)) < .26 and reach('case') and reach('remote')), on_the_bed=bool(p[:, 2].min() > BED-.004 and p[:, 2].max() < BED+.075),
                put_down=r.falls('bat') < 1., others_stay=max(np.linalg.norm(r.track(n)[-1]-r.track(n)[0]) for n in ('case', 'remote')) < .06, still=r.speed('bat') < .03,
                released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03, case_mm=1e3*a, remote_mm=1e3*b)
