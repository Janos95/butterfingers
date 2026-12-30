"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0375/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=4329.440,4339.560 | 4329.440–4339.560 s | Licence: CC BY 4.0

Pick up the broom and lean it on the wall again. Recording: hifi3_pick_up_and_put_down_the_broom.

z = 0 is the floor here. The broom stands on its brush and leans on the wall. Its top, label, brush ends and hub were clicked in four slow wrist
frames; the pole's direction, its length and the floor (1.55 m, to 6 cm) follow from them, given that the pole runs between the pads when
they close (3.1 s). It leans 4 degrees more and 8 degrees further round than that fit, or the back of our gripper, which is less deep than the
glove, hits it. The jaws lift it 65 cm and lean it on the wall 15 cm further to the left, where they open (7.1 to 7.3 s).
"""
import numpy as np

FLOOR = .74                                                      # rooms and furniture have their floor at -.74
GRIP, AZIMUTH, LEAN, LENGTH, R = np.array([.2644, .3960, .5000]), 57., 23.0, .800, .0123      # a point of the pole, its direction, its top
WALL = -6.                                                       # direction of the wall
a, b, w = np.radians([AZIMUTH, LEAN, WALL])
pole = np.array([np.sin(b)*np.cos(a), np.sin(b)*np.sin(a), np.cos(b)])
foot = GRIP-pole*GRIP[2]/pole[2]
out = np.array([-np.sin(w), np.cos(w), 0])                       # into the wall
wall = float(out@(foot+LENGTH*pole)+R*np.sqrt(1-(out@pole)**2))

scene = dict(
    title='Lift the broom at least 5 cm off the floor and lean it on the wall again', task='hifi3_pick_up_and_put_down_the_broom', exposure=1.2,
    objects=[
        dict(name='broom', model=('wall_broom', dict(length=LENGTH, lean=LEAN, r=R-.0016)), at=[foot[0], foot[1], .0003], yaw=AZIMUTH-90, mass=.45, friction=.6),
        dict(name='cabinet', model=('cabinet', dict(size=(.80, .45, .90), rgb=(.09, .09, .10))), at=[-.95, .33, .001], yaw=WALL),
        dict(name='room', model=('storage_hall', dict(x0=-2.2, x1=.62, y0=-2.2, y1=round(wall+.0008, 4), floor='marble', right='glass')), at=[0, 0, FLOOR], yaw=WALL),
    ],
    views=[dict(eye=(-.75, -.75, 1.05), target=(.20, .35, .38), fov=52), dict(eye=(.40, -1.05, .80), target=(.18, .35, .38), fov=52)],
)


def success(r):
    p, z = r.points('broom'), r.track('broom')[:, 2]
    return dict(hand_clear=np.linalg.norm(r.points('broom')-r.frame('hand')[1], axis=1).min() > .05,
                lifted=z.max()-z[0] > .04, on_the_floor=abs(p[:, 2].min()) < .004, leaning=np.any((p[:, 2] > .70) & (abs(p @ out-wall) < .012)), put_down=r.falls('broom') < 1.3, still=r.speed('broom') < .02, released=r.distance('hand', 'broom') > .10)
