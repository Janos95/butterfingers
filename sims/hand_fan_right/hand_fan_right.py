"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0001/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=291.440,304.920 | 291.440–304.920 s | Licence: CC BY 4.0

HiFi-UMI pick_up_and_put_down_the_small_desk_fan__0001_18, right hand. A white hand fan lies on its back on a small ash table; the hand takes it across the head (jaws 48 mm apart, 5.2 to 5.6 s),
lifts it high (38 cm), brings it down again and lets go at 10 s, about 5 cm further to the right as the person sees it (43 mm in the sim, 55 to 64 mm in the film, where the fan also turns a little).
The path is as recorded. Measured from the head and the wrist camera together: the table's height and edges, the places of fan, frame, cup and plant (within about 1 cm), the fan's size (head 74 mm across, 58 mm high, handle to 11 cm).
Guessed: the fan's weight (170 g), its back, the room behind the table beyond wall and floor, both chairs, the white cabinet."""
import numpy as np

from engine.materials import loose

MID, YAW = (.071, .410), 3.                                # the table


def on(u, v, z=0.):
    """A place seen from the middle of the table."""
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    return [float(MID[0]+c*u-s*v), float(MID[1]+s*u+c*v), z]


scene = dict(
    title='Lift the white hand fan and lay it flat about 5 cm farther toward the end of the table with the picture frame.', task='hifi4_pick_up_and_put_down_the_small_desk_fan__0001_18', exposure=1.6, work=[[.0525, .3340, .08], [.0960, .3510, .08], [.0090, .3510, .08]],
    objects=[
        dict(name='fan', model='hand_fan', at=[.0525, .3340, .0002], yaw=-2.5, **loose('plastic', .17)),
        dict(name='frame', model=('picture_frame', dict(size=(.110, .160), depth=.018, bar=.014, art='sprig')), at=[.242, .621, .0002], yaw=YAW, **loose('wood', .16)),
        dict(name='table', model='ash_table', at=on(0, 0), yaw=YAW),
        dict(name='cup', model='green_frosted_cup', at=[.022, .640, .0002], **loose('plastic', .06)),
        dict(name='plant', model=('potted_plant', dict(r=.030, height=.050, leaves=22, spread=.045)), at=[-.188, .620, .0002], **loose('glaze', .22)),
        dict(name='chair', model='office_chair', at=[-.62, .52, GROUND := -.74], yaw=60),
        dict(name='chair2', model='office_chair', at=[1.15, .35, GROUND], yaw=-70),
        dict(name='side', model=('block', dict(size=(.34, .34, .56), rgb=(.84, .85, .85))), at=[.62, .72, GROUND], yaw=YAW),
        dict(name='room', model=('work_hall', dict(floor='dark_boards', y1=.99)), at=[0, 0, 0], yaw=0),
    ],
    views=[dict(eye=(.06, -.42, .50), target=(.10, .42, .03), fov=52), dict(eye=(-.70, .10, .55), target=(.10, .42, .03), fov=52)],
)


def stays(r, name, far=.06):
    t = r.track(name)
    return bool(np.linalg.norm(t[-1]-t[0]) < far)


def success(r):
    t = r.track('fan')
    d = t[-1]-t[0]
    return dict(to_that_side=.03 < d[0] < .16, more_aside_than_forward=abs(d[1]) < min(.07, abs(d[0])), picked_up=t[:, 2].max()-t[0, 2] > .015, lies=r.tilt('fan') < 5 and abs(d[2]) < .006, put_down=r.falls('fan') < 1.3, still=r.speed('fan') < .03,
                others_stay=all(stays(r, n) for n in ('frame', 'cup', 'plant')), released=np.linalg.norm(r.points('fan')-r.frame('hand')[1], axis=1).min() > .04)
