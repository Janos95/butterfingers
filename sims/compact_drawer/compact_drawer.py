"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0019/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=8954.360,8966.400 | 8954.360–8966.400 s | Licence: CC BY 4.0

Put the cosmetics in the small drawer on the dresser, right hand. Recording: hifi3_put_the_cosmetics_in_the_small_drawer_on_the_dresser.

Test only: held-out recording. The cosmetic is a small compact with a pink heart on the left end of the dresser's tier; the jaws take it at 4.7 s,
carry it half a metre to the right and let go at 8.7 s in the open small drawer. The carved roses, the tier's edge, the drawer and its knob were
located in the wrist video: the two small drawers are 55 cm apart and 13 cm wide inside. The compact's clear rim is a pale solid here.
"""
import numpy as np

YAW, FACE, H = 2.8, (.4960, .1930), .8718                 # the right small drawer's closed face; height of the tier
SPREAD, BAY, DEEP = .2745, .080, .159


def at(x, y, z=0.):
    """A place given in the frame of that drawer's closed face, heights above the tier."""
    a = np.radians(YAW)
    return [FACE[0]+x*np.cos(a)-y*np.sin(a), FACE[1]+x*np.sin(a)+y*np.cos(a), z]


scene = dict(
    title='Put the round compact with the pink heart in the open small drawer on the dresser', task='hifi3_put_the_cosmetics_in_the_small_drawer_on_the_dresser', exposure=1.1,
    objects=[
        dict(name='compact', model='heart_compact', at=[-.004, .195, .0001], yaw=38, mass=.030, friction=.6),
        dict(name='dresser', model=('rococo_dresser', dict(spread=SPREAD, half=.470, bay=BAY, deep=DEEP, wave=.025, oval=1.55)), at=at(0, 0, -H), yaw=YAW,
             joints={'drawer': dict(mass=.35, damping=3, friction=1.5, mu=.5, q0=.104), 'left_drawer': dict(mass=.35, damping=3, friction=.8, mu=.6)}),
        dict(name='puff', model='velvet_puff', at=[.450, .233, .0003], yaw=20),
        dict(name='egg', model='beauty_egg', at=[.315, .270, .0003]),
        dict(name='flowers', model='flower_column', at=[.80, .33, -H]),
        dict(name='chair', model='office_chair', at=[-.62, .02, -H], yaw=70),
        dict(name='room', model=('storage_hall', dict(x0=-1.9, x1=3.2, y0=-3.0, y1=.52, floor='epoxy')), at=[0, 0, .74-H], yaw=YAW),
    ],
    views=[dict(eye=(.30, -.45, .50), target=(.24, .18, .0), fov=60), dict(eye=(.62, -.14, .34), target=(.46, .14, -.04), fov=50)],
)


def success(r):
    p, C = r.points('compact', 'dresser/drawer'), H-.0958  # the drawer's body frame is that of the dresser; height of its floor
    return dict(in_drawer=p[:, 0].min() > -BAY+.013 and p[:, 0].max() < BAY-.013 and p[:, 1].min() > .010 and p[:, 1].max() < DEEP-.038 and C-.002 < p[:, 2].min() < C+.012,
                still=r.speed('compact') < .02, released=np.linalg.norm(r.points('compact')-r.frame('hand')[1], axis=1).min() > .05, drawer_open=r.angle('dresser/drawer') > .08)
