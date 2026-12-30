"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0015/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=13769.720,13791.480 | 13769.720–13791.480 s | Licence: CC BY 4.0

Put the lid back on the pressure cooker. Recording: hifi4_remove_and_put_back_the_electric_pressure_cooker_lid__0015_974, right hand, from 13.1 s on.

The second half of the recording; in the first one the lid is taken off. It lies on the table beside the open cooker. The jaws take its knob (15.6 s), carry it over and set it on the rim (18.0 s), turn it by 50 degrees
(the real one is locked that way) and let go at 19.8 s. The plug under our lid has 13 mm of play in the pot, so the lid rests on the rim wherever the recording sets it.
The knob between the jaws: 65 to 68 mm. The lid is 274 mm wide, from five points on its rim in two frames and from the head video; the cooker's height from the hand, which holds the lid 204 mm higher there than
on the table. Table and vase to 3 cm. A guess: what the cooker looks like below its rim, the room.
"""
import numpy as np

from engine.materials import loose

RIM, COOKER = .205, (.287, .146)
LID = dict(name='lid', model='black_cooker_lid', **loose('plastic', .90))
FURNITURE = [
    dict(name='cooker', model='vanity_cooker', at=[*COOKER, .0002], yaw=-34),
    dict(name='table', model=('vanity_round_table', dict(r=.480, top=(.86, .79, .66), leg=(.30, .30, .31), ground=-.735, thick=.026)), at=[.194, .367, 0]),
    dict(name='flowers', model=('rose_vase', dict(height=.19)), at=[.130, .600, .0002]),
    dict(name='chair', model='office_chair', at=[-.75, 1.05, -.7398], yaw=50),
    dict(name='desk', model=('block', dict(size=(1.3, .6, .74), rgb=(.80, .80, .79))), at=[.9, 2.3, -.7398]),
    dict(name='room', model=('storage_hall', dict(floor='planks', x0=-2.4, x1=2.8, y0=-2.6, y1=3.2, back='plain', left='glass')), at=[0, 0, 0]),
]
VIEWS = [dict(eye=(-.62, -.42, .78), target=(.12, .22, .10), fov=52), dict(eye=(.88, -.45, .82), target=(.12, .22, .10), fov=52)]
scene = dict(
    title='Put the lid back on the pressure cooker', task='hifi4_remove_and_put_back_the_electric_pressure_cooker_lid__0015_974', exposure=1., begins=13.1,
    objects=[dict(LID, at=[-.0470, .2160, .0083], yaw=-28.6)]+FURNITURE, views=VIEWS,
)


def success(r):
    c = r.track('lid')[-1]
    return dict(centred=np.linalg.norm(c[:2]-COOKER) < .020, on_rim=abs(c[2]-RIM) < .004, level=r.tilt('lid') < 2, still=r.speed('lid') < .03, put_down=r.falls('lid') < 1.3,
                released=np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min() > .04)
