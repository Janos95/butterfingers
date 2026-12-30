"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0122/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=13009.160,13019.320 | 13009.160–13019.320 s | Licence: CC BY 4.0

Take the stirrer out of the cup. Recording: hifi_take_the_stirrer_out_of_the_cup, done with the left hand.

The head camera sees the stirrer, a small spoon with a flat golden handle, in the cup at three moments and in the hand at three more, always on
the same line; its length and the rim of the cup then give the heights. The place of the cup is the one the wrist camera shows at the
grasp, 14 mm from where the head camera puts it. The jaws close on the flat end at 5 s, lift the stirrer over
the rim by 6.3 s and hold it to the end.
"""
import numpy as np

from engine.compile import mat_quat

CUP, TIP, END = np.array([-.0095, .2072]), np.array([.0059, .2182, .0045]), np.array([-.0560, .1740, .1035])      # cup axis; bowl end and handle end
L = .125
up = (END-TIP)/np.linalg.norm(END-TIP)
JAW = np.array([.83, -.46, .31])                         # the way the jaws close
JAW = (JAW-(JAW @ up)*up)/np.linalg.norm(JAW-(JAW @ up)*up)
turn = np.radians(48)                                    # the wrist video shows the broad side of the handle; the closing jaws turn it flat
face = np.cos(turn)*JAW+np.sin(turn)*np.cross(up, JAW)
face *= -np.sign(face[2])                                # bowl downwards

scene = dict(
    title='Take the stirrer out of the cup', task='hifi_take_the_stirrer_out_of_the_cup', exposure=1.5,
    objects=[
        dict(name='stirrer', model=('paddle_spoon', dict(length=L)), at=(TIP+L*up).tolist(), quat=mat_quat(np.column_stack([face, np.cross(up, face), up])).tolist(), mass=.013, friction=.3),
        dict(name='cup', model=('enamel_mug', dict(r=.0358, foot=.0275, height=.071, outside=(.36, .38, .60), bead=.0017)), at=[*CUP, 0], yaw=-88, mass=.13, friction=.5),
        dict(name='table', model='soft_table', at=[-.03, .465, 0], yaw=6),
        dict(name='tray', model='food_tray', at=[-.238, .267, 0], yaw=10),
        dict(name='wipes', model='wipes_pack', at=[-.029, .355, 0], yaw=15),
        dict(name='fridge', model='mini_fridge', at=[-.10, .468, 0], yaw=6),
        dict(name='chair', model='chair', at=[-.80, .62, -.74], yaw=70),
        dict(name='carton', model=('carton', dict(size=(.36, .42, .38))), at=[-1.20, -.05, -.74], yaw=12),
        dict(name='chair_far', model='chair', at=[1.25, 1.35, -.74], yaw=-60),
        dict(name='bench', model='white_bench', at=[1.40, 2.25, 0], yaw=-12),
        dict(name='room', model='glazed_hall', at=[-.3, 1.5, 0], yaw=180),
    ],
    views=[dict(eye=(.34, -.24, .38), target=(-.02, .24, .04), fov=54), dict(eye=(-.40, -.10, .26), target=(-.02, .24, .05), fov=52)],
)


def success(r):
    q = np.array([r.local(r.frame('stirrer', i)[1], 'hand', i) for i in range(-50, 0)])      # the last half second, seen from the hand
    p, g = r.points('stirrer'), r.points('cup')
    return dict(out=p[:, 2].min() > g[:, 2].max()+.01, held=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() < .012, firm=np.ptp(q, axis=0).max() < .002,
                cup_upright=r.tilt('cup') < 30, cup_in_place=np.linalg.norm(r.track('cup')[-1]-r.track('cup')[0]) < .06)
