"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0272/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=10116.040,10131.800 | 10116.040–10131.800 s | Licence: CC BY 4.0

simple-world-lab/HiFi-UMI-2K, CC BY 4.0.
replace_the_toilet_paper__0272_703 10–15.7 s. Old tube already clear.
Head at 10.35 s, 660 px wide: shelf 158 px, half spindle 68 px, cap
about 8 px. Wrist at 12 s, 310 px: roll 112 px, core 44 px, tip 18 px.
Estimate 98 mm wide part-used roll, OD 76, bore 30, 14 mm stop, 9 mm
shaft, height to shelf 63 mm. Tissue tightly wound, modelled rigid,
no loose tail. Left hand initially holds it upright. Franka path ours.
"""
import numpy as np
from engine.materials import loose

scene=dict(title='Hang the roll on the left side of the double holder under the shelf, entirely behind the end stop. Move the gripper clear of the roll.',
    task='roll_under_shelf',holding=.0761,exposure=.55,
    objects=[dict(name='roll',model='bath_roll',at=[-.218,-.205,.27],**loose('paper',.068)),
             dict(name='holder',model='bath_shelf',at=[0,0,.31])],
    views=[dict(eye=(-.56,-.59,.48),target=(-.115,-.042,.30),fov=47),dict(wrist=1)])


def success(r):
    p=r.points('roll','holder')
    a,t=r.frame('roll')
    ends=r.local([[-.116,0,.31],[-.007,0,.31]],'roll')
    return dict(behind_stop=p[:,0].min()>=-.1185 and p[:,0].max()<=-.0055,
                threaded=np.max(np.linalg.norm(ends[:,:2],axis=1))<.013,
                hanging=abs(t[2]-.2995)<.002 and abs(a[0,2])>.99,
                released=np.linalg.norm(t-r.frame('hand')[1])>.105,
                still=r.speed('roll')<.01)
