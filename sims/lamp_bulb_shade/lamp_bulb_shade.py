"""Source: https://huggingface.co/datasets/IPEC-COMMUNITY/furniture_bench_dataset_lerobot (dataset) | 7–42.5 s | Licence: Apache-2.0 + MIT

Screw the bulb of a small printed lamp into its loose base, then put the shade over it. built for hardness.

Film: FurnitureBench episode 1624, "lamp", 7 to 42.5 s, a Franka does it (port Apache-2.0). Parts: their own meshes at their own size (CLVR Lab, MIT, models/furniture_bench/LICENSE); the bulb is 60 mm wide, the shade 88 mm. The base is loose and leans against the white fence, as there.
THE PATH IS OURS, with the Franka. The bulb catches at 78.1 mm above the base and is home at 67.8 mm, 1.1 turns later; pushed straight down it stays at 78.1 mm (how the shade then lies was not tried).
Guesses: weights, friction of the thread. Stand-in: the thread is worked out from its two round ridges, not from the triangles.
"""
import numpy as np
from engine.materials import loose
from engine.threads import seat

START = [.145,.066,.17,0,0,0,1,.076]
a = np.radians(8.60259-90)/2
scene = dict(metric_contacts=True,
    title='Screw the white bulb clockwise into the square lamp base until it stops, about one turn after the thread has caught, then put the white shade over it so that it sits flat all the way down. The base stays upright. Then let go',
    task='lamp_bulb_shade',exposure=.40,
    objects=[
        dict(name='base',model='desk_lamp',at=[.15,-.101,.01724], **loose('plastic',.092)),
        dict(name='bulb',model=('desk_lamp',dict(part='bulb')),at=[.142,.077,.02433],
             quat=[np.sin(a),0,0,np.cos(a)],thread_mu=.18, **seat(.014, 1.5e5), **loose('plastic',.054)),
        dict(name='shade',model=('desk_lamp',dict(part='hood')),at=[-.132,.031,.04862],**loose('plastic',.069)),
        dict(name='fence',model='desk_fence',at=[0,0,0]),
        dict(name='bench',model='lamp_bench',at=[0,0,0])],
    views=[dict(eye=(.06,-.56,.384),target=(.015,0,.075),fov=49),dict(wrist=1)])


def success(r):
    p,q = [r.local(r.track(n)[-1],'base') for n in ('bulb','shade')]
    return dict(screwed=np.linalg.norm(p[:2])<.0018 and abs(p[2]-.0678)<.002,
                covered=np.linalg.norm(q[:2])<.002 and abs(q[2]-.088324)<.003,
                upright=max(r.tilt(n) for n in ('bulb','base','shade'))<4,
                still=max(r.speed(n) for n in ('bulb','base','shade'))<.01,
                released=np.linalg.norm(r.points('shade','hand'),axis=1).min()>.01,
                bulb_mm=1e3*(p[2]-.0678),shade_mm=1e3*(q[2]-.088324))
