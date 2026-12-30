"""Source: https://huggingface.co/datasets/lerobot/abc_130k_v3_train (dataset) | 0–79 s | Licence: Apache-2.0

ABC-130k train, episode 122837, 0–79 s (Apache-2.0).
Eight pickups from the same overlapping pile. The active hand hides the
crossing wires as it closes. A second hanger can come up on the hook.
Estimated from wrist images and YAM grasp travel: rigid 3 mm coated wire,
410 mm span and 24 mm rail. Guesses: exact overlap order, rail position,
mass and friction. The rail support is simplified to a single bench post
so the wrist can approach the open end. Left hand omitted.
The YAM replay (FK at 30 Hz) pushes the pile 61 mm by 2.1 s instead
of lifting the top wire. Registration of the projected hand against
the narrow wire is uncertain by several mm.
The Franka follows its own path.
"""
import numpy as np

scene = dict(task='blue_wire_heap', start_over='path first', title='Hang all eight blue hangers by their hooks on the wooden rail.',
    objects=[dict(name=f'wire{i}',model='wire',at=[x*.001,y*.001,.00155+i*.00308],
                  yaw=a,mass=.058,friction=.36,roll=.0001)
             for i,(x,y,a) in enumerate([(-176,11,-85),(-142,24,-96),(-158,-5,-90),
             (-169,-33,-76),(-160,31,-99),(-182,3,-86),(-137,-21,-80),(-164,9,-93)])]+[
             dict(name='rail',model='wire_rail',at=[0,0,0]),
             dict(name='table',model=('wire_bench',dict(upright=True)),at=[0,0,0])],
    views=[dict(eye=(-.79,.33,.84),target=(.05,0,.18),fov=60),dict(wrist=1)])

def success(r):
    def hung(n):
        p,q=r.local(np.array([[.335,y,.405] for y in (-.31,.31)]),n)
        return p[2]*q[2]<0 and np.linalg.norm((p+(q-p)*p[2]/(p[2]-q[2]))[:2]-[0,.175])<.027 and r.frame(n)[1][2]<.30
    return dict(all_hung=all(hung(f'wire{i}') for i in range(8)))
