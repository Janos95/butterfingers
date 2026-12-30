"""Source: https://hd-epic.github.io/ | 639.9–642.5 s | Licence: CC BY-NC 4.0

HD-EPIC P03-20240218-094452 639.9–642.5 s.
https://hd-epic.github.io/ CC BY-NC 4.0. Also 615–630 s for the lid.
At 639.75 s in the cropped view, 86 px machine, 45 px mouth, 39 px
drawer and ~190 px between centres. Estimate 118 mm case, 68 x 104 mm
drawer, 103 mm high. Dark feet extend under the drawer. Running gaps,
chute offset, ledges and mass inferred. Lid stays fitted as in the clip.
Fixed appliance replaces steadying hand, cloth beyond the path is rigid.
"""
import numpy as np

scene=dict(task='grounds_drawer',exposure=.65,clearance=.85,
           title='Fit the smoked plastic drawer all the way into the black coffee grinder with its lid hole under the chute. Let go.',
           objects=[dict(name='drawer',model='grounds_bin',at=[.266,.016,.00005],yaw=-41,
                         mass=.118,friction=.38),
                    dict(name='grinder',model='grinder_burr',at=[0,0,0]),
                    dict(name='kitchen',model='coffee_counter',at=[0,0,0])],
           views=[dict(eye=[.41,-.52,.40],target=[.119,0,.096],fov=48),dict(wrist=1)])


def success(r):
    R,p=r.frame('drawer')
    rear=np.array([[x,.052,0] for x in (-.032,.032)])@R.T+p
    hole=R@[0,.028,.103]+p
    return dict(home=np.max(abs(rear[:,1]-.105))<.0025,
                level=np.max(abs(rear[:,2]-.0032))<.0006 and R[2,2]>.999,
                lined_up=np.linalg.norm(hole[:2]-[0,.080])<.002,
                released=np.linalg.norm(r.points('drawer','hand'),axis=1).min()>.035,
                still=r.speed('drawer')<.012)
