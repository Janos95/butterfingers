"""Source: https://epic-kitchens.github.io/2024 (dataset) | 310.2–315.4 s | Licence: CC BY-NC 4.0

EPIC-KITCHENS-100 P01_109_96/97, 310.2–315.4 s.
CC BY-NC 4.0, non-commercial, lightly-ai/epic-kitchens-100-clips.
Start after lifting the blade. In the 450 px tile at 315.3 s blade
spans about 55 px, about three finger widths. Assume 47.3 mm overall,
43 x 9 mm blade, 1.7 mm pins in 2.4 mm eyes. Prong tips are hidden.
STAND-IN each flexing plastic arm uses a spring hinge at its root.
A 50 mm cantilever deflected 2 mm at about 1 N gives 1.25 Nm/rad.
Entry bevels, stiffness, masses and path estimated. Loose fork on the
board, no potato or peel in the working area.
"""
import numpy as np
from engine.materials import loose

START=[-.072,-.016,.087]
FORK=[.021,.018,.0001]
joint=dict(mass=.004,friction=.00012,stiffness=1.25,rest=0.,damping=.0028,mu=.25)
scene=dict(title='Fit the metal blade into the green peeler so both ends sit in the pivot holes. Set the assembled peeler on the board and let go with both hands.',
           task='peeler_swivel',hands=2,head=[0,-.52,.47],holding=.0091,exposure=.8,clearance=.35,
           objects=[dict(name='blade',model='swivel',at=START,yaw=13,**loose('metal',.0047)),
                    dict(name='fork',model='peeler_fork',at=FORK,**loose('plastic',.042),joints=dict(front=joint,back=joint)),
                    dict(name='board',model=('table',dict(x0=-.45,x1=.45,y0=-.3,y1=.3)),at=[0,0,0]),
                    dict(name='room',model=('work_hall',dict(back='red_brick',y1=.54)),at=[0,0,0])],
           views=[dict(eye=(.014,-.32,.289),target=(.028,0,.04),fov=38),dict(eye=(-.18,-.21,.16),target=(0,0,.03),fov=34)])


def success(r):
    R,p=r.frame('blade')
    check={}
    for s,n in [(1,'back'),(-1,'front')]:
        B,t=r.frame('fork/'+n)
        x,y,z=(p+s*.02365*R[:,1]-t)@B
        check[n]=np.hypot(x+.050,z)<.00053 and .00955<s*y<.0126
    return dict(**check,down=r.frame('fork')[1][2]<.003 and r.tilt('fork')<6,
                still=r.speed('blade')<.015 and r.speed('fork')<.015,
                released=r.released('fork','blade',clearance=.012))
