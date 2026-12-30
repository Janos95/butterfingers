"""Source: https://huggingface.co/datasets/agibot-world/AgiBotWorld2026 (dataset) | 12–37.5 s | Licence: CC BY-NC-SA 4.0

AgiBotWorld2026 6673 episode 160, 12–37.5 s. CC BY-NC-SA 4.0.
640 x 400 at 37.5 s, head spans 13 pixels vs 45 for whole razor,
magazine 17 x 31. Assume 42 mm head, 156 mm overall. Orange collar.
Connector concept after US9193077B2, opposing flexible latches represented
by two spring slides. Brand and hidden dimensions unknown. Fixed blade
angle. Frosted case, unused head loose. No human disturbance.
"""
import numpy as np
from engine.materials import loose

a=np.deg2rad(-26)
tray=np.array([.083,.064,.002])
springs={n:dict(mass=.00032,stiffness=950.,rest=-.00008,damping=.45,friction=.01,mu=.21)
         for n in ['one','two']}

scene=dict(task='agi2_3',hands=2,head=[0,-.5,.6],exposure=.49,
    title='Fit the black cartridge nearest the handle in the clear tray onto the orange end of the razor. Leave the razor flat on the mat with the head snapped fully in place and both hands clear.',
    objects=[dict(name='handle',model='shaver_handle',at=[-.037,-.045,.007],**loose('rubber',.046)),
             dict(name='blade',model='shaver_blades',at=(tray+[0,0,.011]).tolist(),yaw=-26,
                  **loose('plastic',.006),joints=springs),
             dict(name='spare',model='shaver_blades',at=(tray+[.0255*np.cos(a),.0255*np.sin(a),.011]).tolist(),yaw=-26,
                  **loose('plastic',.006),joints=springs),
             dict(name='tray',model='shaver_magazine',at=tray.tolist(),yaw=-26,**loose('plastic',.012)),
             dict(name='desk',model='shaver_mat',at=[0,0,0])],
    views=[dict(eye=(0,-.396,.48),target=(0,.01,.02),fov=48),
           dict(eye=(.22,-.22,.46),target=(0,.01,.016),fov=51)])


def success(r):
    M,p=r.frame('blade')
    pts=np.array([[x,y,0] for x in [-.008,0] for y in [-.005,.005]])
    delta=r.local(p+pts@M.T,'handle')-pts
    def locked(name):
        tooth=r.points('blade/'+name,'handle')
        return (abs(r.angle('blade/'+name))<.00025 and tooth[:,0].max()<-.0037
                and tooth[:,2].min()<.003)
    return dict(seated=np.abs(delta).max()<.00085 and M[:,2]@r.frame('handle')[0][:,2]>.99,
                snapped=all(locked(n) for n in springs),
                flat=p[2]<.009 and r.tilt('handle')<5,
                released=all(r.distance(h,n)>.055 for h in ['hand','hand2'] for n in ['handle','blade']),
                still=max(r.speed(n) for n in ['handle','blade'])<.02)
