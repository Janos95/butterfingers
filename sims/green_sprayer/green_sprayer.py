"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0340/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=18313.760,18377.800 | 18313.760–18377.800 s | Licence: CC BY 4.0

HiFi-UMI-2K hifi4_screw_on_the_spray_bottle_cap__0340_828, 9–63 s (CC BY 4.0).
20–48 s wrist: neck ~46 px, threaded band ~23 px with four turns,
pump about a third of neck diameter. Assume 60 mm neck. Body profile,
hidden hose length, weights, table positions and thread phase estimated.
Bottle loose, no second hand. STAND-IN: stiff PET, rigid central tube,
knob fixed to pump head. Hose retention and final torque unverified.
The single arm stands the pump up by its collar then turns the knob.
"""
import numpy as np
from engine.materials import loose
from engine.threads import seat

scene = dict(
    title='Feed the pump and hose into the green bottle, screw the grey collar fully down and leave the closed sprayer standing',
    metric_contacts=True, task='green_sprayer', exposure=.55,
    objects=[
        dict(name='pump', model='pump', at=[.485,.09,.0351], quat=[.5,-.5,-.5,.5], thread_mu=.18, **loose('plastic',.144)),
        dict(name='bottle', model='sprayer', at=[.513,-.089,.0001], **seat(.029, 150000), **loose('plastic',.092)),
        dict(name='desk', model='spray_desk', at=[0,0,0])],
    cables=[dict(name='hose',radius=.0025,density=.012,EI=.000035,step=.008,friction=.5,rgb=(.81,.86,.81),
                 start=dict(to='pump',at=[.019,0,0],dir=[0,0,-1]),
                 points=[[.535,.071,.030],[.600,.069,.008],[.642,.061,.0026],[.682,.050,.0026]])],
    views=[dict(eye=(.69,-.58,.58),target=(.50,0,.16),fov=50),
           dict(wrist=True)])


def success(r):
    R,p = r.frame('pump')
    rim = np.array([[.030,0,0],[-.030,0,0],[0,.030,0],[0,-.030,0]])
    q = r.local(rim@R.T+p,'bottle')
    hose = r.local(r.nodes[-1,2:,:3],'bottle')
    # .5 mm of play in the thread, and up to .3 mm more at the rim when the collar leans in it
    return dict(seated=np.max(np.abs(q[:,2]-.210)) < .001 and np.linalg.norm(q[:,:2].mean(0)) < .00085,
                tube_inside=np.all((hose[:,2] < .210) & (hose[:,2] > .001) &
                                   (np.linalg.norm(hose[:,:2],axis=1) < np.interp(hose[:,2],[.15,.177],[.052,.026]))),
                upright=r.tilt('bottle') < 8, still=r.speed('pump') < .02,
                released=np.linalg.norm(r.points('pump')-r.frame('hand')[1],axis=1).min() > .045)
