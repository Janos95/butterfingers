"""Source: https://commons.wikimedia.org/wiki/File:Human_Cheek_Epithelial_Cells_-_How_to_Prepare_a_Wet_Mount_Microscope_Slide.webm | 113–120 s | Licence: CC BY 3.0

Wikimedia Commons, Human Cheek Epithelial Cells - How to
Prepare a Wet Mount Microscope Slide, CC BY 3.0, 113 to 120 s. Glass
placement only. Cover held at start. Standard 22 square x .17 cover on
75 x 25 x 1 glass. Margins 1.5 mm. Density 2500 kg/m³. Tilt, grasp and
spot radius estimated. STAND-IN dry dark mark, no fluid or fracture.
Tray outlines fixed outside the working area. Franka path ours.
"""
import numpy as np
from engine.materials import loose

angle = np.radians(30)
Q = [np.sin(angle/2),0,0,np.cos(angle/2)]
scene = dict(title='Lay the clear cover glass flat over the dark spot. Keep every edge on the slide and let go.',
    task='cover_dark_spot',exposure=.66,holding=.0221,
    objects=[dict(name='cover',model='coverslip',at=[.034,.035,.053],quat=Q,**loose('glass',.000206)),
             dict(name='slide',model='microscope_slide',at=[0,0,.00001],yaw=-8,**loose('glass',.00469)),
             dict(name='bench',model='glass_bench',at=[0,0,0])],
    views=[dict(eye=(.095,-.245,.315),target=(-.025,0,.01),fov=39),dict(wrist=1)])


def success(r):
    p = r.points('cover','slide')
    spot = r.local(r.frame('slide')[1]+.001*r.frame('slide')[0][:,2],'cover')
    return dict(within=np.all(np.abs(p[:,:2])<=[.0125,.0375]),
                flat=abs(p[:,2].min()-.001)<.00006 and p[:,2].max()<.00127,
                covered=max(abs(spot[:2]))<=.005, upright=r.tilt('slide')<3,
                still=max(r.speed('cover'),r.speed('slide'))<.003,
                released=np.linalg.norm(r.points('cover','hand'),axis=1).min()>.03)
