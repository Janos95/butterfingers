"""Source: https://holoassist.github.io/ (dataset) | 126–243 s | Licence: CDLA-Permissive-2.0

HoloAssist z125-aug-10-22-gopro, 126–243 s, CDLA-Permissive-2.0.

Start after the original battery and door come out. The film shows several
failed attempts, with the body in the left hand. Assume HERO9/10 proportions
71 x 55 x 34 mm, cell 40.7 x 32.8 x 13.2. Estimated internal geometry,
masses and spring. In particular the hidden hinge pin diameter (1.5 mm)
and clip throat (1.26 mm) are guesses. Each jaw bends in the elastic
mode computed for a load at the throat. A separate slider travels 1.5 mm
under the lip. STAND-IN: no compressible waterproof seal, rigid pull tab
on the battery, simplified screen and optics, guessed key corner.
Our path presses the latch end first and then the clip onto the pin.
Camera body uses `plastic` (PC/ABS, mu=0.25, as in camera_on_float_grip): on a
HERO9/10 only the exterior grip is rubberized while the internal battery-bay lip
and door latch are hard polycarbonate (rubber mu=0.9 gave pair mu=0.474 > tan 21.8°,
self-locking the latch bevel). Until per-part friction exists, using `plastic` on
the whole body makes the camera harder to hold in the gripper, not easier.
What is hard: with the latch shut the door looks shut, also when the clip is
not on its pin; it gapes only when the camera has been put down. A door set
down 2 mm beside its place does not go on. The second press goes 1 mm deeper, before it failed after four rests.
"""
import numpy as np

from engine.solids import box
from engine.spring_contacts import bending_mode
from engine.materials import loose
scene=dict(task='action_camera_bay',hands=2,holding=.0133,head=[0,-.53,.62],
           title='Leave the camera on the desk with the blue-topped battery fully inside, the door clipped onto the hinge pin and locked flush at the other end. Open both grippers and leave them clear of the camera.',floor=-.74,objects=[
               dict(name='camera',model='action_camera',at=[-.04,0,.22],**loose('plastic',.117)),
               dict(name='cell',model='action_cell',at=[.06,0,.326],**loose('plastic',.033)),
               dict(name='desk',model='action_desk',at=[0,0,0]),
               dict(name='room',model=('case_room',dict(back=.55)),at=[0,0,-.741])],
           views=[dict(eye=(.13,-.52,.60),target=(0,0,.18),fov=46),
                  dict(eye=(.25,.26,.43),target=(-.031,0,.24),fov=34)])

door=np.array([.103,.045,.00328])
scene['objects'].insert(2,dict(name='cover',model='action_door',at=door.tolist(),**loose('plastic',.007),
                             joints=dict(slide=dict(mass=.001,stiffness=850.,rest=-.0003,damping=.08,friction=.07,mu=.25))))
scene['sheets']=[]
for sign,name in [(-1,'outer'),(1,'inner')]:
    p,cells=box((.00042,.0108,.0032),(1,1,7))
    i=np.rint((p[:,2]+.0016)/.0032*7).astype(int)
    p[:,2]=np.array([-3.2,-2.64,-2.14,-1.78,-1.35,-.99,-.6,0])[i]*.001
    p[:,0]+=(-21+sign*(.21+np.array([1.04,.83,.63,.71,.85,.82,.81,.81])[i]))*.001
    scene['sheets'].append(dict(name=name,stuff='clip',material=dict(young=1.7e9,nu=.35,density=1100,mu=.25,radius=.00016),
                               bricks=(p,cells),at=door.tolist(),pins=np.flatnonzero(i==7),parent='cover'))
    scene["sheets"][-1]=bending_mode(scene["sheets"][-1],2,[sign,0,0])


def success(r):
    # Check the two ears around the pin, all corners of the underside,
    # both ends of the keyed cell, and the toe under the retaining lip.
    A,o=r.frame('camera')
    def local(part,points):
        M,p=r.frame(part)
        return (np.asarray(points)@M.T+(p-o)*1000)@A
    battery=local('cell',[[x,y,z] for x in (-16,16) for y in (-6,6) for z in (0,40.7)])
    # When the camera is on its side the cell can move through the
    # end play. Measure its top relative to the closed door itself.
    B,p=r.frame('cover')
    under=((battery@A.T+(o-p)*1000)@B)[:,2]
    faces=local('cover',[[x,y,0] for x in (-24,24) for y in (-11,11)])
    hinge=local('cover',[[-21,y,-1.3] for y in (-5,5)])
    lip=local('cover/slide',[[23.45,y,-2.35] for y in (-5,5)])
    base=r.points("camera")
    return dict(on_desk=abs(base[:,2].min())<.002 and abs(o[0])<.47 and abs(o[1])<.33,
                battery_in=np.max(abs(battery[:,:2]))<16.6 and np.max(abs(battery[:,1]))<6.9
                and battery[:,2].min()>23.8 and under.max()<.1 and battery[0,0]<0 and battery[0,2]<25,
                hinge_on=np.max(np.linalg.norm(hinge[:,[0,2]]-[-21,63.7],axis=1))<.34 and np.max(abs(hinge[:,1]))<6,
                flush=np.max(abs(faces[:,2]-65))<.36 and np.max(abs(faces[:,1]))<12.55,
                locked=np.all((lip[:,0]>22.86)&(lip[:,0]<24)&(lip[:,2]<63.05)&(lip[:,2]>61)),
                released=r.released('camera','cover','cell',clearance=.01),
                steady=max(r.speed(k) for k in ('camera','cell','cover'))<.02)
