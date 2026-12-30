"""Source: https://assembly-101.github.io/ (dataset) | 126–345 s | Licence: CC BY-NC 4.0

Assembly101 9085-b05c, 126–345 s, CC BY-NC 4.0 non-commercial.
C10115 overhead, C10118 side. Wheel 28 px to 97 px chassis at 1280x720.
Assume 40 mm tyres, 136 mm deck. Side frame at 152 s: 155 px long,
stud centres ~87 px apart and 7 px off table. Three mating points as
at 126 s. Boss dimensions, holes, drum journals and screw pitch inferred.
The truck rests loose on a narrow support replacing the second hand.
Dry fit before fastening. The split bearings have open tops.
The drum seam is horizontal to fit both halves before fastening.
"""
import numpy as np
from scipy.spatial import cKDTree
from engine.materials import loose

axles=(-44,42)
wheels=[(s,y) for s in (1,-1) for y in axles]
upper=[('deck','deck',[0,-160,7],[0,0,16],.06),
       ('left','cradle',[-103,199,0],[-13,22,29],.018),
       ('right','cradle',[103,199,0],[13,22,29],.018),
       ('cab','cab',[0,155,0],[0,-44,29],.025),
       ('drum','drum_low',[-113,-191,24],[0,22,62],.022),
       ('cap','drum_high',[113,-191,0],[0,22,62],.019)]
scene=dict(task='assembly101_9085_b05c',exposure=.49,
    title=('Assemble the cement mixer upright with all four wheels fully on their axles, the yellow deck flush on the frame, '
           'the white cab facing forward and both blue supports seated behind it. Leave the two orange drum halves '
           'flush together with both ends seated in the supports and the gripper clear, ready for screws.'),
    objects=[dict(name='frame',model='mixer_axle_frame',at=[0,0,.014],**loose('plastic',.048)),
             *[dict(name='wheel'+str(i),model='mixer_wheel',at=[s*.154,y*.001,0],**loose('plastic',.012))
               for i,(s,y) in enumerate(wheels)],
             *[dict(name=n,model='mixer_'+m,at=(np.array(at)*.001).tolist(),**loose('plastic',mass))
               for n,m,at,_,mass in upper],
             dict(name='table',model='mixer_workbench',at=[0,0,0])],
    views=[dict(eye=(.21,-.49,.62),target=(0,0,.036),fov=54),
           dict(eye=(-.41,-.39,.45),target=(0,0,.04),fov=56)])


def hands_clear(r):
    work=np.vstack([r.points(o['name']) for o in scene['objects'] if 'mass' in o])
    hands=np.vstack([r.points(part+suffix) for suffix in ('',)
                     for part in ('hand','jaw_left','jaw_right')])
    return cKDTree(work).query(hands,distance_upper_bound=.025)[0].min()>.025


def success(r):
    def fitted(part,base,points,offset,radial,depth,symmetric=False):
        M,p=r.frame(part)
        pts=np.asarray(points)*.001
        target=np.array(points,dtype=float)
        if symmetric and M[:,1]@r.frame(base)[0][:,1]<0:
            target[:,:2]*=-1
        q=r.local(p+pts@M.T,base)*1000-target-offset
        return np.max(np.linalg.norm(q[:,:2],axis=1))<radial and abs(q[:,2]).max()<depth

    # Both ends of each recessed hub on the correct side of a stub axle.
    # Wheels and cradle cheeks are interchangeable.
    axles_used=set()
    for i in range(4):
        M,p=r.frame('wheel'+str(i))
        w=r.local(p+np.outer([0,.011],M[:,2]),'frame')*1000
        for s,y in wheels:
            q=w-[[s*24,y,7],[s*35,y,7]]
            if abs(q[:,0]).max()<1.2 and np.linalg.norm(q[:,1:],axis=1).max()<.86:
                axles_used.add((s,y))
    deck=fitted('deck','frame',[[-15,0,-6],[15,0,-6],[0,23,-6]],[0,0,16],.73,.48)
    seats=set()
    for name in ('left','right'):
        M,p=r.frame(name)
        for s in (-1,1):
            if M[:,2]@r.frame('deck')[0][:,2]>.998 and (
                fitted(name,'deck',[[0,-27,0],[0,27,0]],[s*13,22,13],.68,.5,True)):
                seats.add(s)
    cab=fitted('cab','deck',[[-13,0,0],[13,0,0],[0,-20,0]],[0,-44,13],.85,.55)
    drum=fitted('drum','deck',[[0,-31,0],[0,31,0]],[0,22,46],1.3,.85,True)
    cap=fitted('cap','drum',[[-13,-9,0],[13,9,0],[0,0,0]],[0,0,0],.8,.48,True)
    return dict(wheels=len(axles_used)==4,deck=deck,cradle=len(seats)==2,cab=cab,
                drum=drum,joined=cap,
                upright=r.tilt('frame')<4,released=hands_clear(r),
                still=max(r.speed(o['name']) for o in scene['objects'] if 'mass' in o)<.02)
