"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-13/Mon_Nov_13_11%3A47%3A19_2023/recordings/MP4/20252535.mp4 | 0–7.2 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID TRI+52ca9b6a+2023-11-13-11h-47m-19s (0–7.2 s). CC BY 4.0, KarlP/droid.
The wrist sees foil discs about 51 mm across against 80 mm open jaws.
Ring elevation, stand pitch, hidden wire geometry, friction and weights estimated.
Sealed pods rigid. The inaccessible back is filled like the visible face.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

PIVOT=np.array([0,.085,0])
TURN=-.47
TARGET=(0,2)
def spin(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])

def seat(k,j,turn):
    R=spin(turn+k*np.pi/3)
    return PIVOT+R@[0,-.076,.059+.061*j],R@np.array([0,-np.sin(np.radians(70)),np.cos(np.radians(70))])

def installed(k,j):
    p,z=seat(k,j,TURN)
    x=spin(TURN+k*np.pi/3)[:,0]
    return dict(name=f'pod_{k}_{j}',model='pod',at=(p-.03935*z).tolist(),
                quat=mat_quat(np.stack([x,np.cross(z,x),z],1)).tolist(),**loose('plastic',.012))

filled=[(k,j) for k in range(6) for j in range(6) if (k,j)!=TARGET]
scene=dict(task='TRI+52ca9b6a+2023-11-13-11h-47m-19s',exposure=.3,start_over='path first',
    title='Turn the coffee stand to bring the empty ring to the front. Seat a loose pod fully in that ring, foil facing out, without dislodging the others. Let go.',
    objects=[
        dict(name='stand',model='coffee_carousel',at=PIVOT.tolist(),joints=dict(rack=dict(mass=.36,friction=.02,damping=.03,mu=.35))),
        dict(name='counter',model='pod_counter',at=[0,0,0]),
        *[dict(name=f'loose_{i}',model='pod',at=[x,y,.0001],**loose('plastic',.012))
          for i,(x,y) in enumerate([(.16,-.115),(.215,-.073),(.232,-.145),(.035,-.245),(.030,-.308)])],
        *[installed(*s) for s in filled]],
    views=[dict(eye=(.55,-.71,.56),target=(0,.03,.19),fov=45),dict(wrist=1)])

def success(r):
    turn=np.arctan2(*r.frame('stand/rack')[0][:2,0][::-1])
    def seated(name,slot,strict=False):
        p,z=seat(*slot,turn)
        R,x=r.frame(name)
        rim=x+.041*R[:,2]-p
        axial=rim@z
        return bool(R[:,2]@z>(.974 if strict else .87) and
                    -.001<axial<(.005 if strict else .012) and np.linalg.norm(rim-axial*z)<(.004 if strict else .008))
    return dict(front=bool(abs(turn)<=np.pi/4),pod_in=any(seated(f'loose_{i}',TARGET,True) and r.speed(f'loose_{i}')<.015 for i in range(5)),
                others_stay=all(seated(f'pod_{k}_{j}',(k,j)) for k,j in filled),
                released=bool(np.linalg.norm(r.frame('hand')[1]-seat(*TARGET,turn)[0])>.10))
