"""Source: https://video.barcelo.ynh.fr/videos/watch/6927fe55-cd3f-49f2-b27d-d783431e5977 | 162.5–176 s | Licence: CC0

wc6b_6. Thierry, remontage poele granule zibro-qlima-tectro-calideal,
video.barcelo.ynh.fr 6927fe55-cd3f-49f2-b27d-d783431e5977, 162.5–176 s, CC0.
The slotted edge is at the rear after release. Estimated from hand width
and lining in the 240-line film: 220 x 160 mm plate, 8 mm edge, 10 degree
slope, ~10 mm ledges. Width of the cavity, lip and clearance above unseen.
Assume rigid 520 g refractory. Open door outside the working area omitted.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R
from engine.materials import loose

seat=np.array([.538,0,.317])
slope=R.from_euler('y',10,degrees=True)
def roll(a):
    return R.from_euler('x',a,degrees=True)


def at(x,y,z):
    return seat+slope.apply(np.array([x,y,z])*.001)


start=(-228,0,-86,37)
view=dict(eye=(.033,.218,.199),target=(.460,0,.268),fov=58)
scene=dict(title='Leave the slotted baffle high inside the stove, resting flat on both side linings with the three vents at the back. Release the plate.',
           task='pellet_baffle',holding=.008,metric_contacts=True,exposure=.86,
           objects=[dict(name='plate',model='stove_baffle',at=at(*start[:3]).tolist(),
                         quat=(slope*roll(start[3])).as_quat().tolist(),**loose('metal',.520)),
                    dict(name='stove',model='pellet_firebox',at=seat.tolist(),quat=slope.as_quat().tolist()),
                    dict(name='base',model='firebox_base',at=[.538,0,0]),
                    dict(name='table',model='cotter_bench',at=[0,0,0])],
           views=[view,dict(wrist=True)])


def success(r):
    A,p=r.frame('plate')
    contacts=np.array([[x,s*y,0] for s in [-1,1] for x,y in [(.012,.108),(.078,.108),(.147,.079)]])
    # The two faces are interchangeable. Test the one against the ledge.
    if A[:,2]@slope.apply([0,0,1]) < 0:
        contacts[:,2]=.008
    q=r.local(contacts@A.T+p,'stove')
    inside=.101-np.maximum(q[:,0]-.086,0)*36.4/77
    margins=abs(q[:,1])-inside
    seated=(abs(q[:,2])<.0018)&(margins>.001)&(margins<.0117)
    ends=r.local(np.array([[.16,y,0] for y in [-.07,.07]])@A.T+p,'stove')
    return dict(left=np.all(seated[q[:,1]>0]),right=np.all(seated[q[:,1]<0]),
                deep=np.all((ends[:,0]>.153)&(ends[:,0]<.1635)) and np.count_nonzero(q[:,1]>0)==3 and np.count_nonzero(q[:,1]<0)==3,
                still=r.speed('plate')<.015,
                free=np.linalg.norm(r.points('plate','hand'),axis=1).min()>.04)
