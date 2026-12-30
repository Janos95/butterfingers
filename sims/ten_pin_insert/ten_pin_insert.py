"""Source: https://doi.org/10.48436/0ewrv-8cb44 | 252–289 s | Licence: CC BY 4.0

REASSEMBLE TU Wien / DLR, CC BY 4.0, DOI 10.48436/0ewrv-8cb44,
robot-lev/reassemble ep 2, 252–289 s, own Franka path.
https://b2b.harting.com/files/livebooks/en/PRD0200000100021/downloads/5.pdf p1
Hand frame 10 at 1 Hz, native 640x480: flange holes 132 px / 27 mm,
pitch 32–34 px and row separation 44 px. Use 7 and 9 mm. Wire entries
~29 px. Rear flange 165 px, nominal 34 x 64. These are NOT pin bores.
Underside hidden. Estimate 2.5 pins, 3 mouths, offset end keys, 7 mm
stroke, .65 mm tip bevel and paired bronze strips in place of split sleeves. Parking
support and board neighbours approximate from hama2, omitted remote parts.
"""
import numpy as np
from engine.spring_contacts import contact_bank
from engine.materials import loose,MU

start=np.array([0.,0.,.01702])
seat=np.array([.079,.323,.041])
contacts=[seat+[x,y,-.0035] for x in (-.0045,.0045) for y in (-.014,-.007,0,.007,.014)]
scene=dict(task='ten_pin_insert', exposure=.46,
           title='Seat the grey ten-pin plug fully in the matching socket on the board and let go',
           objects=[dict(name='plug',model='connector_insert',at=start.tolist(),**loose('plastic',.084)),
                    dict(name='socket',model='connector_socket',at=seat.tolist()),
                    dict(name='board',model='connector_board',at=[0,0,0])],
           sheets=contact_bank('terminal',contacts,[0,0,-1],[1,0,0],gap=.00238,length=.006,
                               width=.0016,thickness=.00016,across_cells=2,
                               material=dict(young=110e9,density=8800,nu=.34,mu=MU['metal'],radius=.00025)),
           views=[dict(eye=(-.48,.039,.424),target=(.039,.164,.041),fov=47)])


def success(r):
    R,p=r.frame('plug')
    ends=np.array([[-.005,.021,-.009],[.003,-.021,-.009]])
    points=np.vstack([ends,np.array(contacts)-seat])
    offset=p-seat+points@(R-np.eye(3)).T
    error=np.linalg.norm(offset[:,:2],axis=1).max()
    gap=p[2]-seat[2]+.023*abs(R[2,1])+.0135*abs(R[2,0])
    return dict(aligned=error<.00028,flush=-.0002<p[2]-seat[2] and gap<.00085 and R[2,2]>.999,
                released=r.distance('hand','plug')>.095,still=r.speed('plug')<.01,
                radial_mm=1000*error,gap_mm=1000*gap)
