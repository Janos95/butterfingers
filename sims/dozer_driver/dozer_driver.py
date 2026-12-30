"""Source: https://assembly-101.github.io/ (dataset) | 255.5–260.9 s | Licence: CC BY-NC 4.0

Assembly101, pablovela5620/assembly101-720p on Hugging Face,
CC BY-NC 4.0 non-commercial. nusar-2021_action_both_9023-a03_9023_user_id_2021-02-03_131031,
C10115 and C10118, 255.5–260.9 s. Helmet about a fingertip across, cab
roughly a third of vehicle length. Estimate 22 mm helmet, rigid seated
figure, seat contours and hinge resistance. Parked chassis replaces hand.
The red axle sockets are exposed. The wheels and blade are not fitted yet.
The figure starts held above the open roof as at 256.5 s.
"""
import numpy as np
from engine.materials import loose,hinge

seat=np.array([.485,0,.085])
first=seat+[-.105,-.09,.124]
view=dict(eye=(.14,-.34,.325),target=(.494,0,.102),fov=41)
scene=dict(task='dozer_driver',metric_contacts=True,holding=.022,
           title='Leave the little driver seated upright in the yellow bulldozer, facing the hood with both boots down in the footwell. Close the black cab roof and let go.',
           objects=[dict(name='driver',model='bulldozer_operator',at=first.tolist(),yaw=-71,**loose('plastic',.017)),
                    dict(name='dozer',model='bulldozer',at=seat.tolist(),
                         joints=dict(roof=hinge(.018,.062,friction=.0055,damping=.00062))),
                    dict(name='bench',model='cotter_bench',at=[0,0,0])],
           views=[view,dict(wrist=True)])


def success(r):
    A,p=r.frame('driver')
    boots=np.array([[.019,y,-.013] for y in (-.0055,.0055)])
    return dict(seated=np.linalg.norm(p-seat)<.00135 and r.tilt('driver')<3,
                boots=np.max(abs(boots@A.T+p-seat-boots))<.00165,
                roof=abs(r.angle('dozer/roof'))<2,
                still=r.speed('driver')<.01,
                free=np.linalg.norm(r.points('driver','hand'),axis=1).min()>.045)
