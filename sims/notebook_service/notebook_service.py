"""Source: https://huggingface.co/datasets/toloka/homer-v2 (dataset) | 574–656 s | Licence: CC BY 4.0

HomER v2 (toloka/homer-v2) 758, 469–482 and 574–656 s. CC BY 4.0.
The 51 x 30 mm Mini PCIe card and its gold edge set the scale. At 570 s
the opening is ~180 px over a ~740 px wide base. At 642 s the pack spans
~560 px of ~920. Assume 342 mm laptop and 194 mm pack. Hidden tabs,
slot, latch springs, thicknesses and masses estimated. No wiring,
fastening or electrical work. Support blocks under loose shells.
"""
import numpy as np
from engine.materials import loose,slide

angle=-31
Q=[0,np.sin(np.radians(angle)/2),0,np.cos(np.radians(angle)/2)]
scene=dict(task='notebook_service',holding=.030,exposure=.33,physics=dict(iterations=9),
    title=('Close up the underside of the laptop. Leave the radio card flat with its gold edge fully in the socket, '
           'both tabs of the vented hatch tucked under the case and the hatch flush. The battery needs its black shell '
           'seated over the blue cells and the complete pack flush in the bay with both catches engaged. Leave the hand clear.'),
    objects=[dict(name='card',model='mini_radio_board',at=[.080,-.111,.131],quat=Q,**loose('plastic',.008)),
             dict(name='case',model='service_notebook',at=[0,0,0],**loose('plastic',2.15),
                  joints={n:slide(.003,kind='bearing',stiffness=730.,rest=-.00022) for n in ('left_lock','right_lock')}),
             dict(name='hatch',model='wireless_hatch',at=[-.233,-.065,.017],**loose('plastic',.009)),
             dict(name='pack',model='notebook_cells',at=[0,-.205,0],**loose('plastic',.314)),
             dict(name='shell',model='notebook_pack_shell',at=[0,.183,.017],**loose('plastic',.031)),
             dict(name='bench',model='notebook_worktop',at=[0,0,0])],
    views=[dict(eye=(.665,.165,.673),target=(-.021,-.018,.035),fov=47),
           dict(eye=(-.61,-.02,.72),target=(0,-.017,.04),fov=54)])


def success(r):
    from scipy.spatial import cKDTree
    def fit(n,base,points,offset,tol):
        M,p=r.frame(n)
        pts=np.asarray(points)
        d=r.local(pts@M.T*.001+p,base)*1000-pts-offset
        return (abs(d)<tol).all() and r.tilt(n)<3
    work=np.vstack([r.points(o['name']) for o in scene['objects'][:-1]])
    hand=np.vstack([r.points(h) for h in ('hand','jaw_left','jaw_right')])
    return dict(card=fit('card','case',[[-25.5,-14,0],[-25.5,14,0],[25,0,0]],[70.9,-13,18.6],[.95,.58,.65]),
                hatch=fit('hatch','case',[[-41,-17,0],[-41,17,0],[38,0,0]],[76,-13,23.5],[1.05,.8,.53]),
                shell=fit('shell','pack',[[x,y,0] for x in (-95,95) for y in (-23,23)],[0,0,20],[1.6,.8,.55]),
                pack=fit('pack','case',[[-97,0,0],[97,0,0]],[0,-85.2,0],[1.1,1.9,.75]),
                locked=max(r.angle('case/'+n) for n in ('left_lock','right_lock'))<.00045,
                still=all(r.speed(o['name'])<.015 for o in scene['objects'][:-1]),
                free=cKDTree(work).query(hand,distance_upper_bound=.025)[0].min()>.025)
