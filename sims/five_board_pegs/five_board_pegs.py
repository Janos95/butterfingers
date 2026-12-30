"""Source: https://doi.org/10.48436/0ewrv-8cb44 | 431–613 s | Licence: CC BY 4.0

REASSEMBLE, TU Wien/DLR, CC BY 4.0, DOI 10.48436/0ewrv-8cb44.
robot-lev/reassemble ep 2 431–613 s. Wrist from 320 s every 2 s.
#58 rack centres 80 px apart vs 48/32/17 px tops. #65 broad tip
46 px next to 47–48 px socket, #88 ~24 vs 25, #115 tiny shaft
17 px. Estimate .2 mm clearance per side. Round bores #127–130.
NIST ATB1 16/12/8/4 series. Bar lengths and key stock per NIST
Practice_Task_Board 1 (2020-08-26) p3 and peg cutting notes.
Four table corners rectified in hama2 #44 at 1/10 Hz assuming
440 mm board. Heights, insertion depth and hidden rack faces
estimated. Board fittings and already seated pieces fixed.
"""
import numpy as np
from engine.materials import loose

# width, thickness (0 for round), start and target in mm
specs=[(12,8,370,90,74,-8),(8,7,370,112,0,-28),(4,4,370,134,-70,20),
       (12,0,457,-154,-91,-88),(8,0,457,-132,-148,10)]
peg_models = ('wide_rectangular_peg', 'narrow_rectangular_peg', 'square_peg', 'thick_round_peg', 'thin_round_peg')
scene=dict(task='five_board_pegs',exposure=.46,
           title='Seat the three rectangular pegs from one rack and the two larger round pegs from the other fully in their matching holes on the white board. Leave them upright and let go.',
           objects=[dict(name=f'peg{i}',model=peg_models[i],at=[x*.001,y*.001,.00602],
                         **loose('metal',.00039*w*(h or np.pi*w/4)))
                    for i,(w,h,x,y,u,v) in enumerate(specs)]
                   +[dict(name='bench',model='peg_board',at=[0,0,0])],
           views=[dict(eye=(.48,.64,.70),target=(.145,0,.02),fov=51)])

def success(r):
    scores={}
    for i,(w,h,x,y,u,v) in enumerate(specs):
        name=f'peg{i}'
        A,p=r.frame(name)
        d=p*1000-[u,v,0]
        delta=max(np.linalg.norm(d[:2]+z*A[:2,2]) for z in [0,15])
        scores[name]=delta<.4 and abs(d[2])<.7 and A[2,2]>.998 and r.speed(name)<.01
        scores['err'+str(i)]=float(delta)
        scores['up'+str(i)]=float(d[2])
    scores['clear']=min(r.distance('hand',f'peg{i}') for i in range(5))>.09
    return scores
