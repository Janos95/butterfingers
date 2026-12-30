"""Source: https://hd-epic.github.io/ (dataset) | 1107.08–1111.09 s | Licence: CC BY-NC 4.0

HD-EPIC P01-20240204-121042 1107.08-1111.09,
CC BY-NC 4.0. Own bimanual motion from the moment the right hand holds
the inverted mug. Estimate from its 80 mm diameter: 4 mm wire, 95 mm
lane, 18 mm grip. Hidden end of strainer assumed resting under tin.
Solid basket instead of mesh, one loose stack under solid baking tin,
fixed wire rack and draining board. Other counter objects out of reach.
"""
import numpy as np
from engine.materials import loose

scene=dict(task='mug_under_sieve',hands=2,holding=.016,head=[0,-.53,.55],exposure=.78,
           title='Set the dark mug upside down in the back left corner of the rack with the strainer handle resting across its base. Leave the baking tin on the stack and let go with both hands.',
           objects=[dict(name='cup',model='navy_mug',at=[0,-.139,.092],**loose('glaze',.266)),
                    dict(name='sieve',model='sieve',at=[.116,0,.020],**loose('metal',.132)),
                    dict(name='rack',model='drain',at=[0,0,0]),
                    dict(name='stack',model='pan_stack',at=[0,0,0],**loose('metal',1.4)),
                    dict(name='tin',model='bathtub_roaster',at=[0,0,0],**loose('metal',.45)),
                    dict(name='table',model='white_desk',at=[0,0,0]),
                    dict(name='room',model='loft',at=[0,0,-.75])],
           views=[dict(eye=(-.32,-.55,.43),target=(.05,-.06,.079),fov=46)])


def success(r):
    R,p=r.frame('cup')
    S,q=r.frame('sieve')
    x,y,z=p
    a,b,c=(p+.092*R[:,2]-q)@S
    hands=np.array([r.frame(h)[1] for h in ('hand','hand2')])
    # The long straight grips have vertices only near their ends.
    loop=p+np.linspace([0,-.071,.013],[0,-.071,.077],9)@R.T
    handle=q+np.linspace([-.201,0,.068],[-.046,0,.068],17)@S.T
    points=np.vstack([r.points('cup'),r.points('sieve'),loop,handle])
    return dict(corner=abs(x)<.010 and abs(y)<.013 and abs(z-.020)<.002,
                draining=r.tilt('cup')<4,across=-.15<a<-.09 and abs(b)<.019 and .047<c<.079,
                tin=r.tilt('tin')<4 and np.linalg.norm(r.frame('tin')[1])<.02,
                still=max(r.speed(n) for n in ('cup','tin','sieve'))<.025,
                released=np.linalg.norm(hands[:,None]-points,axis=2).min()>.03)
