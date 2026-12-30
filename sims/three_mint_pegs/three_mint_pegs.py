"""Source: https://huggingface.co/datasets/SJun99/hanging_rubber_band_on_3_pillars (dataset) | 0–31.6 s | Licence: Apache-2.0

SJun99/hanging_rubber_band_on_3_pillars, episode 1, Apache-2.0.
Adapted from the original panel. Native 640 x 480 top, at .2 s the three
heads measure 55/70/64 px and shafts 34/43/40, or about 4.5 mm lip on
each side under the 24 mm scale assumption. Axial head thickness 20/26/24
px, shaft to tip 105/132/122 px. At 31 s the band is 26 px across at
the 64 px head. Initial loop spans 165 px at back, about 72 mm diameter.
Perspective, absolute scale, elastic modulus and thickness are estimated.
Source has SO follower servo positions only, no Cartesian gripper path.
Our Franka pinches the front right arc at 45 degrees, lifts over the left
head, draws forward to clear the middle, then stretches right and lets go.
A 220 x 10 x 1.4 mm strip with E=1.2 MPa, density 1000 kg/m³, mu=.6
(as in check_band_post). Peak circumference ratio 1.680, end 1.328.
Nominal axial tension 7.42 N peak and 4.26 N at rest by the uniaxial law
Ewt*(lambda-lambda**-2)/3, not a measured force. Passes with 10 s rests
at arm ticks 105, 389, 546, 691. Idle and x offset 25 mm fail.
"""
import numpy as np
from engine.strands import strip

PEGS = [(-.050,.028),(-.022,.076),(.049,.064)]


def band():
    n = 48
    a = np.arange(n)*2*np.pi/n
    rad = .220/(2*n*np.sin(np.pi/n))
    p = np.stack([rad*np.sin(a)-.044,rad*np.cos(a)-.052,.0091+0*a],1)
    return strip('band',p,[0.,0.,1.],.220,.010,.0014,1.2e6,1000.,.6,
                 closed=True,lanes=2,colour=(.94,.89,.82))


scene = dict(title='Stretch the white elastic band around all three green pegs. Let go with the band behind all three heads.',
             task='three_mint_pegs',exposure=.48,
             objects=[dict(name='frame',model='mint_peg_frame',at=[0,0,0])],
             sheets=[band()],
             views=[dict(eye=(.105,-.43,.285),target=(0,-.035,.046),fov=40),
                    dict(eye=(-.18,-.39,.24),target=(0,-.035,.046),fov=44)])


def held(p):
    x,y,z = p.reshape(-1,3,3).transpose(2,0,1)
    X,Y,Z = [np.roll(a,-1,axis=0) for a in (x,y,z)]
    def caught(cx,cz):
        t = np.divide(cx-x,X-x,out=np.zeros_like(x),where=X!=x)
        depth = y+t*(Y-y)
        hit = ((x>cx)!=(X>cx)) & (z+t*(Z-z)>cz) & (depth>-.038) & (depth<0)
        return bool((abs((hit*np.sign(X-x)).sum(0))==1).all())
    return [caught(*c) for c in PEGS]


def success(r):
    p = r.nodes[-1]
    return dict(enclosed=all(held(p)),behind_heads=p[:,1].min()>-.0385,
                still=np.max(np.linalg.norm(r.nodes[-50:]-p,axis=-1))<.005,
                released=np.linalg.norm(r.local(p,'hand'),axis=1).min()>.03)
