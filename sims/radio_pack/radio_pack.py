"""Source: https://archive.org/details/youtube-FZbKpzr4SAQ | 343–354.5 s | Licence: CC BY 3.0

HamRadioNow 531, archive.org/details/youtube-FZbKpzr4SAQ
343–354.5 s, CC BY 3.0. The pack swings free at ~352 s, then catches.
Own Franka path, battery in hand. Fixed face-down radio replaces supporting hand.
Approximate UV-K5 case 115 x 60 x 35 mm excluding controls. Frame near 344 s
has ~185 px of tray in ~245 px case, side at 347 s about 1/3 pack.
Estimated 52 x 85 x 13 pack, hidden tab shape, .5 mm lateral clearances,
catch ramp and 1.2 N/mm spring, mass and friction. No electrical contacts
under the pack, charging pads on its back. Simplified controls and front.
"""
import numpy as np
from engine.materials import loose, slide

scene = dict(
    title='Fit the black battery onto the back of the radio so both upper tabs are hooked in and the bottom catch holds. Let go and move the hand away.',
    task='radio_pack', holding=.052, start_over='path first', clearance=.5, exposure=.85,
    objects=[
        dict(name='pack', model='radio_battery', at=[.007,-.018,.059], **loose('plastic',.093)),
        dict(name='radio', model='radio', at=[0,0,0],
             joints=dict(catch=slide(.001,kind='bearing',stiffness=1200.,rest=-.00025))),
        dict(name='table', model='work_table', at=[0,0,0]),
        dict(name='room', model=('loft',dict(x0=-2.,x1=2.,y0=-2.,y1=1.)), at=[0,0,-.75]),
    ],
    views=[dict(eye=(.215,-.218,.32),target=(0,.008,.034),fov=33),
           dict(eye=(-.245,.08,.26),target=(0,.008,.035),fov=38)])


def success(r):
    R,t = r.frame('pack')
    tips = np.array([[x,.045,.0032] for x in (-.015,.015)]) @ R.T+t
    lip = R @ [0,-.043,.002]+t
    q = r.angle('radio/catch')
    return dict(hooked=np.all(abs(tips[:,0]-[-.015,.015])<.00065) and
                np.all(tips[:,1]>.0426) and np.all(abs(tips[:,2]-.0252)<.00095),
                caught=abs(lip[0])<.001 and -.0436<lip[1]<-.041-q and abs(lip[2]-.024)<.00065 and q<.0003,
                still=r.speed('pack')<.02, released=r.distance('hand','pack')>.055)
