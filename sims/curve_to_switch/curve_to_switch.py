"""Source: https://www.youtube.com/watch?v=VckL7l_QXy4 | 36–43 s | Licence: CC BY

PIKO Spielwaren GmbH, presentation of set #59014
https://www.youtube.com/watch?v=VckL7l_QXy4 36–43 s (CC BY).
https://www.piko-shop.de/is.php?id=37847 page 1: 55412, R422 with roadbed.
Native 1920 x 1080 at 36.5 s, crop origin (705,345). Rail tops y84
and 187 at x370. Use H0 gauge 16.5 between inner faces and .9 heads,
5.92 px/mm. Tie pitch 44, joiner projects 41 px beyond rail at x403,
tab to x455. Ballast width foreshortened (ties span 177 px, assume
31 mm), shoulder estimated 38. At 38.5 s rail height ~14 px. Sleeve
inside obscured: foot 1.56 wide, .35 high with .24 side, .21 above,
tab give .45 inferred. One arm, board-mounted turnout for holding hand.
STAND-INS: spring slides for flexible roadbed clips, no plastic collapse
of metal lips. Fixed switch blades and approximate diverging route.
"""
import numpy as np
from engine.materials import loose

spring = dict(mass=.00045,stiffness=1100.,rest=-.00004,damping=.4,friction=.01,mu=.25)
scene = dict(task='curve_to_switch',holding=.038,exposure=.49,
             title='Connect the curved track to the nearer end of the switch with both rails fully clipped into their sleeves and no gap. Move the gripper well clear of the joint.',
             objects=[dict(name='curve',model='curved_track',at=[.025,-.049,.013],yaw=-9,
                           **loose('plastic',.061),joints=dict(tongue=spring)),
                      dict(name='switch',model='railway_switch',at=[0,0,0],joints=dict(tongue=spring)),
                      dict(name='board',model='railway_layout',at=[0,0,0])],
             views=[dict(eye=(.34,-.135,.35),target=(.006,-.025,0),fov=57),
                    dict(eye=(.1,-.38,.46),target=(.02,-.03,0),fov=54)])


def success(r):
    rot,p = r.frame('curve')
    # Check both rail feet at both ends of the overlap, including lift.
    tests = []
    for x,s in [(-.0087,1),(.0087,-1)]:
        for y in (0.,s*.0067):
            foot = np.array([x,y,.00746])
            tests.append(p+rot@foot-foot)
    e = np.abs(tests).max(axis=0)*1000
    return dict(in_sleeves=e[0]<.24 and e[2]<.21,no_gap=e[1]<.38,
                clips=all(abs(r.angle(b+'/tongue')) < .00015 for b in ('switch','curve')),
                still=r.speed('curve')<.006,released=r.distance('hand','curve') > .14,
                side_mm=e[0],gap_mm=e[1],height_mm=e[2])
