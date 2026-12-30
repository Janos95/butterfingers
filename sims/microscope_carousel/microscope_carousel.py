"""Source: https://commons.wikimedia.org/wiki/File:Scanning_Electron_Microscope_%28SEM%29_tutorial_and_demonstration.webm | 571.9–577.4 s | Licence: CC BY 3.0

Magnus Hummelgård, CC BY 3.0, Wikimedia Commons
Scanning Electron Microscope (SEM) tutorial and demonstration, 571.9–577.4 s.
After the handoff, the holder is held level by the rim above the extended
stage. Own Franka path. Estimated from strip diameter ~44 px taken as 50 mm,
plate ~8 px, underside ~5 px, sideways travel about half a diameter.
Bronze shoe and rail are inferred from the underside and motion. Section,
.15 mm side play, .2 mm vertical play, stop, masses, friction and housing
depth are estimates. Simplified fixed stage motors, door and chamber face.
"""
import numpy as np
from engine.materials import loose

scene = dict(
    title='Slide the round sample holder onto the rail on the microscope stage all the way to the stop. Release it and move the hand away.',
    task='microscope_carousel', holding=.05, start_over='path first', clearance=.15, exposure=.6,
    objects=[
        dict(name='holder', model='microscope_carousel', at=[0,-.027,.169], **loose('metal',.067)),
        dict(name='stage', model='microscope_stage', at=[0,0,0]),
        dict(name='table', model='work_table', at=[0,0,0]),
        dict(name='room', model=('loft',dict(x0=-2.,x1=2.,y0=-2.,y1=1.)), at=[0,0,-.75]),
    ],
    views=[dict(eye=(.32,-.077,.256),target=(0,-.012,.15),fov=36),
           dict(eye=(-.31,.045,.28),target=(0,-.012,.15),fov=39)])


def success(r):
    R, t = r.frame('holder')
    ends = np.array([[x,y,0] for x in (-.012,.012) for y in (-.012,.012)])
    error = ends @ R.T + t - (ends if R[0,0] >= 0 else -ends) - [0,0,.15]
    return dict(engaged=R[2,2] > 0 and np.max(abs(error[:,[0,2]])) < .00055,
                home=np.max(abs(error[:,1])) < .001,
                released=r.distance('hand','holder') > .045, still=r.speed('holder') < .015)
