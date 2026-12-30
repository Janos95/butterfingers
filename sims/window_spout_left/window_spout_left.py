"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-09/Tue_Jan__9_13%3A39%3A58_2024/recordings/MP4/20252535.mp4 | 0–1.517 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID TRI+52ca9b6a+2024-01-09-13h-39m-58s, CC BY 4.0.

White double sink under the window, later than window_mixer_close.
The hand stays open. Nozzle from (.473,-.172,.282) to (.573,.030,.280)
by frames 19 and 88. Pivot (.722,-.176) from the ends of the mounting
plate. About 53 degrees of swivel. Estimated stops at either side along
the back of the sink. Room views disagree by 5 mm at the nozzle.
Cutlery and empty water bottle omitted. Cans and soap approximate.
"""
from models.scenes.robot_views import arm, views
from engine.materials import hinge, loose

NAME = 'window_spout_left'
scene = dict(
    title='Swing the tap spout from above the cans over to the other basin',
    task=NAME, exposure=.2, real={'sink/spout': 53},
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.085, full=True, points=.005))),
    objects=[
        dict(name='sink', model='window_spout', at=[.722,-.176,.175],
             joints={'spout': hinge(.34,.235,'stiff')}),
        dict(name='stand', model=('robot_stand',dict(ground=-.709)), at=[0,0,0]),
        dict(name='can', model='tall_can', at=[.341,-.153,-.0032],
             quat=[0,1,0,1], **loose('metal',.03)),
        dict(name='other', model='tall_can', at=[.443,-.193,-.0032],
             quat=[1,0,0,1], **loose('metal',.03)),
        dict(name='drink', model='tall_can', at=[.356,-.321,-.0357], **loose('metal',.03)),
        *[dict(name=f'soap{i}', model='soap_pump', at=[x,y,.1713],
               **loose('plastic',.28)) for i,(x,y) in enumerate(((.591,.470),(.470,.476)))],
    ], views=views(NAME))


def success(r):
    part = 'sink/spout'
    q = r.angle(part)
    # At 51 degrees the outlet centre clears the divider by 31 mm.
    return dict(over_other_basin=q > 51, still=abs(q-r.angle(part,-min(30,len(r.states)))) < 1,
                swivel_deg=q)
