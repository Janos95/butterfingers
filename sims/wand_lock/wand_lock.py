"""Source: https://hd-epic.github.io/ (dataset) | 701.1–704.6 s | Licence: CC BY-NC 4.0

HD-EPIC P02-20240211-111822, 701.1–704.6 s, CC BY-NC 4.0.
Own path with the two pieces held upright. The interior is hidden in the film.
Estimated six-lobed drive, opposed bayonet channels, 48 mm neck and 30 degree turn.
No cord or powered blade motion.
"""
import numpy as np

scene=dict(title='Fit the red motor onto the blender wand in your other hand and turn it until both lugs lock under the collar.',
           hands=2,holding=.048,head=[0,-.56,.56],task='km6_7',
           objects=[dict(name='wand',model='steel_wand',at=[-.036,0,.289],mass=.205,friction=.66),
                    dict(name='motor',model='wand_motor',at=[.043,-.018,.344],yaw=-19,mass=.42,friction=.62),
                    dict(name='table',model='table',at=[0,-.19,0]),dict(name='room',model='room',at=[0,0,0])],
           views=[dict(eye=(.08,-.63,.5),target=(0,0,.28),fov=47),
                  dict(eye=(-.05,-.247,.39),target=(0,0,.292),fov=43)])


def success(r):
    a,p=r.frame('wand')
    b,q=r.frame('motor')
    gap=a.T@(q-p)
    rot=a.T@b
    turn=np.degrees(np.arctan2(rot[1,0],rot[0,0]))
    drive=r.angle('wand/drive')
    return dict(seated=np.linalg.norm(gap[:2])<.00085 and -.0002<gap[2]<.0011 and rot[2,2]>.999,
                locked=27<turn<33, meshed=abs((drive-turn+30)%60-30)<5, turn=turn, drive=drive, height=gap[2])
