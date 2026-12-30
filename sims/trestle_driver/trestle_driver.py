"""Source: https://huggingface.co/datasets/freddie007/GigaHands (dataset) | 0.5–2.7 s | Licence: CC BY-NC 4.0

GigaHands p035-tool 035, 0.5–2.7 s, CC BY-NC 4.0.
Camera 007_cam1 and 025_cam0. Ends before turning (036). The stand
is braced by the other hand. Fixed stand and seated screws, omitted
tools outside the approach. Own Franka, holding the side arm.
025 shows ~190 px top and ~26 px hexagons at 46 px spacing (assume
32 mm pitch from fingers). 034 side view shows cross, slot and socket
ends. Assume 95 mm overall, 12 mm cross with 3.4 mm ribs. Recess depth
8.5 mm and .4 mm side play, material and mass estimated.
"""
import numpy as np
from engine.materials import loose
from engine.compile import mat_quat


def turn(yaw,lean):
    a,b=np.radians([yaw,lean])
    c,s=np.cos(a),np.sin(a)
    u,v=np.cos(b),np.sin(b)
    return np.array([[c,-s*u,s*v],[s,c*u,-c*v],[0,v,u]])


scene=dict(task='trestle_driver',holding=.012,clearance=.4,start_over='path first',exposure=.69,
    title='Fit the cross tip of the grey tool all the way into the middle screw on the red stand. The tool should be upright.',
    objects=[
        dict(name='tool',model='trestle_screwdriver',at=[-.043,-.025,.137],quat=mat_quat(turn(32,23)).tolist(),**loose('plastic',.019)),
        dict(name='stand',model='trestle',at=[0,0,0]),
        dict(name='table',model='work_table',at=[0,0,0]),
        dict(name='room',model=('loft',dict(x0=-2.,x1=2.,y0=-2.,y1=1.)),at=[0,0,-.75])],
    views=[dict(eye=(.205,-.29,.307),target=(-.012,0,.113),fov=34),
           dict(eye=(-.229,-.231,.335),target=(0,0,.108),fov=39)])


def success(r):
    R,t=r.frame('tool')
    return dict(in_middle=np.linalg.norm(t[:2])<.00068,
                down=abs(t[2]-.0855)<.0008, upright=R[2,2]>np.cos(np.radians(4)),
                still=r.speed('tool')<.02)
