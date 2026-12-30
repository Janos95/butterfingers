"""Source: https://huggingface.co/datasets/TacVerse/xtac-umi-g1-insert-locating-pin-a (dataset) | 0.1–104 s | Licence: CC BY-SA 4.0

TacVerse/xtac-umi-g1-insert-locating-pin-a episode 0, 0.1–104 s (CC BY-SA 4.0).
Own single-arm path. Estimate from head and right wrist 11,47,77 s and TCP
displacements between the pickups. Two 20 mm and one 14 mm post, pin stock
about 1/5 the post diameter, holes about 1/4. Depth and yaw less certain.
Rigid paired legs (no spreading in this task), masses from steel volume.
The recording uses two XTaC hands for regrips and to move and steady each post.
Here the Franka takes the middle pin first, then the near one, then the short
one and threads each in place. No two-hand replay. Idle and 25 mm off fail.
Proof passes with 28 ten-second pauses, no overflow, 114 ticks/s.
"""
import numpy as np
from engine.materials import loose

# mm and degrees, from the centre of the bench
posts = [(440,87,32,10,54,2.65),(416,21,147,10,54,2.65),(493,33,48,7,53,2.1)]
pins = [(389,-151,119,2,47),(394,-119,119,2,47),(408,-123,59,1.5,36)]
items = []
for i,(x,y,a,r,h,b) in enumerate(posts):
    items.append(dict(name=f'bolt{i}', model=('cotter_bolt',dict(r=r/1000,h=h/1000,bore=b/1000)),
                      at=[x/1000,y/1000,.00005], yaw=a, **loose('metal',.138 if i<2 else .067)))
for i,(x,y,a,r,l) in enumerate(pins):
    items.append(dict(name=f'pin{i}',model=('split_pin',dict(r=r/1000,length=l/1000)),
                      at=[x/1000,y/1000,r/1000+.00005],yaw=a,**loose('metal',.0054 if i<2 else .0024)))
scene = dict(title='Slide a split pin through each of the three upright bolts so the tip sticks out the other side. Leave all three standing and let go.',
             task='three_cotters',clearance=.6,start_over='path first',
             objects=items+[dict(name='table',model='cotter_bench',at=[0,0,0])],
             views=[dict(eye=(.04,-.28,.37),target=(.44,-.02,.02),fov=52),dict(wrist=True)])


def success(r):
    def through(i,j):
        bolt,pin = f'bolt{i}',f'pin{j}'
        R,t = r.frame(pin)
        a,b = r.local(np.array([t,t+R[:,0]*pins[j][4]/1000]),bolt)*1000
        radius,h,bore = posts[i][3:]
        if min(a[0],b[0]) > -radius or max(a[0],b[0]) < radius:
            return False
        for x in (-radius+1,radius-1):
            p = a+(b-a)*((x-a[0])/(b[0]-a[0]))
            if np.linalg.norm(p[1:]-[0,h-8]) > bore:
                return False
        return True
    return dict(**{f'through{i}':any(through(i,j) for j in range(3)) for i in range(3)},
                standing=all(r.tilt(f'bolt{i}')<10 for i in range(3)),
                still=all(r.speed(o['name'])<.03 for o in items),
                released=all(np.linalg.norm(r.points(f'pin{i}','hand'),axis=1).min()>.03 for i in range(3)))
