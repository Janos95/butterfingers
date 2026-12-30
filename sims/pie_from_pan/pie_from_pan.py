"""Source: https://hd-epic.github.io/ (dataset) | 60.4–77.3 s | Licence: CC BY-NC 4.0

HD-EPIC P01-20240203-152323, 60.4–77.3 s, first four transfers, CC BY-NC 4.0.
The cook has the spoon in hand from the start. In the film the other hand
holds the plate, here it rests beside the pan. Rigid pastry and nylon. At full size
the 110 px pastries span a 470 px tray. Assume 85 mm pies, 360 mm
tray. Spaces, spoon profile and weights inferred. Tray turned for
the robot, plate set down, pastry arranged in staggered rows.
"""
import numpy as np
from engine.materials import loose

REACH, RISE = 173, 72
START = (466,40,122,18)
LENGTH, WIDTH, HEIGHT = 360, 250, 54
WALL = 1.2
DIAM, TALL = 85, 34
PIES = [(573,52),(620,125),(478,125),(392,125),(478,-21),(392,-21),(620,-21)]
PAN = (.505,.052)
PLATE = (.51,-.225)
RADIUS = 128

a = np.radians(START[3])
scene = dict(
    title='Serve four meat pies on the dark plate with the black spoon. Leave all four filling side up, the other three in the baking tray and the spoon clear of the food.',
    task='pie_from_pan', exposure=.6, physics=dict(iterations=10,relax=4), holding=.020,
    objects=[
        dict(name='spoon',model=('roasting_black_spoon',dict(length=95,width=66,depth=15,thick=2,reach=REACH,rise=RISE)),
             at=(np.array(START[:3])/1000).tolist(),quat=[0,np.sin(a/2),0,np.cos(a/2)],**loose('plastic',.075)),
        *[dict(name=f'pie{i}',model=('pie',dict(d=DIAM,h=TALL)),at=[x*.001,y*.001,(WALL+.2)*.001],
               **loose('food',.085)) for i,(x,y) in enumerate(PIES)],
        dict(name='pan',model=('roasting_dish',dict(length=LENGTH,width=WIDTH,h=HEIGHT,wall=WALL,corner=33,flare=12)),
             at=[*PAN,.0001],**loose('metal',.68)),
        dict(name='plate',model=('dinner_plate_round',dict(d=2*RADIUS,h=24)),at=[*PLATE,.0001],**loose('glaze',.56)),
        dict(name='desk',model='pie_kitchen',at=[0,0,0])],
    views=[dict(eye=(1.168,-.21,.745),target=(.49,-.076,.041),fov=48),
           dict(eye=(.89,-.72,.82),target=(.49,-.04,.06),fov=47)])


def success(r):
    from scipy.spatial import cKDTree
    on_plate,in_tray=[],[]
    for i in range(len(PIES)):
        n=f'pie{i}'
        A,p=r.frame(n)
        centre=p+A[:,2]*TALL*.0005
        x,y,z=r.local(centre,'plate')*1000
        if np.hypot(x,y)<RADIUS-18 and 17<z<55 and r.tilt(n)<32:
            on_plate.append(n)
        x,y,z=r.local(centre,'pan')*1000
        if abs(x)<LENGTH/2-28 and abs(y)<WIDTH/2-28 and 10<z<HEIGHT:
            in_tray.append(n)
    pies=np.vstack([r.points('pie'+str(i)) for i in range(len(PIES))])
    tool=np.vstack([r.points(n) for n in ('spoon','hand','jaw_left','jaw_right')])
    return dict(served=len(on_plate)==4,remaining=len(in_tray)==3,
                level=max(r.tilt('plate'),r.tilt('pan'))<5,
                clear=cKDTree(pies).query(tool,distance_upper_bound=.025)[0].min()>.025,
                still=all(r.speed(n)<.02 for n in on_plate+in_tray+['plate','pan']))
