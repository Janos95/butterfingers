"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-12-05/Tue_Dec__5_17%3A37%3A01_2023/recordings/MP4/20252535.mp4 | 0.1–9.5 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

A pumpkin seed is picked off a stone counter with long metal tongs and dropped into a clear box. DROID TRI+52ca9b6a+2023-12-05-17h-37m-01s, .1 to 9.5 s, CC BY 4.0.

The tongs spring open and are held in the middle, so their six teeth move about twice as far as the jaws and lie 12 cm in front of them. A seed is 10 mm wide, 3 mm high and weighs .23 g: jaws closed to 19 to 20 mm hold it,
closed further by 1 to 2 mm it shoots away or turns on edge, less leaves it lying; two seeds between the same teeth push each other out. The hand hides the teeth in the outside picture, the seed lies between the teeth.
Measured in the 1280 x 720 picture at .2 s: six teeth, 14 mm apart, tongs 245 mm long and open by 18 degrees, seeds 10 x 17 mm, eleven of them, places of tongs, seeds and box.
Guesses: height of the seeds, weights, the spring (1.45 N m per radian).
STAND-INS: the bent sheet steel of the tongs is a hinge with a spring; the seeds in the box are one fixed heap. The first seed is taken in the film by feel, which one is not seen. The path is ours.
"""
import numpy as np
from engine.materials import loose

seeds = [(-85,43,12),(-83,63,-10),(-85,83,44),(-79,105,-31),(-94,125,18),
         (-99,55,-20),(-100,76,-6),(-99,97,31),(-111,114,-27),(-113,74,32),(-178,117,34)]
scene = dict(task='tongs_for_seed', floor=-.91, exposure=.58,
             title='Use the metal tongs to lift a white seed off the counter and drop it in the clear box of seeds',
             objects=[dict(name='tool',model='spaghetti_tongs',at=[0,-.130,0],yaw=np.degrees(.319/2),
                           **loose('metal',.062),joints=dict(right=dict(mass=.057,stiffness=1.45,rest=.427,
                                                                       friction=.002,damping=.018,mu=.5))),
                      dict(name='tub',model='seed_tub',at=[-.322,.085,0],**loose('plastic',.286)),
                      dict(name='desk',model='pasta_kitchen',at=[0,0,0])]+[
                          dict(name=f'pip{i}',model='ivory_seed',at=[x*.001,y*.001,0],yaw=a,**loose('food',.00023))
                          for i,(x,y,a) in enumerate(seeds)],
             views=[dict(eye=(.21,-.53,.45),target=(-.147,.025,.02),fov=57),
                    dict(eye=(-.49,-.46,.33),target=(-.12,.025,.01),fov=63)])


def success(r):
    for i in range(len(seeds)):
        name=f'pip{i}'
        p=r.points(name,'tub')
        if not (abs(p[:,0]).max()<.089 and abs(p[:,1]).max()<.064 and .021<p[:,2].min()<.051
                and r.speed(name,.2)<.025):
            continue
        # At least 50 ms carried in the comb, high enough to clear the rim.
        track=r.track(name)[:,:3]
        carried=0
        for j in np.flatnonzero(track[:,2]>.057):
            a,b=(r.local(track[j],n,j) for n in ('tool','tool/right'))
            if (abs(a[0])<.011 and abs(b[0])<.011 and .162<a[1]<.254 and -.004<a[2]<.019
                    and r.angle('tool/right',j)<5 and r.distance('hand',name,j)>.045):
                carried+=1
        if carried>=5 and r.distance('tool',name)>.08 and r.distance('hand',name)>.06:
            return dict(transferred=True)
    return dict(transferred=False)
