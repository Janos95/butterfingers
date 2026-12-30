"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-01/Wed_Nov__1_11%3A16%3A51_2023/recordings/MP4/28451778.mp4 | 0.5–8.78 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pull the striped belt out of one barrier post and hang its clip in the slot of the other. DROID TRI+52ca9b6a+2023-11-01-11h-16m-51s (CC BY 4.0), 2 to 35 s, end seen from both outside cameras; the first try of the
person misses and needs a new grip.

Models and reel in belt_post.py. Sizes from the same room's posts (.90 m high, foot .33 m) and from the web against the 64 mm pole (50 mm wide). GUESSES:
clip (T of 16 x 5 mm on a neck of 5 mm), slot (18 x 7 mm, mouth 7 mm: 1 mm of play on every side), the outlet's two cheeks, pull of the spring (3 N), weights (6.5 kg a post). STAND-IN: the winding inside the post is computed,
not meshed, so the stripes stretch a little while the belt runs out; the pull of the short parked tail is only roughly right.
"""
import numpy as np

from engine.materials import loose,SHEETS
from engine.strands import webbing

R=.022
LAYER=.0008
TAIL=.042


def assembly(turns=0., stations=12, torque=.054, ea=400.):
    """Use ready or installed for the two-post scene with an outlet.
    A number releases the clip at the given payout on an unobstructed bench.
    None is the separate receiver-load test with a bare outlet.
    """
    mouth = turns in ('ready','installed')
    seated = turns is None or turns=='installed'
    parked = turns=='ready'
    distance = .022 if parked else .7075
    height = .08805 if turns=='installed' else .09005
    q=35. if seated else (-.9 if parked else turns*2*np.pi)
    if seated or parked:
        for _ in range(6):
            r=R-LAYER*q/(2*np.pi)
            q+=(distance/(1+(torque+.00005*q)/(r*ea))-(TAIL+R*q-LAYER*q*q/(4*np.pi)))/r
    span=TAIL+R*q-LAYER*q*q/(4*np.pi)
    if seated or parked: span=distance
    # Set up the same stations over the exposed portion for each release.
    path=np.linspace([.812,0,.12005],[.812-span,0,height+.03],stations+1)
    material=dict(SHEETS['paper'],weight=.60,along=ea/.05,across=8000.,both=0.,
                  shear=900.,bend=(.0002,.0001),half=.000325,core=.0002,
                  mu=.25,crease=0.,firm=1.5e3)
    band=webbing('stripe',path,[0,0,1],TAIL,.05,material,lanes=2,
                 sewn={'right':[0],'clip':[-1]})
    flat,tri=band['net'][:2]
    yellow=(flat[tri].mean(axis=1) @ [1./TAIL,20.]*4//1)%2
    band['colour']=np.where(yellow[:,None],[.98,.82,.06],[.045,.045,.05])
    # An approximately constant torque spring. The return stop leaves 17 mm at the mouth.
    hub=dict(mass=.105,stiffness=.00005,rest=-torque/.00005,damping=.002,friction=.001,
             limits=[-1.15,62.8],q0=q)
    return dict(title='reel',task='',views=[],sheets=[band],reel=dict(hub='right/hub',outer=R,layer=LAYER),
                objects=([dict(name='left',model=('belt_post',dict(source=False)),at=[.04,0,-.71995],
                               **loose('rubber',6.5))] if seated or parked else [])+[
                    dict(name='right',model=('belt_post',dict(source=True, mouth=True) if mouth else dict(source=True)),at=[.84,-.022,-.71995],
                         **loose('rubber',6.5),joints=dict(hub=hub)),
                    dict(name='clip',model='belt_buckle',at=[.786-span,0,height],**loose('plastic',.026)),
                    dict(name='floor',model='belt_bench',at=[0,0,-.72])])


scene = assembly('ready', 8)
scene.update(
    title='Pull the striped belt out of its yellow post and hang the black clip at its end in the slot of the other post, so that the belt spans the two standing posts with the hand away from it',
    task='barrier_belt_to_post', exposure=1.6, physics=dict(substeps=5, searches=5),
    views=[dict(eye=(.40, .82, .56), target=(.41, 0, .07), fov=57), dict(eye=(.02, -.51, .84), target=(.39, 0, .10), fov=64)],
)

next(o for o in scene['objects'] if o['name'] == 'left')['model'] = 'belt_receiver'
scene['sheets'][0]['strip'] = dict(                      # every value written out: rewind.py takes it over from paper, and as paper is now the belt flies apart
    strip=True, woven=True, weight=.60, along=8000., across=8000., both=0., shear=900., lock=0., bend=(.0002, .0001), poisson=.2, slow=0., bends=0., stuck=0., rub=(0., 0., 0.), grow=0., fold=0., half=.000325, core=.0002, firm=1.5e3,
    side=1e8, mu=.25, crease=0.)
scene['objects'][-1] = dict(name='room', model=('piggy_room', dict(ground=-.72)), at=[0, 0, 0])          # in place of the bare floor


def success(r):
    R, t = r.frame('clip')
    tongue = np.array([[x, y, z] for x in (-.0025, .0025) for y in (-.008, .008) for z in (0, .060)]) @ R.T+t
    p = r.local(tongue, 'left')
    return dict(in_slot=bool(np.all((p[:, 0] > .0332) & (p[:, 0] < .0418) & (abs(p[:, 1]) < .0092))), down=bool(.8045 < p[:, 2].min() < .810 and p[:, 2].max() < .871),
                standing=max(r.tilt('left'), r.tilt('right')) < 8, apart=np.linalg.norm(r.frame('left')[1]-r.frame('right')[1]) > .34, let_go=np.linalg.norm(r.local(t+R @ [.018, 0, .03], 'hand')) > .05,
                still=r.speed('clip') < .05, bottom_mm=1e3*p[:, 2].min(), x_mm=1e3*p[:, 0].mean(), y_mm=1e3*p[:, 1].mean())
