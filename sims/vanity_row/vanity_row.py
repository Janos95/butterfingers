"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0025/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=7964.720,7989.400 | 7964.720–7989.400 s | Licence: CC BY 4.0

HiFi-UMI-2K hifi4_arrange_the_cosmetics_neatly_on_the_dressing_table__0025_504 (CC BY 4.0).
25 Hz glove motion with head 580 mm above top and lean (.027,-.002), expressed in
table axes (turn -103 degrees). Widths from held gaps at 4.35, 9.05, 13.6 and
19.4 s. Shelf 93 mm above desk by lowest lip-grip jaw. Heights estimated
from wrist side views. Frame at 23.625 s (640 x 512) centres (254,111),
(292,102),(321,97),(342,90). 30 px square, 22 px circle give .39 px/mm.
Successive pitches ~100,75,56 mm. Clear gaps ~33,35,39 mm. Principal axes
within ~8 degrees of perpendicular to the row. Pencil ~50 px, lipstick 31.
The row is judged relative to itself. Furniture decoration omitted.
"""
import numpy as np
from engine.materials import loose

ITEMS = [('compact','vanity_compact',356,-310,0,.0,.074),
         ('shadow','eyeshadow_case',529,102,0,28.,.036),
         ('lipstick','vanity_lipstick',636,-87,93,7.,.031),
         ('pencil','eyeliner',543,-220,0,30.6,.008)]
scene = dict(
    title='Arrange the square compact, round eyeshadow, lipstick and pencil in that order in one straight row on the desktop. Keep both compacts face up, leave at most 5 cm between neighbours and align the lipstick and pencil within 15 degrees of perpendicular to the row, then move your hand away',
    task='hifi4_arrange_the_cosmetics_neatly_on_the_dressing_table__0025_504', exposure=.53,
    objects=[dict(name=n,model=m,at=[x*.001,y*.001,z*.001+.0001],yaw=a-90,**loose('plastic',mass))
             for n,m,x,y,z,a,mass in ITEMS]+[dict(name='vanity',model='vanity_cosmetics',at=[0,0,0])],
    views=[dict(eye=(.03,-.38,.79),target=(.46,-.045,.035),fov=52),
           dict(eye=(.15,.38,.69),target=(.47,-.06,.04),fov=56)])


def success(r):
    names=[o[0] for o in ITEMS]
    pts=[r.points(n) for n in names]
    centres=np.array([(p.min(0)+p.max(0))[:2]/2 for p in pts])
    along=centres[-1]-centres[0]
    along/=max(np.linalg.norm(along),1e-8)
    lateral=centres@[-along[1],along[0]]
    edges=[p[:,:2]@along for p in pts]
    gaps=np.array([b.min()-a.max() for a,b in zip(edges,edges[1:])])
    return dict(row=np.ptp(lateral)<.016, ordered=np.all(gaps>=-.001), close=np.max(gaps)<=.05,
                aligned=all(abs(r.frame(n)[0][:2,1]@along)<np.sin(np.radians(15)) for n in names[2:]),
                on_desk=all(abs(p[:,2].min()) < .002 and p[:,2].max()<.035 for p in pts),
                faces_up=all(r.tilt(n)<10 for n in names[:2]),
                clear=min(np.linalg.norm(p-r.frame('hand')[1],axis=1).min() for p in pts)>.06,
                still=all(r.speed(n)<.025 for n in names))
