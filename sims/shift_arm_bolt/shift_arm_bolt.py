"""Source: https://holoassist.github.io/ (dataset) | 301.5–328 s | Licence: CDLA-Permissive-2.0

HoloAssist, CDLA-Permissive-2.0.

R061-15July-ATV, 301.5–328 s. At native 896×504 the thumb is about 35 px
wide. With an 18 mm thumb that gives 10 mm across the 19 px hex, 16 mm
for the 32 px washer and 49 mm to the pivot 95 px away. The bolt falls at
318 s. R192-24Oct-ATV shows the successful removal with two hands. Near
304 s the stud is about 10 × 29 px against 18 px across the head. The
washer measures about 34 px OD, 13 px ID. This suggests M6 × 16 mm and
a 6.5 mm washer bore. Neither the 1 mm pitch and 0.15 mm radial thread
play (metric model) nor the exact remaining engagement (estimated at four
turns from about eight seconds of grips) is visible.

Own Franka path. Pause before each grip and after withdrawing. Keep the
washer loose, as it can slide along the stud during withdrawal.
"""
import numpy as np
from engine.materials import loose

Q = [-.70710678,0,0,.70710678]
scene = dict(
    title='Unscrew the loosened shift arm bolt and take it out. Keep hold of it without dropping it.',
    task='shift_arm_bolt',metric_contacts=True,exposure=.6,
    objects=[
        dict(name='bolt',model='atv_shiftbolt',at=[.000006,-.01205,.210592],
             quat=[.699321,.000999,.000322,-.714808],**loose('metal',.006)),
        dict(name='washer',model='atv_washer',at=[.000008,-.009791,.21032],
             quat=[.699537,.002203,-.000955,-.71459],**loose('metal',.002)),
        dict(name='bore',model=('metric_nut',dict(height=.012,flats=.017,play=.00015,sectors=24)),
             at=[0,0,.211],quat=Q,thread_fixed=True),
        dict(name='motor',model='atv_linkage',at=[0,0,.211],quat=Q),
        dict(name='bench',model='atv_bench',at=[0,0,0])],
    views=[dict(eye=(.215,-.375,.369),target=(0,0,.21),fov=41),dict(eye=(-.205,-.375,.305),target=(0,0,.21),fov=42)])


def success(r):
    angles = np.unwrap([np.arctan2(-R[2,0],R[0,0]) for R in
                        (r.frame('bolt',i)[0] for i in range(len(r.states)))])
    out = np.flatnonzero(r.track('bolt')[:,1]<-.024)
    caught = bool(len(out)) and all(np.linalg.norm(r.local(r.track('bolt')[i],'hand',i))<.035
                                    for i in range(out[0],len(angles)))
    # Four turns sit in the bore on paper; the last, chamfered one lets go after 2.9 (a model's try, 28 December).
    return dict(unscrewed=bool(len(out)) and angles[out[0]]-angles[0]<-5*np.pi,
                clear=r.points('bolt')[:,1].max()<-.009,
                kept=caught and r.states[-1,r.index('hand'),13]<.016)
