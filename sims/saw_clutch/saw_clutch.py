"""Source: https://archive.org/details/Hortykim-PeriodicMaintenanceOfAChainsaw119-2 | 500–527 s | Licence: CC BY 2.0

Clutch of a chain saw put together from five loose parts: needle bearing, drum, sprocket, washer, spring clip.

Film: "Periodic Maintenance of a Chainsaw" (Hortykim, archive.org Hortykim-PeriodicMaintenanceOfAChainsaw119-2, CC BY 2.0), about 500-527 s: bearing 501, drum 503-509, sprocket 512-514, washer 515-516, clip set half on 517-518 and pressed home 521-526.
There the person first puts the drum on without the bearing and has to take it off again.
From the picture, against the 76 mm drum: sprocket 34.5 mm, washer 26 mm, clip 16 mm. Guessed: washer 2 mm and clip 1 mm thick, heights of shaft and hub, all masses, how stiff the oil pump's wire turns.
Looks right and is wrong: the drum stands 2 mm high when its notch misses the wire, and sprocket and washer still go on, but then the washer covers the groove; the bearing forgotten (the drum hides the place); the clip set on but only half in.
Stand-ins: the clip's two arms are stiff and turn on spring hinges, 4 g each (a real clip weighs about 1 g and is one bent sheet); it lies on a small magnet, as thin parts do in a workshop, so that fingers can take it; the needles are fixed in their cage;
the clip is pressed home with closed fingers instead of pliers; the thread end of the shaft and the chain are left out."""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

HIGH, ARM, FACE, HUB_TOP = .078, -115., .0215, .0375      # floor of the clutch's well above the bench; where the pump's wire points, degrees; under the drum's face and end of its hub, above the well's floor
LAID = dict(needle=(-.150, -.150), drum=(-.080, -.175), rim=(.010, -.150), washer=(.065, -.150), clip=(.130, -.150))    # where the parts lie on the bench, m


def turned(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return mat_quat(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])).tolist()


scene = dict(
    title='Put the clutch of the chain saw together again; the saw lies on its side and the five parts lie on the bench in front of it. When it is done, all five sit on the bare shaft: the small needle bearing at the foot of the shaft, inside the hub of the drum; '
          'the big clutch drum all the way down, which needs the one notch in its lower edge to take the thin wire arm at the bottom of the well (it drives the oil pump); the toothed sprocket on the splines of the hub, flat on the drum; '
          'the round washer on the end of the hub; and above the washer the spring clip, pushed all the way into the groove of the shaft, so that nothing can come off. Then let go', task='saw_clutch', exposure=1.6, floor=-.85,
    objects=[
        dict(name='needle', model='needle_cage', at=[*LAID['needle'], 0], **loose('metal', .005)),
        dict(name='drum', model='clutch_drum', at=[*LAID['drum'], -.0015], quat=turned(-40.), **loose('metal', .20)),
        dict(name='rim', model='rim_sprocket', at=[*LAID['rim'], 0], quat=turned(12.), **loose('metal', .032)),
        dict(name='washer', model='clutch_washer', at=[*LAID['washer'], 0], **loose('metal', .007)),
        dict(name='clip', model='clutch_spring_clip', at=[*LAID['clip'], .006], quat=turned(90.), **loose('metal', .003), joints={a: dict(mass=.004, friction=0., damping=1e-4, mu=.3, stiffness=.25) for a in ('left', 'right')}),
        dict(name='magnet', model='small_block', at=[*LAID['clip'], 0]),
        dict(name='saw', model=('chain_saw', dict(bare=True)), at=[0, 0, HIGH], joints=dict(pump=dict(mass=.015, friction=.08, damping=.002, mu=.2, angle=ARM))),
        dict(name='bench', model='wooden_work_bench', at=[-.04, .03, 0]),
        dict(name='room', model=('round_table_room', dict(high=.85, half=2.0, wall=((.45, .45, .43), (.60, .58, .53)))), at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.16, -.36, .36), target=(-.01, -.02, HIGH), fov=42), dict(eye=(.25, -.35, .30), target=(0, 0, HIGH), fov=42)],
)


def success(r):
    at = {n: r.frame(n)[1]-[0, 0, HIGH] for n in ('needle', 'drum', 'rim', 'washer', 'clip')}
    level = {n: r.frame(n)[0][2, 2] for n in at}
    on = {n: float(np.hypot(*at[n][:2])) < .0012 and abs(level[n]) > np.cos(np.radians(3)) for n in at}
    return dict(bearing_inside=on['needle'] and abs(float(at['needle'][2]-FACE-(0 if level['needle'] > 0 else .0098))) < .0008, drum_all_the_way_down=on['drum'] and abs(float(at['drum'][2])) < .0009,
                sprocket_on_drum=on['rim'] and FACE+.0015 < at['rim'][2]-(0 if level['rim'] > 0 else .0075) < FACE+.0045, washer_on_hub=on['washer'] and abs(float(at['washer'][2]-HUB_TOP-(0 if level['washer'] > 0 else .0020))) < .0008,
                clip_in_groove=on['clip'] and HUB_TOP+.0015 < at['clip'][2]-(0 if level['clip'] > 0 else .0010) < HUB_TOP+.0028 and max(abs(r.angle(f'clip/{a}')) for a in ('left', 'right')) < 2.5,
                still=max(r.speed(n) for n in at) < .02, released=min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n in at) > .01, drum_high_mm=1e3*float(at['drum'][2]), clip_off_mm=1e3*float(np.hypot(*at['clip'][:2])))
