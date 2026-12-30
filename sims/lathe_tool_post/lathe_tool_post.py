"""Source: https://tube-enseignement-professionnel.apps.education.fr/w/a2LhkWxg6TDunijHNKd5eV | 40–60 s | Licence: CC BY-NC

Put a quick-change tool post together on a lathe: post into the T-slot of the slide, clamp round the post, tool holder onto post and clamp. Video: PeerTube tube-enseignement-professionnel.apps.education.fr, a2LhkWxg6TDunijHNKd5eV (CC BY-NC), 40 to 60 s.

All parts stand on the bench, as in the film (Multifix kind, 40 teeth of 9 degrees each). The steps build on each other:
1. the post is lifted by its collar; its bolt then drops 16 mm and the foot hangs out below; the foot goes into the T-slot from the front end, turned along it, with the post 0 to 3 mm above the slide, and back until the post stands on the slide. Set down from above the foot stays in the pocket under the post and all looks nearly right: only the nut is too high;
2. the clamp goes down over the post, 1.5 mm of air all round, with its opening to the front;
3. the holder goes down on the front: eight teeth and the two rods of the loose clamp must fit at once.
Read off full-size frames against the stamped length of 75 mm (+- 7 %): post 80 across and 65 high, holder 60 high, rods 6, band 3, slots 12 wide with a round well at their end. Air: .2 mm at each flank of the teeth, .5 mm round each rod, 1 mm beside the foot.
STAND-IN: the bolt does not turn in the post (in the film the second hand steadies its foot). Left out: tightening the nut with the spanner, so the post stays loose in its slot; the tool in the holder; the key that tightens the clamp afterwards. Guesses: depth of slot and teeth, way of the bolt, weights 2.2, .5 and 1.0 kg.
Hidden: the foot under the post, the slot under it; teeth and bores at the back of the holder.
"""
import numpy as np

from engine.materials import loose

TABLE, SLIDE, POST, FRONT = .74, .0602, .065, -.050           # bench top; the slide's height; the post's; where the slide ends in front (y)
O = np.array([0, 0, TABLE+SLIDE])
TURRET, CLAMP, HOLDER = np.array([-.165, -.060, TABLE+.0002]), np.array([.185, .115, TABLE+.0002]), np.array([.215, -.070, TABLE+.0002])
YAWS = -60., -50., -70.
scene = dict(
    title='Put the tool post together on the slide of the lathe: the toothed post stands flat at the open end of the slots, with the foot of its bolt in one of them; the open clamp lies round it, down on the slide; the tool holder is slid all the way down onto the teeth, square to the end of the slide, with both rods of the clamp in the holes at its back', task='lathe_tool_post', exposure=1.25, floor=0.,
    objects=[
        dict(name='post', model='lathe_turret', at=TURRET.tolist(), yaw=YAWS[0], **loose('metal', 1.9), joints={'bolt': dict(mass=.3, friction=.3, damping=.5, mu=.4)}),
        dict(name='clamp', model='lathe_clamp', at=CLAMP.tolist(), yaw=YAWS[1], **loose('metal', .5)),
        dict(name='holder', model='tool_post_holder', at=HOLDER.tolist(), yaw=YAWS[2], **loose('metal', 1.0)),
        dict(name='slide', model='lathe_slide', at=O.tolist(), yaw=-90),
        dict(name='bench', model='lathe_bench', at=[.02, .10, TABLE]),
        dict(name='room', model='lathe_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.10, -.60, 1.24), target=(.02, -.02, .80), fov=45), dict(eye=(-.30, -.50, 1.24), target=(.02, -.02, .80), fov=45)],
)
RODS = .046*np.array([[np.cos(a), np.sin(a), 0] for a in np.radians([42, -42])])
SLOTS = 0., .040                                         # x of the two slots


def success(r):
    (P, p), (B, b), (C, c), (H, h) = r.frame('post'), r.frame('post/bolt'), r.frame('clamp'), r.frame('holder')
    up = np.cos(np.radians(1.5)); yaw = lambda M: np.degrees(np.arctan2(M[1, 0], M[0, 0]))
    foot, d = b-p, h-p-[0, 0, POST-.060]
    beside = min(abs(p[0]-x) for x in SLOTS)
    turned = (yaw(H)-yaw(P)+4.5) % 9-4.5                 # beside the next tooth
    gap = max(np.linalg.norm((H.T @ (C @ q+c-h))[:2]-q[:2]) for q in RODS)
    away = min(np.linalg.norm(H.T @ (r.frame('hand')[1]-h)-[.05, 0, .045]), np.linalg.norm(r.frame('hand')[1]-p-[0, 0, .1])+.02)
    return dict(post_on_the_slide=abs(p[2]-O[2]) < .001 and P[2, 2] > up, foot_in_the_slot=beside < .003 and foot[2] < .003, at_the_front=.036 < p[1]-FRONT < .066,
                clamp_down=abs(c[2]-O[2]) < .0015 and C[2, 2] > up, clamp_around=np.hypot(*(c-p)[:2]) < .0025, holder_down=abs(d[2]) < .001 and H[2, 2] > up,
                in_the_teeth=np.hypot(*d[:2]) < .0009 and abs(turned) < 1.5, straight=abs((yaw(H)+90+180) % 360-180) < 5, both_rods_in=gap < .0015,
                still=max(r.speed(k) for k in ('post', 'clamp', 'holder')) < .02, let_go=away > .05 or r.released('post', 'clamp', 'holder', hands=('hand',), clearance=.002),
                post_high_mm=1e3*(p[2]-O[2]), post_behind_front_mm=1e3*(p[1]-FRONT), bolt_mm=1e3*foot[2], clamp_high_mm=1e3*(c[2]-O[2]), clamp_beside_mm=1e3*np.hypot(*(c-p)[:2]),
                holder_high_mm=1e3*d[2], holder_beside_mm=1e3*np.hypot(*d[:2]), turned=turned, front=(yaw(H)+90+180) % 360-180, rod_mm=1e3*gap)
