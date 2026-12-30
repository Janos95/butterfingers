"""Source: https://archive.org/details/banana_crocodile | 98–163 s | Licence: PUBLIC DOMAIN

Banana plug put on a lead: sleeve onto the lead, wire end into the pin, screw tight, sleeve over the pin.

Film: "banana_crocodile" (archive.org, Public Domain Mark 1.0), 98-163 s: sleeve 98-117, wire into the pin 117-122, screw 122-140, sleeve over the pin 140-157.
Everything is 1.5 times as large as in the film (pin 4 mm there, 6 mm here), so that the smallest gaps are .3 mm round the wire and .2 mm round the barrel. All sizes are estimated from the fingers.
Looks right and is wrong: the wire has slipped back before the screw comes down, or the screw is only turned until it is out of the sleeve's way: the sleeve then covers both.
Stand-ins: a small vice holds the pin and a stand with an open slot the lead (in the film the left hand does both), a block of wood holds the screwdriver upright; the tip of the screw gives way by up to .7 mm at 10 N/mm (1 g, damped, or the screw works itself loose) in place of the strands,
which are squeezed flat; the last 40 mm of the wire are stiff; the sleeve has .2 mm of play on the barrel, a real one sits tight.
Own path: 48 s with the Franka. If the pressing hand stands still for a minute with the blade in the slot, the blade can slip out and the screw comes back by a sixth of a turn."""
import numpy as np

from engine.materials import loose

PLUG, SLEEVE, NUT_TOP, NUT = dict(screw=.0095), dict(ledge=.029, narrow=.0024), .00395, .0024                # as in models/table_frame_and_fittings.py
PIN, WIRE, GUIDE = np.array([.05, 0, .016]), np.array([-.0687, .0015, .0115]), -.152     # rear end of the pin; where the stiff end of the wire begins; the stand's place
LAID, STAND = (-.0453, -.0951, .0050), (.005, .115)
YAW = 20.


def turned(a):
    return [0, 0, float(np.sin(np.radians(a)/2)), float(np.cos(np.radians(a)/2))]


scene = dict(
    title='Put the banana plug on the end of the white lead. When it is done, the bare copper end of the lead is all the way in the hole at the back of the metal pin and clamped there by the small slotted screw, so that it cannot be pulled out; '
          'the black sleeve sits on the lead and is pushed over the back part of the pin up to the stop, wide end first, so that it covers the screw and only the smooth front of the pin sticks out. Then let go. The pin is held by the small blue vice and stays there; '
          'the screwdriver for the screw stands in the block of wood, and the screw is tightened clockwise', task='banana_plug', exposure=1.5, floor=-.85, metric_contacts=True,
    objects=[
        dict(name='wire', model='wire_end', at=WIRE.tolist(), quat=[0, .01938, .0091, .99977], **loose('metal', .003)),
        dict(name='sleeve', model='black_sleeve', at=list(LAID), quat=[.00425, -.0236, .17385, .98448], **loose('plastic', .006)),
        dict(name='screw', model='grub_screw', at=[PIN[0]+PLUG['screw'], 0, PIN[2]+NUT_TOP+.0007], quat=[1, 0, 0, 0], thread_mu=.15,
             joints=dict(tip=dict(mass=.001, stiffness=1e4, damping=4., friction=0., mu=.4)), **loose('metal', .0006)),
        dict(name='driver', model='test_driver', at=[*STAND, .0041], quat=turned(0.), **loose('plastic', .025)),
        dict(name='boot', model='lead_boot', at=[-.3388, -.0084, .0081], quat=[-.0295, .9914, -.1263, .0171], **loose('plastic', .012)),
        dict(name='pin', model='banana_pin', at=PIN.tolist()),
        dict(name='wall', model='pin_thread', at=[PIN[0]+PLUG['screw'], 0, PIN[2]+NUT_TOP], quat=[1, 0, 0, 0], thread_fixed=True),
        dict(name='guide', model='lead_guide', at=[GUIDE, 0, 0]),
        dict(name='stand', model='wooden_driver_stand', at=[*STAND, 0]),
        dict(name='bench', model='wooden_work_bench', at=[-.05, .05, 0]),
        dict(name='room', model=('round_table_room', dict(high=.85, half=2.0, wall=((.45, .47, .50), (.62, .62, .60)))), at=[0, 0, 0]),
    ],
    cables=[dict(name='lead', radius=.0016, density=.018, EI=4e-3, friction=.35, step=.0085, rgb=(.88, .88, .86), rough=.5, start=dict(to='boot', at=[0, 0, 0], dir=[-1, 0, 0]), end=dict(to='wire', at=[0, 0, 0], dir=[-1, 0, 0]),
                 points=[(-.3304, -.0079, .0083), (-.2966, -.0059, .0094), (-.2544, -.0036, .0109), (-.2123, -.0017, .0124), (-.1701, -.0004, .0134), (-.1447, .0002, .0135), (-.1194, .0006, .0131), (-.0940, .0011, .0124), (-.0771, .0014, .0118)])],
    views=[dict(eye=(-.14, -.30, .22), target=(.0, .0, .01), fov=42), dict(eye=(.04, -.09, .10), target=(.055, 0, .016), fov=42)],
)


def success(r):
    a, s = r.frame('wire'), r.frame('sleeve')
    tip = a[0] @ [.040, 0, 0]+a[1]-PIN                   # end of the copper, from the pin's rear end
    out = s[0] @ [SLEEVE['ledge'], 0, 0]+s[1]-PIN        # the step in the sleeve that meets the pin's rear end
    lead = r.local(r.nodes[-1, :, :3], 'sleeve')
    inside = (lead[:, 0] > 0) & (lead[:, 0] < SLEEVE['ledge']) & (np.hypot(lead[:, 1], lead[:, 2]) < SLEEVE['narrow'])
    squeezed = 1e3*r.angle('screw/tip')
    return dict(wire_past_screw=tip[0] > PLUG['screw']+.0016 and np.hypot(tip[1], tip[2]) < .0012, clamped=squeezed > .2, sleeve_at_stop=-.0012 < out[0] < .0010 and np.hypot(out[1], out[2]) < .0010 and s[0][0, 0] > np.cos(np.radians(3)),
                lead_through_sleeve=bool(inside.sum() > 1 or np.abs(r.local(a[1], 'sleeve')[1:]).max() < SLEEVE['narrow']), still=max(r.speed(n) for n in ('wire', 'sleeve', 'screw')) < .02,
                released=min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n in ('wire', 'sleeve')) > .01, wire_deep_mm=1e3*tip[0], squeezed_mm=squeezed, sleeve_gap_mm=1e3*out[0])
