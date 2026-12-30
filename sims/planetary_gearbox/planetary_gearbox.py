"""Source: https://doi.org/10.57760/sciencedb.01872 (dataset) | 14.567–49.667 s | Licence: video CC BY 4.0, CAD CC BY-NC-SA 4.0

Put a printed planetary gearbox together from its parts. HA4M, IDU001V001, colour frames 437 to 1490 at 30 a second (CC BY 4.0; Cicirelli et al., Scientific Data 9, 745, 2022).

The person sets the three gears on their bearings on the carrier in the star-shaped block, then builds the second half on the low three-cornered block (gear over the keyed shaft, bearing, ring), pinches the shaft's end, carries that half over and
turns it to and fro for ten seconds until all teeth go into each other. We stop where the gearbox is lifted off the block.
Sizes: the gearbox's own CAD (Zenodo 5675810, CC BY-NC-SA 4.0, NON-COMMERCIAL), drawn anew: module 2.5, 18, 18 and 54 teeth, all fits with 1 mm of play in all (bores, keys, between teeth) where the CAD has 0 to .4: closer walls make the engine ten times slower.
The star-shaped block is not in the CAD: its shape is from the film, its height (40 mm) follows from the shaft that hangs in it. Weights: printed hollow, .7 of the full volume (guess).
STAND-IN: the clear trays are left out, the parts lie on the cloth where the trays stood, closer together; the three gears' bearings and the carrier's shaft are pressed onto the carrier already, the inner gear's shaft stands in the low block (in the film the carrier's shaft comes after the gears).
What looks right and is not: the inner gear lies on top of its keys (up to 12 mm too high, hidden by bearing and ring); the ring rests on the gears' teeth. The path is ours.
"""
import numpy as np

from engine.materials import loose

STAR, STAR_YAW, LOW, LOW_YAW, HIGH = (.125, .050), 95., (-.105, .060), 70., .040      # the two blocks: place, direction, height of the star
PIN, REST = .045, .0135                                                                # the carrier's pins: distance from the middle, height of their shoulder over its foot
GEARS = [((.020, -.135), 12.), ((.105, -.160), -31.), ((.190, -.135), 57.)]
SUN, BEARING, RING = ((-.070, -.150), 24.), (-.150, -.170), ((-.285, -.020), 74.)


def _star(x, y, z=0.):
    a = np.radians(STAR_YAW); return [STAR[0]+x*np.cos(a)-y*np.sin(a), STAR[1]+x*np.sin(a)+y*np.cos(a), HIGH+z]


PINS = [(PIN*np.cos(a), PIN*np.sin(a)) for a in np.radians([0, 120, 240])]
W = lambda cm3: loose('plastic', round(.0007*cm3*1.25, 4))                             # PLA, 1.25 g/cm3, .7 full
scene = dict(
    title='Put the planetary gearbox together on the star-shaped block: the three gears on their bearings all the way down, and on top of them the ring with the inner gear and its bearing on their shaft, '
          'pushed down as far as it goes, so that the teeth of all three gears are fully inside both the ring and the inner gear. Let go of it',
    task='planetary_gearbox', exposure=.8, physics=dict(fixed_steps=1),        # the ten times finer steps for close fits are not needed at 1 mm of play
    objects=[
        *[dict(name=f'gear_{i}', model='planet_gear', at=[*p, .0001], yaw=y, **W(12.9)) for i, (p, y) in enumerate(GEARS)],
        dict(name='inner_gear', model='sun_gear', at=[*SUN[0], .0001], yaw=SUN[1], **W(13.4)),
        dict(name='inner_bearing', model='sun_bearing', at=[*BEARING, .0001], **W(3.0)),
        dict(name='ring', model='ring_gear', at=[*RING[0], .0001], yaw=RING[1], **W(140)),
        dict(name='shaft', model='sun_shaft', at=[*LOW, .0151], yaw=LOW_YAW, **W(14.4)),
        dict(name='carrier', model='planet_carrier', at=_star(0, 0, .0001), yaw=STAR_YAW, **W(75)),
        dict(name='star', model='gear_stand', at=[*STAR, .0001], yaw=STAR_YAW, **W(184)),
        dict(name='low_block', model='shaft_stand', at=[*LOW, .0001], yaw=LOW_YAW, **W(60)),
        dict(name='table', model='gearbox_table', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-2.2, x1=2.2, y0=-2.2, y1=1.8, floor='grey', back='white', left='white')), at=[0, 0, -.75]),
    ],
    views=[dict(eye=(-.05, -.75, .50), target=(-.03, -.02, .02), fov=48), dict(eye=(.50, -.35, .30), target=(.10, .04, .05), fov=40)],
)


def success(r):
    on = lambda n: r.local(np.array([r.frame(n)[1]]), 'carrier')[0]
    g = np.array([on(f'gear_{i}') for i in range(3)]); d = [np.linalg.norm(g[:, :2]-p, axis=1) for p in np.array(PINS)]
    ring, sun, bearing, shaft = on('ring'), on('inner_gear'), on('inner_bearing'), on('shaft')
    hand = min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n in ('ring', 'shaft'))
    return dict(gears_on_pins=all(q.min() < .002 for q in d) and abs(g[:, 2]-REST).max() < .0012, ring_down=ring[2] < .0005 and np.hypot(*ring[:2]) < .003, inner_gear_down=abs(sun[2]-.014) < .0015, inner_bearing_on=abs(bearing[2]-.0265) < .0015,
                level=r.tilt('ring') < 1.5, stands=r.tilt('carrier') < 1.5 and abs(on('star')[2]+HIGH) < .002, still=max(r.speed(n) for n in ('ring', 'gear_0', 'gear_1', 'gear_2', 'shaft')) < .01, released=hand > .01,
                ring_mm=1e3*ring[2], sun_mm=1e3*(sun[2]-.014), gear_mm=1e3*abs(g[:, 2]-REST).max())
