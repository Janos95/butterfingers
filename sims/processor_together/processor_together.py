"""Source: https://hd-epic.github.io/ (dataset) | 686–811 s | Licence: CC BY-NC 4.0

Put a food processor together: bowl, knife (two parts) and lid. HD-EPIC P01-20240203-132119, 686 to 811 s (CC BY-NC 4.0, NON-COMMERCIAL).

A CHAIN of seven steps, each with a fit and a turn or an order of its own; the same machine as in processor_bowl and blade_on_drive, which show one step each.
In the film: 686-692 s the bowl goes on and is turned clockwise until it locks; 725-745 s the black tower is put on the shaft, but then the ring with the blades does not go over it, tried again and again; 773-787 s the tower's foot goes
into the ring from above and is turned clockwise until it locks (third try); 788-791 s this knife goes on the shaft; 807-811 s the lid goes on and is turned clockwise.
What matters: the bowl before the knife, the knife before the lid; the ring comes along only if the tower is all the way down in it and turned; the tower sinks the last 12 mm only if its grooves meet the shaft's ribs; the lid's tabs go
down only between the ledges of the bowl. The bowl turned hard against its stop takes the motor block with it.
Gaps (radius): 1.5 mm shaft in the bowl's tube, .7 mm tower in the ring and .8 mm of height over its tabs, 1 mm tower over the bowl's tube, .4 mm ribs in the grooves, .4 mm shaft tip in the neck.
HIDDEN: lugs under the bowl, tabs in the ring once the tower stands in it, grooves and ribs inside the tower.
Measured (+-5 %, in this kitchen): block 186 wide, deck 145 high; bowl 177 across, 118 high, tube 29 across; blades 144 from tip to tip, tower 104 high, neck 16; lid and chute (44 x 62 x 95) from the bowl's width.
GUESSED: number and form of tabs, slots, ribs, ledges and stops (three, three, four, three), all gaps, weights, frictions; that the lid locks 19 degrees from the handle.
STAND-IN: the tower and the ring stand and lie on the counter at the start (in the film they are in the hands). The processor stays on the ledge. In the footage it is carried to the lower worktop before the lid goes on.
The motor lead and plug are left out so the base can slide and turn freely. The press, tins, packet, mixing bowl and microwave are fixed scenery. Placements, case markings and the view through the hatch are estimates.
Tried: 1 mm beside for tower and ring still finds its way, 3 mm does not (the ring stays on the counter); the tower 30 degrees off on the shaft stays 10 mm up; the lid put down over the ledges stays 9 mm up.
PATH: our own, 53 s (the film shows bare hands): bowl by its tube from above, let go 13 mm over the seat, turned by the handle; tower by its neck; lid by its chute.
"""
import numpy as np

from engine.materials import loose

LEDGE, BASE = .060, (-.06, .36)
scene = dict(
    title='The food processor stands ready to use: the clear bowl locked on the black motor block, the ring with the two blades locked onto the foot of the black tower, this knife all the way down on the shaft in the bowl, and the lid locked on the bowl', task='processor_together', exposure=.5, clearance=.4,
    objects=[
        dict(name='bowl', model='processor_bowl', at=[.200, .060, .0002], yaw=20., mass=.40, friction=.25, roll=.0005),
        dict(name='ring', model='processor_ring', at=[-.060, -.140, .0002], yaw=70., mass=.075, friction=.25, roll=.0005),
        dict(name='tower', model='processor_tower', at=[-.075, .045, .0002], yaw=15., mass=.055, friction=.30, roll=.0005),
        dict(name='lid', model='processor_lid', at=[.140, -.170, .0197], yaw=100., mass=.24, friction=.25, roll=.0005),
        dict(name='processor', model='processor_block', at=[*BASE, LEDGE+.0002], yaw=0., mass=2.4, friction=.25, roll=.0005, glide=.8),
        dict(name='counter', model='processor_room_counter', at=[0, 0, 0]),
        dict(name='room', model='processor_kitchen_room', at=[0, 0, -.88]),
    ],
    views=[dict(eye=(-.38, -.62, .72), target=(.03, .11, .11), fov=52), dict(eye=(-.42, -.10, .60), target=(-.03, .30, .22), fov=45)],
)


def success(r):
    R, _ = r.frame('processor')
    at = {k: r.local(r.frame(k)[1], 'processor') for k in ('bowl', 'ring', 'tower', 'lid')}
    yaw = {k: np.degrees(np.arctan2(*(R.T @ r.frame(k)[0][:, 0])[[1, 0]])) for k in at}
    seat = lambda k, z, mm=3.: bool(abs(at[k][2]-z) < .0015 and np.hypot(*at[k][:2]) < mm/1e3 and r.tilt(k) < 1.5)
    bowl = (yaw['bowl']+10+45) % 90-45                   # 0: each lug of the bowl right under one of the block's, the stops are at -2.5
    knife = (yaw['tower']-yaw['ring']+80) % 120-80       # 0: the tabs in the slots; under the ring from -22 on, the stops are at -43.5
    lid = (yaw['lid']-yaw['bowl']+30) % 120-30           # 19: at the stops; the tabs are under the ledges for most of their length up to 40
    return dict(bowl_on=seat('bowl', .145), bowl_locked=abs(bowl) < 10, blades_on=seat('ring', .1635), knife_locked=-46 < knife < -22, tower_down=seat('tower', .1641), lid_on=seat('lid', .2630), lid_locked=16 < lid < 40,
                stands=r.tilt('processor') < 2, still=max(r.speed(k) for k in at) < .03, released=min(np.linalg.norm(r.points(k, 'hand'), axis=1).min() for k in at) > .03,
                bowl_deg=float(bowl), knife_deg=float(knife), lid_deg=float(lid), bowl_mm=1e3*(at['bowl'][2]-.145), ring_mm=1e3*(at['ring'][2]-.1635), tower_mm=1e3*(at['tower'][2]-.1641), lid_mm=1e3*(at['lid'][2]-.2630))
