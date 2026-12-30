"""Source: https://hd-epic.github.io/ (dataset) | 142–149 s | Licence: CC BY-NC 4.0

Put the spinning disc of a candy floss machine onto the motor's shaft. HD-EPIC P01-20240202-171220, 142 to 149 s (CC BY-NC 4.0, NON-COMMERCIAL), head camera only.

The person lays the disc into the opening, changes the grip from its edge to the nut in its middle (144 s) and turns and lowers it until it sits (149 s). The task begins where the grip is changed:
the disc lies crooked in the opening, the hand is empty.

Sizes from the pictures against the fingers, the outlines to about 10 %: disc 105 mm, opening 120, bowl 265, stem under the disc about 30 mm, 8.5 thick, hollow. NOT SEEN, so guesses: the shaft (5 mm, hole 5.6)
and what makes the disc sit at one angle only (it takes the person 5 s of turning): a cross pin in the shaft and a slot in the stem's end, 1.8 and 2.6 mm. Weights and friction are guesses. The path is ours.
"""
import numpy as np

AT, YAW = (.52, .0), 0.
FACE = .193                                              # as in models/floss_machine.py: the disc's face when it sits
START = [.0027018, -.0100636, .1977589, -.0619624, -.2310696, .9709012, .0108815]  # crooked, with room for the stem beside the shaft and the disc inside the rim

scene = dict(
    title='Put the black disc with the brass nut onto the thin shaft in the middle of the candy floss machine, and turn it until the slot in its stem drops over the shaft\'s cross pin and it sits all the way down, level, '
          'in the round opening; then let go of it',
    task='floss_disc_on_shaft', exposure=1.1, clearance=.3,
    objects=[
        dict(name='disc', model='floss_disc', at=[AT[0]+START[0], AT[1]+START[1], START[2]], quat=START[3:], mass=.13, friction=.4, roll=.0005),
        dict(name='machine', model='floss_machine', at=[*AT, .0001], yaw=YAW, mass=1.6, friction=.8, roll=.0005),
        dict(name='counter', model='floss_counter', at=[0, 0, 0]),
        dict(name='room', model=('piggy_room', dict(ground=-.9)), at=[0, 0, 0]),
    ],
    views=[dict(eye=(1.30, .10, .75), target=(.52, 0, .16), fov=40), dict(eye=(.75, -.45, .55), target=(.52, 0, .17), fov=40)],
)


def success(r):
    p = r.local(r.track('disc')[-1][:3], 'machine')
    R, M = r.frame('disc')[0], r.frame('machine')[0]
    lean = np.degrees(np.arccos(np.clip(R[:, 2]@M[:, 2], -1, 1)))
    # with the pin outside the slot the disc stands 6 mm higher; beside the shaft it lies crooked
    return dict(on_the_shaft=np.hypot(p[0], p[1]) < .002, all_the_way_down=abs(p[2]-FACE) < .0015, level=lean < 2., still=r.speed('disc') < .03, machine_stands=r.tilt('machine') < 3,
                machine_stays=np.linalg.norm(r.track('machine')[-1]-r.track('machine')[0]) < .06, released=np.linalg.norm(r.points('disc', 'hand'), axis=1).min() > .02,
                high_mm=1e3*(p[2]-FACE), off_mm=1e3*np.hypot(p[0], p[1]), lean=lean)
