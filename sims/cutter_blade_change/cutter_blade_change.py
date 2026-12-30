"""Source: https://huggingface.co/datasets/FraunhoferIPK/IndEgo/resolve/main/Mistake_Detection/Task_4/mp4/User_14_411_3010_4c_1.mp4 | 18–69 s | Licence: CC BY 4.0

Change the blade of an orange cutter. IndEgo (FraunhoferIPK, CC BY 4.0), Mistake_Detection Task 4, User_14_411_3010_4c_1, 18 to 69 s: the black end piece is pulled out behind and the old blade comes along; the new blade goes into
the knife from behind, the pin of the end piece is put into its hole, both are pushed in, the old blade stays on the table.

All sizes are estimates for a common 18 mm cutter: blade 18 x 100 mm, hole 5.2 mm, pin 4.7 mm and 1.5 mm high, .3 mm of play round the blade in its channel. As in the film the drawn-back blade ends well behind the front of the metal. The usual mistake: the pin behind the rear edge of the blade instead of in its hole; then all goes in up to the shoulder as well, with the blade 9.5 mm too far forward. STAND-INS: the blades are 1 mm thick instead of .5 and have no cutting edge; the end piece has a
shoulder at which it stops, no spring catch; the new blade lies on the phone that is seen on the table in the film (there it is fetched from the floor), because no hand of this kind can lift it off a flat table. LEFT OUT: the slider, pushing the blade out and back, the gloves. One arm: the knife is not held but lies by its weight on rubber pads.
"""
import numpy as np

STOP, RAIL, FLOOR, LONG = .025, .0066, .0044, .134       # as in models/utility_knife.py
KNIFE = np.array([.500, .060])                           # its rear opening; the front points to +y
NEW, PHONE = (.660, -.070, 78.), .0085                   # hole of the new blade, and where its tip points; it lies on the phone, its rear end sticks out
ALONG = np.array([np.cos(np.radians(78.)), np.sin(np.radians(78.))])
steel = dict(mass=.014, friction=.3, roll=.0003)

scene = dict(
    title='Change the blade of the orange cutter: the bright new blade lies in the knife with its hole on the pin of the black end piece, and the end piece is pushed in from behind up to its shoulder. The dark old blade lies on the table.',
    task='cutter_blade_change', exposure=1.0,
    objects=[
        dict(name='knife', model='snap_off_knife', at=[*KNIFE, .0002], yaw=90., mass=.12, friction=.7),
        dict(name='old_blade', model='worn_blade', at=[KNIFE[0], KNIFE[1]+STOP, .0002+RAIL+.0001], yaw=90., **steel),
        dict(name='end_piece', model='knife_end_cap', at=[KNIFE[0], KNIFE[1]+STOP-.0002, .0002+FLOOR+.0001], yaw=90., mass=.010, friction=.4),
        dict(name='new_blade', model='fresh_blade', at=[NEW[0], NEW[1], PHONE+.0004], yaw=NEW[2], **steel),
        dict(name='phone', model='black_phone', at=[*(np.array(NEW[:2])+.054*ALONG), .0002], yaw=NEW[2], mass=.19, friction=.5),
        dict(name='table', model='wooden_table', at=[0, 0, 0]),
        dict(name='room', model=('piggy_room', dict(ground=-.72)), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.82, -.20, .27), target=(.545, .045, .0), fov=45), dict(eye=(.50, -.20, .22), target=(.52, .06, .0), fov=45)],
)


def success(r):
    e, n, o = (r.local(r.track(k)[-1], 'knife') for k in ('end_piece', 'new_blade', 'old_blade'))
    s, p = r.frame('end_piece')
    q = s.T@(r.frame('new_blade')[1]-p)                  # hole against pin
    return dict(end_in=bool(abs(e[0]-STOP) < .0015 and abs(e[1]) < .001 and abs(e[2]-FLOOR) < .0012), on_pin=bool(np.hypot(*q[:2]) < .0008 and .0012 < q[2] < .0030), blade_in=bool(abs(n[1]) < .001 and abs(n[2]-RAIL) < .0012),
                old_on_table=bool(r.track('old_blade')[-1][2] < .004), old_beside=bool(abs(o[1]) > .030 or not -.06 < o[0] < LONG+.02), knife_lies=r.tilt('knife') < 3,
                let_go=r.released('knife', 'end_piece', 'new_blade', hands=('hand',), clearance=.010), end_mm=1e3*(e[0]-STOP), pin_mm=1e3*float(np.hypot(*q[:2])))
