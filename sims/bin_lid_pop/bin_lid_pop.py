"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0122/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=10324.680,10336.200 | 10324.680–10336.200 s | Licence: CC BY 4.0

Press the grey button of the bin so that its lid opens. Recording: hifi4_press_to_open_the_trash_can__0122_659, right hand.

A tall cream bin stands on a plank floor beside a table with a green cloth. The closed jaws come down on the grey plate at the front of its rim (5.3 s), press it 1 cm down, the lid jumps open (5.8 to 6.0 s),
and the hand leaves. A catch holds our lid until the button is 6 mm down; a spring then opens it to 98 degrees within .3 s, as in the video.
The floor and the two hinges come from clicks in two to four wrist frames (2 px), the rim's outline from one frame at the height of the hinges, the button from the hand and one corner in the video: all to
2 to 3 cm. A guess: the way of the button (10 mm), the strength of the springs, what the room has behind the wearer. A white wall stands where the video has a railing with a drop behind it.
"""
from engine.materials import catch, hinge

FLOOR = -.74
scene = dict(
    title='Press the grey button of the bin so that its lid opens', task='hifi4_press_to_open_the_trash_can__0122_659', exposure=1.,
    objects=[
        dict(name='bin', model='press_bin', at=[.0882, .2338, FLOOR+.0002], yaw=-27.2,
             joints={'lid': {**hinge(.16, .26), **catch(4., .26, key='bin/button', keyed=.0060), 'stiffness': .45, 'rest': 2.0}, 'button': dict(mass=.02, friction=.2, damping=3., stiffness=600., rest=0., mu=.5)}),
        dict(name='table', model='cloth_desk', at=[-.02, .86, FLOOR+.0002], yaw=-18),
        dict(name='flowers', model=('rose_vase', dict(height=.19)), at=[.10, .86, .0004]),
        dict(name='chair', model='office_chair', at=[-1.25, 1.55, -.7398], yaw=50),
        dict(name='room', model=('storage_hall', dict(floor='planks', x0=-2.6, x1=.78, y0=-2.4, y1=2.9, right='plain', left='plain', back='windows')), at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.95, -.80, .42), target=(.03, .14, -.28), fov=46), dict(eye=(.60, -1.10, .45), target=(.03, .14, -.28), fov=46)],
)


def success(r):
    lid = [r.angle('bin/lid', i) for i in range(len(r.states))]
    first = next((i for i, a in enumerate(lid) if a > 3), len(lid)-1)
    pressed = max(r.angle('bin/button', i) for i in range(max(0, first-60), first+1))
    return dict(open=lid[-1] > 85, by_button=pressed > .0055, still=abs(lid[-1]-lid[-40]) < 1, hand_clear=r.distance('hand', 'bin/button') > .10, lid_deg=lid[-1], pressed_mm=1e3*pressed)
