"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0152/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=418.080,428.440 | 418.080–428.440 s | Licence: CC BY 4.0

Hang the umbrella by the loop of its handle on a hook of the coat stand. Recording: hifi4_hang_the_umbrella_on_the_coat_rack__0152_21 (glove, left hand; CC BY 4.0), 1.6 to 10.4 s.

The hand holds the umbrella upright by its wrapped cloth (64 mm wide by the glove) 125 mm below the top of the handle, brings the handle's loop over the ball of the low hook in front (ball 24 mm, hook's lowest place .92 m high), lowers it and lets go.
Coat stand: the one measured for umbrella_on_coat_stand (same stand in another recording); here the shirt hangs on the high hook behind it. Umbrella from close wrist pictures, shaft taken as 26 mm: loop 80 x 80 mm, bar 14, window 20 wide at its top and 40 below.
In the Franka's hand the wrist camera looks from below and does not see handle or hook; the outside picture shows both. Room for the ball in the window: about 2 mm to each side (to the shaft, to the bar), 10 mm up and down.
STAND-IN: the umbrella's cloth and the shirt are stiff. The cloth's shoulder under the window is drawn as low as the ball presses it in the film. Guesses: weights, friction, the room.
Path: ours, along the recorded way at the end (the recorded hand starts 90 cm before the stand).
"""
import numpy as np

from engine.materials import hinge, loose

LOW, HIGH = (-85., 160., 34.), (98., -138., -27.)         # where the stand's six pieces point; the first low one is in front
GRIP = np.array([0, 0, -.125])                            # the hand's place on the umbrella
START, YAW, PITCH = np.array([.10, -.50, 1.06]), 12., 25.                # the umbrella's top at the start; the umbrella turned; fingers down
z = lambda d: np.array([[np.cos(np.radians(d)), -np.sin(np.radians(d)), 0], [np.sin(np.radians(d)), np.cos(np.radians(d)), 0], [0, 0, 1.]])

scene = dict(
    title='Hang the black umbrella by the loop of its handle on a hook of the black coat stand, and let go of it', task='hifi4_hang_the_umbrella_on_the_coat_rack__0152_21', exposure=.8, holding=.0645, floor=0., clearance=2.,
    objects=[
        dict(name='umbrella', model='loop_umbrella', at=START.tolist(), yaw=YAW, **loose('cloth', .38)),
        dict(name='stand', model=('coat_stand', dict(first=HIGH, second=LOW[1:]+LOW[:1])), at=[0, 0, .0003], **loose('metal', 4.6)),
        dict(name='shirt', model='shirt_on_hanger', at=[-0.007964, 0.091991, 1.201155], quat=[0.69135, 0.010049, -0.005874, 0.722426], **loose('wood', .36), joints={'hook': {**hinge(.020, .040), 'angle': -0.1183}}),      # as it hangs after 90 s
        dict(name='table', model='curved_table', at=[1.05, -.35, .7403], yaw=80),
        dict(name='room', model=('loft', dict(x0=-2.6, x1=2.0, y0=-2.6, y1=.42, floor='planks', back='white', left='white')), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.75, -.75, 1.35), target=(0, -.1, .95), fov=50), dict(eye=(-.75, -.6, 1.35), target=(0, -.1, .95), fov=50)],
)
UP = [(.180, 1.725), (.145, 1.713), (.090, 1.688), (.047, 1.643), (.026, 1.580)], [(.0205, 1.400), (.028, 1.357), (.052, 1.325), (.090, 1.314), (.125, 1.324), (.160, 1.345)]
DOWN = [(.235, 1.490), (.190, 1.483), (.130, 1.466), (.076, 1.424), (.036, 1.352)], [(.0205, 1.010), (.028, .967), (.052, .935), (.090, .924), (.125, .934), (.155, .955)]      # arms and hooks of the stand, as in models/coat_racks.py
WINDOW = np.array([(.013, -.0155), (.026, -.0155), (.034, -.022), (.053, -.060), (.053, -.080), (.013, -.080)])          # of the loop, in the umbrella's x and z


def threaded(r):
    """Does an arm or hook of the stand go through the loop?"""
    n = np.roll(WINDOW, -1, 0)-WINDOW
    for ways, shapes in ((HIGH, UP), (LOW, DOWN)):
        for a in np.radians(ways):
            for shape in shapes:
                s = np.array(shape)
                k = np.linspace(0, len(s)-1, 60)
                x, h = (np.interp(k, range(len(s)), c) for c in s.T)
                R, o = r.frame('stand')
                p = r.local(np.stack([np.cos(a)*x, np.sin(a)*x, h], 1) @ R.T+o, 'umbrella')
                for i in np.flatnonzero(p[:-1, 1]*p[1:, 1] <= 0):
                    q = (p[i]+(p[i+1]-p[i])*p[i, 1]/(p[i, 1]-p[i+1, 1]+1e-12))[[0, 2]]
                    side = n[:, 0]*(q[1]-WINDOW[:, 1])-n[:, 1]*(q[0]-WINDOW[:, 0])
                    if (side < .002).all():
                        return True
    return False


def success(r):
    u = r.points('umbrella')
    return dict(hangs_by_its_loop=threaded(r), off_the_floor=u[:, 2].min() > .30, hangs_still=r.speed('umbrella') < .15, let_go=np.linalg.norm(r.points('umbrella', 'hand'), axis=1).min() > .03 or r.released('umbrella', hands=('hand',), clearance=.002),
                stand_stands=r.tilt('stand') < 5, shirt_still_hangs=r.points('shirt')[:, 2].min() > .30, top_mm=1e3*u[:, 2].max())
