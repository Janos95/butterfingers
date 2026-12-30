"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-05-30/Tue_May_30_11%3A40%3A10_2023/recordings/MP4/23404442.mp4 | 0–6.1 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID IRIS+ef107c48+2023-05-30-11h-40m-10s: loose white packing foam on a round birch table is swept to one side with a hand brush. The first sweep among the sims.

9.5 s the jaws shut on the brush's handle (35 mm), 11 to 13 s it is carried over the table, 14 to 16.3, 17.5 to 19 and 21 to 22 s three strokes, 24.8 s it is let go.
Measured in both room cameras (`droid fix ... again` calls both FINE; one stood 9 degrees off before): table and cup by circles on their rims, pen, brush; the brush then moved 16 mm sideways so that it lies in the middle of the jaws, because in the
video it does not move when they shut. The table may lean by 1 degree; ours is level.
Different from the video: the some 70 loose pieces are five clumps of seven (a DROID sim takes six loose things), laid within the outline of the real heaps so that the first stroke catches them; the bristles are one stiff block. Real bristles bend and
the brush keeps its place in the jaws; ours is turned up by 14 degrees in the first stroke and passes above the foam in the second and third, so one stroke does all the work. Bristles on a spring would mend that (engine list, item 7).
A clump counts as on the table if it touches it: when the brush is laid down at 24.9 s it nudges one, which stays leaning by 30 degrees.
Guessed: weights (brush .15 kg, clump 8 g), the room beyond the cupboards. No physics value was tuned."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.0618
CLUMPS = {'foam_a': (.800, .005, 260), 'foam_b': (.752, .022, 300), 'foam_c': (.755, -.028, 40), 'foam_d': (.600, -.215, 0), 'foam_e': (.655, -.228, 70)}

scene = dict(
    title='Use the hand brush to sweep all the white foam together on the side of the table nearest the red curtain. Leave the brush on the table.', task='sweep_foam', exposure=.5,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0330, full=True, points=.005))),
    objects=[
        dict(name='brush', model='hand_brush', at=[.6377, -.3919, TOP+.0002], yaw=21.3, **loose('rubber', .15, glide=.3)),
        *[dict(name=n, model=('foam_clump', dict(seed=i+1, n=7, wide=.027)), at=[x, y, TOP+.0002], yaw=w, **loose('foam', .008)) for i, (n, (x, y, w)) in enumerate(CLUMPS.items())],
        dict(name='table', model='pale_birch_table', at=[.783, -.070, TOP], yaw=50),
        dict(name='cup', model='wide_flower_cup', at=[.7612, .2488, TOP+.0002], yaw=-137),
        dict(name='pen', model='blue_pen', at=[.650, .215, TOP+.0002], yaw=17.5),
        dict(name='stand', model='lab_stand', at=[0, 0, 0]),
        dict(name='room', model='small_meeting_room', at=[0, 0, 0]),
    ],
    views=views('sweep_foam'),
)


def success(r):
    foam = [r.frame(n)[1] for n in CLUMPS]
    left = max(p[1] for p in foam)
    low = [r.points(n)[:, 2].min()-TOP for n in CLUMPS]          # touches the table; it may lean on its neighbour or the brush, but not lie on them
    hand = np.linalg.norm(r.points('brush')-r.frame('hand')[1], axis=1).min()
    # with the brush, not with the fingers: when a piece comes over to the left, the jaws hold the brush and the brush is at the piece
    def swept(n):
        i = int(np.argmax(r.track(n)[:, 1] < -.15))
        b = r.points('brush', i=i)
        return np.linalg.norm(b-r.frame('hand', i)[1], axis=1).min() < .015 and np.linalg.norm(b-r.frame(n, i)[1], axis=1).min() < .06
    with_the_brush = all(swept(n) for n in CLUMPS if r.track(n)[0, 1] > -.15)
    return dict(with_the_brush=with_the_brush, all_on_the_left=left < -.15, on_the_table=all(abs(z) < .004 for z in low), still=max(r.speed(n) for n in CLUMPS) < .03, brush_down=r.points('brush')[:, 2].max() < TOP+.07, brush_still=r.speed('brush') < .05,
                released=hand > .02, left_mm=1e3*left, hand_mm=1e3*hand)
