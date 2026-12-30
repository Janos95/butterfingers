"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-17/Tue_Oct_17_11%3A04%3A47_2023/recordings/MP4/28451778.mp4 | 0–6.48 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pick up the tennis ball and set it on the black candle stand. Recording: DROID TRI+52ca9b6a+2023-10-17-11h-04m-47s (28 s, a person teleoperates a Franka, CC-BY 4.0).

A white console under two windows. The hand starts away from the ball, which is not in its first picture, looks about for it over the console (3 to 13 s), closes on it at 17 s (56 mm, the real ball gives), carries it 18 cm up and over,
sets it into the funnel of a black iron candle stand (24.2 s) and goes away.
Measured in one fit of all three cameras (the room cameras corrected by up to 6 degrees and 2 cm, the wrist camera by 2.6 degrees): the stand's rim and foot, two play bowls, the ball at the start, in the hand and at the end, on six
pictures: 1 px, the squeezed ball in the hand 6. Console edges, puzzle pieces, marker, cup, napkin, battery and packet by one click each. The stand moves 5 mm in the video. Left out: the blind's cords, a tray of crayons, small black clips.
The Franka's path is our own: with the recorded one the ball rolled off the stand in most tries with other starts.
Guesses: weights (stand 350 g, ball 58 g), the inside of the funnel below the ball, the room behind.
ready --physics: DOUBTFUL, hold: jaws 64 mm apart around the ball with the Franka, 56 with the recorded hand (the real ball gives).
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = .1910                                              # the console
WRIST = [.0373, -.0736, .1345, -.01082, .98668, .16009, -.02657], 366.6, 0.             # as fitted here: 2.6 degrees from the one of the other sims of this house

scene = dict(
    title='Pick up the tennis ball and put it on the black candle stand', task='tennis_ball_on_stand', exposure=.4, start_over='path first',
    arm=dict(arm(wrist=WRIST), hand=('robotiq_hand', dict(full=True))),
    objects=[
        dict(name='ball', model=('marker_tennis_ball', dict(r=.0325)), at=[.5401, .4442, TOP+.0003], yaw=35., **loose('cloth', .058)),
        dict(name='candle_stand', model='candle_stand', at=[.5236, .2678, TOP+.0003], **loose('metal', .350)),
        dict(name='yellow_bowl', model=('small_play_bowl', dict(r=.0298, h=.0365)), at=[.7048, .2265, TOP+.0003], yaw=10, **loose('plastic', .016)),
        dict(name='purple_bowl', model=('small_play_bowl', dict(r=.0298, h=.0365, rgb=(.52, .012, .42))), at=[.6813, .3466, TOP+.0003], yaw=30, **loose('plastic', .016)),
        dict(name='marker', model='dry_erase_marker', at=[.4725, .0080, TOP+.0003], yaw=154, **loose('plastic', .017)),
        dict(name='wood', model='wood_crown', at=[.3724, .3590, TOP+.0003], yaw=65, **loose('wood', .040)),
        dict(name='wood_2', model='wood_crown', at=[.4959, -.1370, TOP+.0003], yaw=-72, **loose('wood', .040)),
        dict(name='console', model='window_console', at=[0, 0, TOP]),
        dict(name='stand', model=('robot_stand', dict(ground=TOP-.86)), at=[0, 0, 0]),
    ],
    views=views('tennis_ball_on_stand'),
)


def success(r):
    p, q = r.points('ball').mean(0), r.frame('candle_stand')[1]
    was, others = r.frame('candle_stand', 0)[1], max(np.linalg.norm((t := r.track(n))[-1, :3]-t[0, :3]) for n in ('yellow_bowl', 'purple_bowl', 'wood'))
    off, hand = np.hypot(*(p-q)[:2]), np.linalg.norm(r.points('ball')-r.frame('hand')[1], axis=1).min()
    return dict(on_stand=off < .010 and .085 < p[2]-q[2] < .110, stand_stays=np.hypot(*(q-was)[:2]) < .06 and r.tilt('candle_stand') < 30 and abs(q[2]-TOP) < .06, put_down=r.falls('ball') < 1.3, still=r.speed('ball') < .03,
                others_stay=others < .06, hand_clear=hand > .03, off_mm=1e3*off, up_mm=1e3*(p[2]-q[2]), fall=r.falls('ball'), stand_mm=1e3*np.hypot(*(q-was)[:2]), others_mm=1e3*others, hand_mm=1e3*hand)
