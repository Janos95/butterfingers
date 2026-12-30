"""Source: https://archive.org/details/Flickr-8373323040 | 0–90 s | Licence: CC BY-SA 2.0

Three turns at a tumbling tower: three loose blocks come out from below the top three layers and are laid on top as a full new layer, without the tower falling.

Film: Family Hodgson, "Jenga Tower Topple" (Flickr 8373323040, copy at archive.org, CC BY-SA 2.0), 0 to 90 s: people take turns at a tower of 19 layers; the turn seen best is 36 to 48 s. At 89 s the tower falls.
Read from the film, roughly: 19 layers, which layers have only two blocks left, blocks sticking out, the dark round table. Known size of such blocks: 75 x 25 x 15 mm. Guessed: 19 g a block (light wood), friction, how much the thicknesses differ (+-0.15 mm);
which blocks are loose follows from the thicknesses, as with real ones: b18a, b16c, b14a, b11a, b9c, b7b and b6c carry nothing at the start. What is loose changes with every turn.
Looks right and is wrong: a block that seems free but carries the tower, which only shows when it is half out; a tower that has been pushed a little at each turn and falls at the third.
The start is the tower at rest after 20 s of standing, frozen (TOWER). Left out: the block and the cards lying on the table."""
import numpy as np

from engine.materials import loose

# name (layer from the top, place in the layer), thickness in 1/100 mm, shade, place in mm and quaternion of a tower that has come to rest
TOWER = (
    ('b19a', 1505, 1, [-2.52, -26.15, -0.01], [-1e-05, 0.0, 0.01273, 0.99992]),
    ('b19c', 1505, 0, [-3.31, 25.56, -0.01], [1e-05, 1e-05, 0.99995, 0.00985]),
    ('b18a', 1485, 0, [-24.5, 8.13, 15.04], [0.0, 1e-05, 0.7071, 0.70711]),
    ('b18b', 1510, 0, [0.91, 5.56, 15.04], [-0.0, 0.0, 0.70703, 0.70718]),
    ('b18c', 1500, 0, [26.3, -7.71, 15.04], [1e-05, 0.0, 0.70711, 0.70711]),
    ('b17a', 1495, 1, [0.31, -27.04, 30.15], [0.00215, 2e-05, -0.00595, 0.99998]),
    ('b17c', 1515, 0, [9.28, 23.38, 30.18], [3e-05, -0.00202, 1.0, -0.00062]),
    ('b16b', 1500, 2, [2.01, -5.47, 45.19], [0.00156, -0.00156, 0.7067, 0.70751]),
    ('b16c', 1490, 2, [27.42, 4.79, 45.24], [-0.00157, -0.00161, 0.7074, -0.70681]),
    ('b15a', 1500, 0, [5.1, -26.96, 60.1], [-6e-05, -0.00179, 0.99993, -0.01189]),
    ('b15c', 1490, 2, [-3.66, 23.96, 60.32], [0.00179, -3e-05, -0.01115, 0.99994]),
    ('b14a', 1495, 1, [-24.69, 5.72, 75.19], [0.00083, -0.00089, 0.70677, 0.70744]),
    ('b14b', 1515, 0, [0.68, -7.48, 75.15], [0.00075, -0.00091, 0.70679, 0.70743]),
    ('b14c', 1515, 1, [26.09, -1.03, 75.18], [-0.00093, -0.00079, 0.70741, -0.70681]),
    ('b13a', 1510, 0, [1.97, -27.95, 90.28], [-0.00019, -0.00021, 0.00708, 0.99997]),
    ('b13c', 1495, 2, [7.26, 22.1, 90.38], [-0.00029, -0.00086, 0.99998, -0.00556]),
    ('b12a', 1515, 1, [-24.04, -1.93, 105.35], [0.00013, 0.00031, 0.71387, -0.70027]),
    ('b12c', 1495, 0, [28.04, -6.2, 105.38], [0.00011, 0.00034, 0.71288, -0.70128]),
    ('b11a', 1490, 2, [-4.6, -25.69, 120.48], [0.00196, 0.00028, 1.0, 0.00053]),
    ('b11b', 1510, 2, [-6.29, -0.32, 120.47], [-0.00033, 0.00204, -0.00036, 1.0]),
    ('b10a', 1515, 1, [-23.02, 0.6, 135.64], [0.00171, -0.00119, 0.71315, -0.701]),
    ('b10c', 1515, 1, [25.4, 0.36, 135.44], [0.00122, 0.00168, 0.71601, 0.69809]),
    ('b9b', 1515, 2, [0.63, -0.34, 150.69], [-0.00036, 0.00204, -0.00036, 1.0]),
    ('b9c', 1505, 1, [7.81, 25.05, 150.64], [0.00204, 0.00035, 1.0, 0.00024]),
    ('b8a', 1490, 2, [-25.59, 8.9, 165.93], [0.00116, 0.00169, 0.71046, 0.70373]),
    ('b8c', 1490, 1, [26.59, 7.87, 165.72], [0.0017, -0.00119, 0.70834, -0.70587]),
    ('b7a', 1490, 0, [7.36, -24.63, 180.74], [0.00248, 0.00201, -0.00021, 0.99999]),
    ('b7b', 1490, 1, [-5.72, 0.76, 180.75], [0.00204, 0.00038, 1.0, 0.00016]),
    ('b7c', 1515, 2, [-5.94, 26.17, 180.8], [0.00225, 0.00203, -0.00018, 0.99999]),
    ('b6b', 1515, 2, [-1.29, 6.27, 195.83], [0.00322, -0.00036, 0.70673, 0.70747]),
    ('b6c', 1505, 0, [24.09, 12.6, 195.7], [0.00322, -0.00034, 0.70683, 0.70737]),
    ('b5a', 1490, 1, [7.21, -23.36, 210.79], [0.00251, 0.00205, -0.01194, 0.99992]),
    ('b5c', 1490, 1, [8.06, 25.91, 211.04], [0.00255, 0.002, 0.00617, 0.99998]),
    ('b4a', 1500, 2, [-27.59, -5.28, 225.92], [0.00035, 0.00324, -0.70424, 0.70995]),
    ('b4c', 1495, 2, [23.38, -7.09, 225.71], [0.00323, -0.00035, 0.70489, 0.70931]),
    ('b3a', 1510, 1, [-1.46, -26.68, 240.69], [0.00251, -0.00254, 0.99999, 0.00178]),
    ('b3c', 1515, 1, [-10.14, 24.75, 240.99], [0.00258, -0.00258, 0.99999, -0.00331]),
    ('b2a', 1510, 2, [-25.68, -7.52, 256.04], [-0.00027, -0.00397, 0.70739, -0.70681]),
    ('b2b', 1495, 0, [-0.28, -5.4, 255.92], [0.00392, -0.00027, 0.70676, 0.70744]),
    ('b2c', 1500, 2, [25.14, 5.56, 255.85], [0.00395, -0.00026, 0.70681, 0.70739]),
    ('b1a', 1505, 2, [-4.75, -26.0, 270.9], [0.00299, 0.00366, 1e-05, 0.99999]),
    ('b1b', 1490, 0, [-4.64, -0.63, 271.05], [0.00366, -0.00299, 0.99999, 1e-05]),
    ('b1c', 1515, 0, [0.32, 24.76, 271.17], [0.00298, 0.00357, -2e-05, 0.99999]),
)
TOP = max(p[2]+h/100 for _, h, _, p, _ in TOWER)/1e3        # upper side of the tower above the table

scene = dict(
    title='Play three turns at the tower of wooden blocks. Take three blocks out of it, one after the other, all from below its top three layers, and lay them on top as a new full layer: side by side, flat, and crosswise to the layer under them. '
          'Which blocks are loose is for you to find out. At the end the rest of the tower must still stand where it stood, with no other block fallen or pulled out. Then let go', task='tumbling_tower', exposure=1.3, floor=-.50, physics=dict(substeps=20),
    objects=[*(dict(name=n, model=('tower_block', dict(high=h/1e5, shade=s)), at=[v/1e3 for v in p], quat=q, **loose('wood', .019)) for n, h, s, p, q in TOWER),
             dict(name='table', model='dark_round_table', at=[0, 0, 0]),
             dict(name='room', model=('round_table_room', dict(high=.50, half=2.0, wall=((.45, .42, .38), (.55, .50, .44)))), at=[0, 0, 0])],
    views=[dict(eye=(-.45, -.55, .42), target=(0, 0, .15), fov=42), dict(eye=(.50, -.35, .30), target=(0, 0, .15), fov=42)],
)


def success(r):
    new, stands = [], True
    for n, h, _, p, _ in TOWER:
        M, q = r.frame(n)
        if int(n[1:-1]) > 3 and q[2] > TOP-.003:                  # laid on top: flat, along y, over the top layer
            new.append(abs(q[2]-TOP) < .0015 and M[2, 2] > np.cos(np.radians(2.5)) and abs(M[1, 0]) > np.cos(np.radians(15)) and abs(q[0]) < .038 and abs(q[1]) < .025)
        else:
            d = np.abs(q-np.array(p)/1e3)
            stands &= bool(d[2] < .003 and d[:2].max() < .015)
    top = [n for n, *_ in TOWER if r.frame(n)[1][2] > TOP-.018]
    return dict(three_new_ones_on_top=len(new) == 3 and all(new), tower_stands=stands, still=max(r.speed(n) for n, *_ in TOWER) < .02,
                released=min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n in top or ['b19a']) > .01, on_top=len(new))
