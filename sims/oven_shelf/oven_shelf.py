"""Source: https://epic-kitchens.github.io/2024 (dataset) | 1009–1025 s | Licence: CC BY-NC 4.0

Move an oven shelf up by one pair of rails. EPIC-KITCHENS-100 P06_05, 1009 to 1025 s (data.bris.ac.uk, CC BY-NC 4.0, non-commercial).

The person opens the door, pulls the loose wire shelf out, puts it back one pair of rails higher and shuts the oven. Each side of the shelf has to go between the two
wires of the same pair (11 mm for a wire of 6). Stand-ins: the oven's sizes (built-in oven of 60 cm, rails every 45 mm), a door that is held by friction instead of a
spring, a second shelf that is fixed in the uppermost pair, the pizza on the hob left out."""
import numpy as np

from engine.materials import loose

FROM, TO = 1, 2                                          # levels, 0 is the lowest
LEVEL = lambda k: (60+45*k+5.7)/1e3                      # height of the shelf's axis on the lower wire of pair k
scene = dict(
    title='Move the loose wire shelf of the oven up into the next higher pair of rails. At the end it is pushed all the way in and the oven door is closed.', task='oven_shelf', floor=-.40, exposure=3.0,
    objects=[
        dict(name='oven', model='shelf_oven', at=[0, 0, 0], joints={'door': dict(mass=1.6, friction=.8, damping=.25, mu=.4)}),
        dict(name='shelf', model='oven_shelf', at=[0, .040, LEVEL(FROM)+.0003], **loose('metal', .72)),
        dict(name='room', model='room', at=[0, 0, .34]),
    ],
    views=[dict(eye=(-.52, -1.04, .68), target=(.05, -.12, .12), fov=45), dict(eye=(-.12, -1.02, .30), target=(.02, .1, .10), fov=40)],
)


CORNERS = np.array([(x, y, 0.) for x in (-.205, .205) for y in (.02, .325)])


def success(r):
    """All four corners on the lower wires of the next pair, home at the back wall, the door shut, nothing in the hand."""
    rot, p = r.frame('shelf'); c = p+CORNERS @ rot.T; off = c[:, 2]-LEVEL(TO)
    door = np.degrees(r.states[-1, r.index('oven/door'), 13]); away = np.linalg.norm(r.points('shelf')-r.frame('hand')[1], axis=1).min()
    return dict(level=np.abs(off).max() < .004, upright=rot[2, 2] > .9, home=np.sort(c[:, 1])[:2].max()-.02 > .035, shut=door < 2, let_go=away > .015, still=r.speed('shelf') < .02,
                off_mm=1e3*off[np.abs(off).argmax()], front_mm=1e3*p[1], door_deg=door, away_mm=1e3*away)
