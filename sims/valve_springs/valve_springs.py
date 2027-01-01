"""Source: https://archive.org/details/InspectingReconditioningValveAssembly?start=1061 | 1061–1071 s | Licence: PUBLIC DOMAIN

US Office of Education, Inspecting and Reconditioning Valve Assembly. Fit the two
nested springs and their plate, ending before the compressor and split keepers.
Estimated from a 17 mm finger: 36 and 22 mm OD, 54 mm free length, 39 mm plate.
Assume a 10 mm stem, 4 and 3 mm wire and steel density. Each helix has two
axially sliding sections (no bowing), with stiffness estimated as Gd^4/(8nD^3).
The head is fixed. Parts spread out for the jaws. One arm nests the springs on
the stem instead of nesting them in the other hand first.
"""
import numpy as np

from engine.materials import loose
from tools.run import path

INNER, OUTER, PLATE = (-.18, .035), (-.095, .035), (-.055, -.115)


def spring(name, at, radius, wire, winding, mass, stiffness):
    return dict(name=name, at=[*at, .0001], model=('head_coil', dict(radius=radius, wire=wire, winding=winding)),
                **loose('metal', mass/2),
                joints=dict(upper=dict(mass=mass/2, friction=.01, damping=6., mu=.4, stiffness=stiffness, rest=0.)))


scene = dict(
    title='Fit both springs over the upright valve stem on the left of the cylinder head, one inside the other. Set the round retaining plate over the stem on top of both springs and let go.',
    task='valve_springs', exposure=.7, metric_contacts=True,
    objects=[
        spring('inner', INNER, 11, 3, -1, .026, 19500.),
        spring('outer', OUTER, 18, 4, 1, .078, 13000.),
        dict(name='plate', model='spring_retainer', at=[*PLATE, .0001], **loose('metal', .055)),
        dict(name='head', model='cylinder_head', at=[0, 0, 0]),
        dict(name='bench', model='valve_bench', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.26, -.42, .36), target=(-.04, -.015, .07), fov=43),
           dict(eye=(-.03, .09, .55), target=(-.04, 0, .06), fov=45)])


def success(r):
    """The stem passes through all three bores. Feet on the deck, plate resting on both ground ends."""
    def seated(name, play):
        R, base = r.frame(name)
        _, top = r.frame(name+'/upper')
        return (abs(base[2]-.080) < .001 and r.tilt(name) < 3 and
                max(np.linalg.norm(p[:2]) for p in (base, top+.027*R[:, 2])) < play and
                abs(top[2]+.027-plate[2]) < .001)
    _, plate = r.frame('plate')
    parts = ('inner', 'outer', 'plate')
    return dict(inner_seated=seated('inner', .0032), outer_seated=seated('outer', .0092),
                plate_on_stem=np.linalg.norm(plate[:2]) < .0022 and abs(plate[2]-.134) < .001 and r.tilt('plate') < 3,
                still=max(r.speed(n) for n in parts) < .02, released=r.released(*parts))


def demo():
    keys = []
    along_y = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])

    def move(dt, xy, z, gap):
        keys.append(((keys[-1][0] if keys else 0)+dt, (*xy, z), rotation, gap))

    centre = (0., 0.)
    for xy, z, diameter, seat, rotation in [
            (INNER, .046, .022, .080, along_y),
            (OUTER, .046, .036, .080, along_y),
            (PLATE, .0096, .039, .134, np.eye(3))]:
        wide, grip = diameter+.017, diameter-.003
        move(.78, xy, .211, wide)
        move(.18, xy, .211, wide)
        move(.85, xy, z, wide)
        move(.21, xy, z, wide)
        move(.38, xy, z, grip)
        move(.22, xy, z, grip)
        move(.94, xy, .212, grip)
        move(.18, xy, .212, grip)
        move(.93, centre, .212, grip)
        move(.22, centre, .212, grip)
        move(.64, centre, z+seat+.002, grip)
        move(.22, centre, z+seat+.002, grip)
        move(.33, centre, z+seat+.002, wide)
        move(.18, centre, z+seat+.002, wide)
        move(.49, centre, .211, wide)
    move(.6, (-.12, .01), .235, .055)
    return path(keys)
