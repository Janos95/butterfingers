"""Source: https://zenodo.org/records/7011493 | 56–94 s | Licence: CC BY 4.0

two arms, chain of four. Get the Mobilefuge, a printed hand centrifuge, ready: rotor onto the motor's shaft, two tubes into its slanted holes, lid screwed on. Film: zenodo.org/records/7011493, 56 to 94 s, CC BY 4.0.

As in the film: the black funnel is lowered into the blue jar until its stem's hole of 2.32 mm finds the shaft of 2 mm and stands on the motor; a tube goes into each of the two holes in the funnel's wall, slanted by 50 degrees; the lid goes over the
jar's rim and is turned (clockwise) until its plate lies on the rim. The lid is wider (104) than a hand opens, so both hands carry and turn it between them.
Sizes: the makers' own drawings (jar, lid, rotor as STL and SCAD, zenodo 7032655, CC BY 4.0), +-.1 mm: jar 95 wide, inside 90, threads of two ridges, 21.6 mm a turn, 1.25 high. From the film: motor's top 40 mm under the rim, shaft 8 mm long and about 2 thick
(+-.3). Tubes: common 1.5 ml ones, 10.7 wide. Weights guessed: jar with motor .165 kg, rotor 11 g, tube 1.2 g, lid 40 g.
STAND-IN: the rotor slides onto its shaft with .16 mm of air a side (in the film it is pressed on); the shaft does not turn, the rotor turns on it; the crossed knurl is printed on the upright grip ribs; the cable is left out, its plug sits in the window; the bottom is on already.
In the film the parts come from outside the picture; here they lie on the table, the rotor on its stem. Equipment beyond the film's portrait crop and the lighting are estimated.
Hidden: shaft and hole under the funnel; the lid's threads. The lid also goes on over a tube that lies in the funnel or a tube left out.
PATH: our own, 54 s; a tube is held across its hinge and tab, square to the jaws and lightly: harder, or askew, it turns or springs out.
"""
import numpy as np
from engine.materials import loose

ROTOR, TUBE_R, TUBE_L, LID = (.150, -.055), (.150, .060), (-.150, .060), (0., -.150)
SINK = np.radians(4.4)                                   # a tube lies on its cap and its tip, hinge and tab level


def lying(s):
    """Turn of a lying tube whose cap points to the jar (s = 1: from the right)."""
    from scipy.spatial.transform import Rotation
    z = np.array([-s*np.cos(SINK), 0, np.sin(SINK)]); x = np.array([0, 1., 0]); y = np.cross(z, x)
    return Rotation.from_matrix(np.stack([x, y, z], 1)).as_quat().tolist()


scene = dict(
    title='Get the small centrifuge ready: the black rotor sits all the way down on the motor shaft inside the blue jar, one tube sits fully in each of its two slanted holes, the black lid is screwed onto the jar as far as it goes, and both hands have let go', task='assemble_centrifuge', hands=2, head=[0, -.5, .6],
    objects=[
        dict(name='jar', model='centrifuge_jar', at=[0, 0, .0002], **loose('plastic', .165)),
        dict(name='rotor', model='centrifuge_rotor', at=[*ROTOR, .0002], **loose('plastic', .011)),
        dict(name='tube_r', model='centrifuge_tube', at=[*TUBE_R, .0066], quat=lying(1), **loose('plastic', .0012)),
        dict(name='tube_l', model='centrifuge_tube', at=[*TUBE_L, .0066], quat=lying(-1), **loose('plastic', .0012)),
        dict(name='lid', model='centrifuge_lid', at=[*LID, .0002], yaw=90, **loose('plastic', .040)),
        dict(name='table', model='centrifuge_bench', at=[0, .22, 0], yaw=180),
        dict(name='room', model='centrifuge_room', at=[0, 0, -.74]),
    ],
    floor=-.74,
    views=[dict(eye=(.02, -.50, .40), target=(0, -.03, .05), fov=45), dict(eye=(.40, -.35, .30), target=(.02, 0, .06), fov=45)],
)


HUB, OPEN, A = .0561, .0790, np.radians(50)              # in the jar's frame: motor's top, lid's lower edge when shut
AXIS, FOOT = np.array([np.sin(A), 0, -np.cos(A)]), np.array([.041, 0, .0014])      # rotor's frame: a slanted hole's axis outwards, and the point on it 32.4 mm below the place of a tube's collar


def success(r):
    (J, j), (R, q), (L, l) = r.frame('jar'), r.frame('rotor'), r.frame('lid')
    lean = lambda M, N: np.degrees(np.arccos(np.clip((M.T @ N)[2, 2], -1, 1)))
    a, b, out = J.T @ (q-j)-[0, 0, HUB], J.T @ (l-j)-[0, 0, OPEN], {}
    holes = []
    for n in ('tube_r', 'tube_l'):
        T, t = r.frame(n); T, t = R.T @ T, R.T @ (t-q); s = 1 if t[0] > 0 else -1; u = AXIS*[s, 1, 1]; d = t-FOOT*[s, 1, 1]; up = -d @ u
        holes.append((s, 1e3*up-32.4, 1e3*np.linalg.norm(d+up*u), np.degrees(np.arccos(np.clip(-T[:, 2] @ u, -1, 1)))))
    free = [np.linalg.norm((r.frame(h)[1]-j)[:2]) > .062 or (r.frame(h)[1]-j)[2] > .115 for h in ('hand', 'hand2')]      # both jaws off the lid by half a centimetre
    return dict(rotor_on_shaft=-.0006 < a[2] < .0010 and np.hypot(*a[:2]) < .0006 and lean(J, R) < 2.5, tubes_in=holes[0][0] != holes[1][0] and all(-1 < s < 4 and o < 1.2 and t < 10 for _, s, o, t in holes),
                lid_shut=-.0008 < b[2] < .0010 and np.hypot(*b[:2]) < .002, lid_level=lean(J, L) < 1, stands=J[2, 2] > .999 and abs(j[2]) < .002, still=max(r.speed(n) for n in ('jar', 'lid')) < .02, let_go=all(free),
                rotor_mm=1e3*a[2], rotor_off=1e3*np.hypot(*a[:2]), deep_1=holes[0][1], off_1=holes[0][2], tilt_1=holes[0][3], deep_2=holes[1][1], off_2=holes[1][2], tilt_2=holes[1][3], open_mm=1e3*b[2], lid_lean=lean(J, L), turned=np.degrees(np.arctan2(*(J.T @ L)[[1, 0], 0])))
