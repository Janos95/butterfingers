"""Source: https://holoassist.github.io/ (dataset) | 155–168 s | Licence: CDLA-Permissive-2.0

a chain. Both ink cartridges of a small printer are changed: the new colour one and the new black one go into the carriage, then the inner flap is shut.

From HoloAssist, z153-aug-25-22-printer_small, 155 to 168 s (CDLA-Permissive-2.0), an HP DeskJet 2720e. Seen there: the old cartridges come out first (148 to 154 s) and are laid on the desk; the new colour one is taken from the desk,
goes slanted into the left place, its front end low, and is pushed up at the front until it catches (155 to 162 s); the same with the black one at the right (163 to 167 s); the flap, which lay open on the tray, is swung up and shut.
The right hand does all of it, the left steadies the printer. A cartridge is a black body under a thin lid that sticks out in front; the colour one's lid is magenta, the black one's black, both with a white label.
Sizes: printer 425 x 304 x 154 mm (its maker); with it as the ruler, +-7 %: window 271 x 85 mm, flap 65 mm high with a pull 33 mm wide, cartridges 28 mm wide, 29 mm high without the print head, 34 mm apart. How far behind the front they
sit cannot be told from the film (45 to 80 mm); here 50.
Guessed: depth of a cartridge (46 mm), its print head, play (.6 mm to each side, 1.8 mm above), the catch: in each place two sprung pawls under the lid's side edges (1.2 N/mm), weights, friction of the carriage (1.5 N).
STAND-INS: the start is the film at 155 s, old cartridges out (our fingers, 18 mm high, do not get between a seated cartridge and the window's upper edge to press it down). The new ones stand lid up, leaning on their print heads; in the
film they lie lid down. The old ones lie right of the printer, in the film in front of it. The flap's hinge is stiff enough (.03 N m) to stay half open. The printer is fixed (3.4 kg on rubber feet, and held in the film). The tray stays open.
What is hard: (a) the push that seats a cartridge also shoves the carriage aside; (d) one that is pushed in but not up until it catches lies 2 mm low, and the flap shuts in front of it all the same. The desk wants the hand steep, the
window wants it level: our path sets each cartridge down on the tray once and takes it again. Closed, the fingers are as wide as a place between its walls (28.8 and 29.2 mm); one finger alone fits.
The path is ours, 31 s.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import catch, loose

FRONT, BASE, STALL = .050, .065, .017                    # as in models/pressure_cooker.py: a seated cartridge's body, the stalls' middles
LEAN = 17.                                               # a cartridge on the desk stands on its front edge and its print head
Q0 = -.030                                               # where the carriage stands


def at(x, y, yaw, lean=0., over=False):
    """Pose of a cartridge on the desk: lid up, leaning on its print head, or lid down"""
    c, s = np.cos(np.radians([yaw, lean])), np.sin(np.radians([yaw, lean]))
    Z, X = np.array([[c[0], -s[0], 0], [s[0], c[0], 0], [0, 0, 1]]), np.array([[1, 0, 0], [0, c[1], -s[1]], [0, s[1], c[1]]])
    return dict(at=[x, y, .0292 if over else .0004], quat=mat_quat(Z @ (np.diag([-1., 1, -1]) if over else X)).tolist())


NEW = dict(colour=(-.215, -.130, 8.), black=(-.290, -.125, -6.))
scene = dict(
    title='Fit the two new ink cartridges that stand on the desk left of the printer: the one with the magenta lid in the left place of the carriage, the all black one in the right place, both clicked in and level, and shut the white flap in front of them',
    task='holo_z153_155_168', exposure=1.5, clearance=.6,
    objects=[
        *[dict(name=n, model=('deskjet_ink', dict(colour=n == 'colour')), **at(*p, LEAN), **loose('plastic', .042)) for n, p in NEW.items()],
        dict(name='old_black', model='deskjet_ink', **at(.215, -.110, 20., over=True), **loose('plastic', .032)),
        dict(name='old_colour', model=('deskjet_ink', dict(colour=True)), **at(.205, -.190, -15., over=True), **loose('plastic', .032)),
        dict(name='printer', model='deskjet_printer', at=[0, 0, 0], joints=dict(
            carriage=dict(mass=.12, friction=1.5, damping=1.5, mu=.25, q0=Q0),
            **{n: dict(mass=.003, friction=.05, damping=2.5, mu=.2, stiffness=1200., rest=-.0010) for n in ('pawl_1', 'pawl_2', 'pawl_3', 'pawl_4')},
            flap=dict(mass=.060, friction=.032, damping=.002, mu=.35, angle=-15., **catch(3., .06, np.pi/2)))),
        dict(name='counter', model='deskjet_counter', at=[0, .0, 0]),
        dict(name='room', model='deskjet_room', at=[0, .1, 0]),
    ],
    views=[dict(eye=(.27, -.52, .36), target=(-.07, -.02, .04), fov=50), dict(eye=(-.10, -.26, .16), target=(-.03, .05, .075), fov=50)],
)


def success(r):
    C, c = r.frame('printer/carriage')
    y = r.frame('hand')[1]
    out, seen = {}, {}
    for n, s in (('colour', -1), ('black', 1)):
        R, t = r.frame(n)
        d, U = (t-c) @ C-[s*STALL, FRONT, BASE], C.T @ R
        lean = float(np.degrees(np.arcsin(np.clip(U[2, 1], -1, 1))))
        out[f'{n}_in_its_place'] = bool(abs(d[0]) < .002 and abs(d[1]) < .0015 and U[0, 0] > .99)
        out[f'{n}_clicked_in'] = bool(abs(d[2]) < .0010 and abs(lean) < 1.5)
        seen.update({f'{n}_side_mm': 1e3*d[0], f'{n}_deep_mm': 1e3*d[1], f'{n}_high_mm': 1e3*d[2], f'{n}_lean_deg': lean})
    q = r.angle('printer/flap')
    return dict(**out, flap_shut=q > 88.5, still=max(r.speed(n) for n in NEW) < .03, released=min(np.linalg.norm(r.points(n)-y, axis=1).min() for n in NEW) > .03, **seen, flap_deg=float(q))
