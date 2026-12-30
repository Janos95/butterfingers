"""Source: https://archive.org/details/youtube-F9kSnnj8_ns | 1061–1077.5 s | Licence: CC BY 3.0

Hang the outside ink tank back on the side of a printer. archive.org youtube-F9kSnnj8_ns, 1061 to 1077.5 s (CC BY 3.0).

In the film the person closes the tank, feels for the plate with two fingers and hangs the tank on it. We begin with the closed tank standing 115 mm from its place, turned by 14 degrees.
Sizes from the pictures (+-10 mm): tank 55 x 165 x 115 mm, printer 426 x 310 mm (from memory of printers of this kind), plate, its place and the round corner beside it.
GUESSED, the film never shows it clearly: two hooks 80 mm apart, 12 mm wide, 5 mm out and 9 mm up; windows 14 x 11 mm in the tank's back wall, so 1 mm of play on each side and 2 mm in
height; then the tank goes down 6 mm and hangs with its foot 5 mm above the table. Beside the hooks, or with one hook only, it stands on the table against the plate or hangs askew.
The hand can only hold the front end: only there is room for a finger between tank and printer. Pressed down too hard there, the rear end comes up off its hook.
STAND-INS: the four ink tubes from printer to tank are left out, ink is solid (tank 400 g in all), printer fixed; its inside is coarse.
CHECKED: the Franka path passes, also with rests of 10 s, overflow 0, overlap .12 mm; .5 to 3 mm off 10 of 16; nothing, open hand, fist and four ways 20 mm aside fail; turned by 1 degree the
wrong way or .5 mm too low at the hooks fails; too high does not matter, pressing and sliding down finds the hooks.
"""
import numpy as np

from engine.materials import loose

scene = dict(
    title='Hang the black ink tank on the right side of the white printer: carried by both hooks of the black plate there, upright, lying against the plate and no longer standing on the table', task='ink_tank_hung', exposure=1.,
    objects=[
        dict(name='tank', model='ink_tank', at=[.125, -.105, .0002], yaw=-14, **loose('plastic', .40)),
        dict(name='printer', model='open_printer', at=[0, 0, .0002]),
        dict(name='cloth', model='pale_white_cloth', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-2.4, x1=2.2, y0=-2.6, y1=1.7, floor='planks', back='white', left='white')), at=[0, 0, -.74]),
    ],
    views=[dict(eye=(.34, -.46, .52), target=(-.02, -.03, .06), fov=50), dict(eye=(.42, .22, .40), target=(.03, -.06, .06), fov=46)],
)


def success(r):
    R, p = r.frame('tank')
    q = np.array([[.002, y, .076] for y in (-.018, .062)])@R.T+p     # inside of the tank's back wall, 2 mm above each window
    d = q-[.0124, 0, .0812]                                          # there, when the window's upper edge rests on the hook and the wall is behind the hook's lip
    side = q[:, 1]-[-.0905, -.0105]
    lean = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
    return dict(front_hook=abs(d[0, 0]) < .0012 and -.0008 < d[0, 2] < .0020, rear_hook=abs(d[1, 0]) < .0012 and -.0008 < d[1, 2] < .0020, upright=lean < 2.5, still=r.speed('tank') < .01,
                let_go=np.linalg.norm(r.points('tank')-r.frame('hand')[1], axis=1).min() > .03, front_out_mm=1e3*d[0, 0], front_up_mm=1e3*d[0, 2], rear_out_mm=1e3*d[1, 0], rear_up_mm=1e3*d[1, 2], aside_mm=1e3*side.mean(), above_table_mm=1e3*p[2], lean_deg=lean)
