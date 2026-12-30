"""Source: https://holoassist.github.io/ (dataset) | 279–291.5 s | Licence: CDLA-Permissive-2.0

Put the black ink cartridge into the free stall of the printer's carriage. Recording: HoloAssist, z082-july-06-22-printer_small, 279 to 291.5 s (CDLA-Permissive-2.0), bare hands.

Two ABS clips on the sliding carriage, fixed colour cartridge. Full 896x504 frames sampled 4 Hz from 279 s.
Frame 46, empty-stall edges in frame 26 checked against occupied stall x444..500 in 46, cartridge x446..499 (~53 px across for 28 mm).
About .8 mm per side, uncertain by .6. Nub behind carriage wall hidden, estimated at .8 with return shoulder.
In the video (HP DeskJet 2700 series) the cartridge is in the hand at the start, goes in at the open front with its near end low, and is pushed up until it clicks; the free stall is the right one.
Sizes: printer 425 x 304 x 154 mm (its data sheet), and with it as the ruler, +-7 %: window 271 x 86 mm, stalls 38 mm apart, cartridge 28 x 48 x 40 mm with a 9 mm nose under its far end.
The near-edge pinch allows the carriage to slide left 44 mm while inserting, clearing the right jamb.
The tip height (5.95 mm above the nominal seat) leaves .85 mm to the lower edge of the rib.
At 20 ms sampling, the moving clips flexed .034/.039 mm outward on the passing path.
The ribs entered above the nubs, settling .45 mm low after release. No audible click is modeled.
A low entry flexed them .91/.99 mm and left the cartridge unseated.
Guesses: play (.9 mm a side), tongues, ribs, weights, friction of the carriage (1 N), everything behind the carriage.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

FRONT, BASE, PITCH = .058, .060, .038                     # as in models/ink_cartridges.py: the seated cartridge's front and underside; the free stall is half a pitch right of the carriage's middle
PRINTER = np.array([0, .10, .0001])
CARRIAGE = .012                                          # where it stands on its rod


def tilt(deg):                                            # near end low
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def spring(s):
    from engine.solids import box
    # The shoulder has two sloping faces. At rest its top is below
    # the rib. Pins follow the carriage in x during insertion.
    p,cells=box((.0016,.014,.010),(1,4,3))
    x,y,z=p.T
    root=np.flatnonzero(y==y.max())
    y[:]=np.interp(y, np.linspace(-.007,.007,5), [.002,.005,.009,.012,.016])
    z[:]=np.interp(z,np.linspace(-.005,.005,4),[-.004,.0037,.00595,.0067])
    nose=(s*x<0)&(y<=.0091)&(y>=.0049)&(abs(z-.00595)<.0001)
    x[nose]-=s*.0008
    o = np.array([CARRIAGE+PITCH/2+s*.0157, FRONT, BASE])+PRINTER
    return dict(name='clip'+str(s),stuff='ink_abs',bricks=(p,cells),start=p+o,
                parent='printer/carriage',pins=root,colour=(.8,.8,.78),
                material=dict(young=2.2e9,nu=.37,density=1050,mu=.25,radius=.0003))


START, R0 = np.array([.05, -.065, .115]), tilt(12.)
scene = dict(
    title='Put the black ink cartridge into the empty right-hand place of the carriage inside the printer, its label up, and push its front end up until it clicks in', task='ink_in_printer', exposure=.5, holding=.028, clearance=.9,
    sheets=[spring(s) for s in (-1,1)],
    objects=[
        dict(name='cartridge', model='black_ink_cartridge', at=START.tolist(), quat=mat_quat(R0).tolist(), **loose('plastic', .045)),
        dict(name='printer', model='inkjet_printer', at=PRINTER.tolist(), joints=dict(carriage=dict(mass=.12, friction=1.0, damping=1., mu=.25, q0=CARRIAGE))),
        dict(name='counter', model='printer_counter', at=[0, .275, 0]),
        dict(name='room', model='printer_room', at=[0, .1, 0]),
    ],
    views=[dict(eye=(-.20, -.42, .21), target=(.02, .12, .07), fov=45), dict(eye=(-.25, -.35, .16), target=(.02, .14, .07), fov=45)],
)


def success(r):
    R, t = r.frame('printer/carriage')
    C, c = r.frame('cartridge')
    o, U = (c-t) @ R, R.T @ C                             # the cartridge seen from the carriage, which is drawn in the printer's frame
    want = np.array([PITCH/2, FRONT, BASE])
    high = 1e3*(r.points('cartridge') @ np.array([0, 0, 1])).min()
    # seated: the front end up, its ribs above the nubs. A rib caught below its nub leaves the front low.
    return dict(in_its_place=bool(abs(o[0]-want[0]) < .002 and abs(o[1]-want[1]) < .002), clicked_in=bool(abs(o[2]-want[2]) < .0012), level=bool(np.degrees(np.arccos(np.clip(U[2, 2], -1, 1))) < 1.5 and U[0, 0] > .99),
                still=r.speed('cartridge') < .03, released=np.linalg.norm(r.points('cartridge', 'hand'), axis=1).min() > .03,
                front_low_mm=1e3*(want[2]-o[2]), out_mm=1e3*(want[1]-o[1]), low_mm=high)
