"""Source: https://se3labs.ai/benchmark/tasks/INDUSTRIAL-10/teleop.gif | 0–4.5 s | Licence: CC BY 4.0

SE3 Labs INDUSTRIAL-10, route-pipe-through-supports (data CC BY 4.0): the end of a coiled plastic pipe goes through two supports in a row, then round a bend into a third that is turned by 90 degrees.

Sizes from the makers' drawing on their 25 mm grid: pipe 6.5 mm, supports 64 x 16.5 mm, screws 50 mm apart, arch 17.6 mm wide, rows 75 mm apart; the third one 75 mm further and 100 mm behind.
Assumed: hole 10 mm, height of the support 14.5 mm, pipe of soft PU (EI .002 N m2, 20 g/m, friction .35).
STAND-INS: the coil has 2 turns instead of some 10 (.8 m of pipe instead of about 2.7), its shape at rest is the coil as it lies there; its paper tag is left out; the pipe is a six-sided tube without loss inside: in the air it swings longer than real plastic.
The demo uses two arms; here one arm does it: slide the coil up to the supports, thread, let go, take the end again on the far side, and slide the coil after it, or the pipe springs back out.
Known limit: pressing the coil hard against a support can exceed the engine's room for contacts, which ends the try with an error.
"""
from pathlib import Path

import numpy as np

from engine.strands import curled

AT = [(0., 0., 0), (.075, 0., 0), (.150, .100, 90)]      # supports: place and turn; the holes run along x, the third one's along y
D = .0065
COIL = np.array([-.330, .015])


def coil():
    """Two turns inwards on the board. The free end leaves the outer turn towards the supports. Close stations near the free end."""
    w = np.linspace(0, 2, 2001); r = .060-.0075*w; an = -np.pi/2-2*np.pi*w
    p = np.stack([COIL[0]+r*np.cos(an), COIL[1]+r*np.sin(an), .0036+0*w], 1)
    t = np.linspace(0, 1, 200)[:-1, None]; a, b, c = [np.array([COIL[0]+x, COIL[1]+y, .0036]) for x, y in ((.115, -.046), (.055, -.060), (0, -.060))]
    q = np.concatenate([(1-t)**2*a+2*t*(1-t)*b+t*t*c, p]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    u = [0.]
    while u[-1] < s[-1]: u.append(u[-1]+(.006 if u[-1] < .40 else .012))
    u = np.array(u)*s[-1]/u[-1]
    return np.stack([np.interp(u, s, q[:, k]) for k in range(3)], 1)


REST = coil()
file = Path(__file__).with_suffix('.npz')
pipe = curled('pipe', REST, REST, [0, 0, 1], D, .020, 2e-3, .35, colour=(.85, .28, .06))
pipe['strip'] = dict(pipe['strip'], firm=pipe['strip']['firm']/10, side=pipe['strip']['side']/100)       # its skin gives like soft plastic (2.8 MPa); ten times faster
scene = dict(
    title='Thread the free end of the coiled orange pipe through all three white supports: through the two in one line first, then round the bend and through the third one, so that it looks out behind it', task='pipe_through_straps', exposure=.5,
    objects=[*[dict(name=f'support_{i+1}', model='strap', at=[x, y, .0001], yaw=a, friction=.3) for i, (x, y, a) in enumerate(AT)], dict(name='board', model='pipe_board', at=[-.05, .02, 0])],
    sheets=[pipe], physics=dict(substeps=3, searches=3),
    views=[dict(eye=(-.08, -.42, .52), target=(-.08, .03, .0), fov=52), dict(eye=(.42, -.12, .20), target=(.07, .04, .0), fov=40)])


def through(x, i):
    """Does the pipe run through support i, inside its arch? Which way its free end (station 0) points: 1 along the hole, -1 against it, 0 not through."""
    px, py, a = AT[i]; c, s = np.cos(np.radians(a)), np.sin(np.radians(a)); q = (x[:, :2]-[px, py]) @ np.array([[c, -s], [s, c]]); way = 0
    for k in np.flatnonzero(q[:-1, 0]*q[1:, 0] <= 0):
        w = q[k, 0]/(q[k, 0]-q[k+1, 0]+1e-12); y, z = q[k, 1]+w*(q[k+1, 1]-q[k, 1]), x[k, 2]+w*(x[k+1, 2]-x[k, 2])
        if abs(y) < .005 and 0 < z < .010: way += 1 if q[k, 0] > q[k+1, 0] else -1
    return way


def success(r):
    c = r.sheet('pipe'); x = c.p.reshape(-1, 6, 3).mean(1)
    if sum(through(x[::-1], i) == 1 for i in range(3)) > sum(through(x, i) == 1 for i in range(3)): x = x[::-1]      # the coil's inner end will do as well
    return dict(**{f'through_{i+1}': through(x, i) == 1 for i in range(3)}, looks_out=bool(x[0, 1] > AT[2][1]+.0125), let_go=c.let_go(), still=c.still() < .005)
