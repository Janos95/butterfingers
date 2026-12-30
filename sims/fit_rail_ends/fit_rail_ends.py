"""Source: https://huggingface.co/datasets/villekuosmanen/assemble_rail (dataset) | 1–37.4 s | Licence: Apache-2.0

villekuosmanen/assemble_rail episode 25, Apache-2.0, 1–37.4 s.
Top and both wrists. Rail about 2.15 times as long as wide, opening half its length,
plates about the width of the rail, standing on edge. Scale estimated from the
11 and 13.5 closed YAM readings (units uncalibrated) and jaw width in the wrist.
140 x 66 x 30 mm rail, 4 mm plates. STAND-IN: rigid sliding dovetails inferred
from flared notches, .6 mm depth clearance, .8 mm side play. No snap visible.
Mass, friction and relief on the toothed edge estimated. Own Franka path for both
ends in film order. Source has two sets of joint readings without calibrated bases.
"""
import numpy as np

from engine.materials import loose

scene = dict(task='fit_rail_ends', title='Fit the two black end plates into the opposite ends of the white rail. Slide both tongues fully down into their slots and let go.',
             exposure=.8, clearance=.6, floor=-.74, objects=[
                 dict(name='right', model='rail_end', at=[.137,.085,.0001], yaw=10, **loose('plastic', .013)),
                 dict(name='left', model='rail_end', at=[-.118,-.085,.0001], yaw=180, **loose('plastic', .013)),
                 dict(name='rack', model='breaker_rack', at=[0,0,.0001], **loose('plastic', .095)),
                 dict(name='bench', model='breaker_bench', at=[0,0,0]),
                 dict(name='room', model=('case_room', dict(back=.55)), at=[0,0,-.741])],
             views=[dict(eye=(.32,-.45,.42),target=(0,0,.04),fov=45)])


def success(r):
    out = {}
    for name in ('right', 'left'):
        M, o = r.frame(name)
        # Both outer edges flush and the tip inside the flared slot, either end.
        p = r.local(np.array([[0,-.03,0],[0,.03,0],[-.009,0,.015]]) @ M.T+o, 'rack')
        p[:, :2] *= 1 if p[0,0] > 0 else -1
        err = p-[[.0723,-.03,0],[.0723,.03,0],[.0633,0,.015]]
        out[name+'_seated'] = np.max(abs(err)) < .002 and r.tilt(name) < 3
        out[name+'_mm'] = 1000*np.max(abs(err))
        out[name+'_free'] = r.speed(name) < .02 and np.linalg.norm(r.points(name,'hand'),axis=1).min() > .025
    return out
