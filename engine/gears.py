"""Couple joints with gear ratios and racks."""
import math


def configure(engine):
    for obj in engine.sim.scene['objects']:
        for name, spec in obj.get('joints', {}).items():
            if 'gear' not in spec and 'pawl' not in spec:
                continue
            i = engine.names.index(f"{obj['name']}/{name}")
            b = engine.bodies[i]
            if 'pawl' in spec:
                n = spec['pawl']
                if (type(n) is not int or not 1 <= abs(n) <= 1000 or b['kind'] != 'hinge'
                        or 'on' not in b or 'motor' in spec or b.get('hold')):
                    raise ValueError('pawl needs a passive hinge on another body and a signed tooth count')
                b['tooth'] = math.tau/n
            if 'gear' in spec:
                gear = spec['gear']
                a = engine.names.index(gear['source'])
                src = engine.bodies[a]
                r = float(gear['ratio'])
                if (a == i or not r or not math.isfinite(r) or
                        any(x['kind'] not in ('hinge', 'slide') or x.get('endless') for x in (b, src))):
                    raise ValueError('gear needs two distinct finite-travel joints and a nonzero ratio')
                b.update(driver=a, ratio=r)
                src.setdefault('driver', -1)
    for i, b in enumerate(engine.bodies):
        seen = set()
        while i > 0:
            if i in seen:
                raise ValueError('Closed loop of gears')
            seen.add(i)
            i = engine.bodies[i].get('driver', 0)
