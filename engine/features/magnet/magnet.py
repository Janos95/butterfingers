from engine.features import PairForce, Field

effect = PairForce(
    source=Field('magnet', 'N', positive=True),
    target=Field('armature', 'm', positive=True),
)


def configure(obj, body):
    if 'mass' not in obj:
        raise ValueError('A magnet or recess needs a loose part')
    if 'magnet' in obj:
        body['bit'] = True
    else:
        body['recess'] = float(obj['armature'])
