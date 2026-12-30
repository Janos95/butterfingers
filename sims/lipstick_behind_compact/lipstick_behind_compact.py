"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0234/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=8404.920,8423.480 | 8404.920–8423.480 s | Licence: CC BY 4.0

Lay the black lipstick behind the powder compact (behind as the outside camera sees it, which looks from the left; for the person it is the right). Recording: hifi4_arrange_the_cosmetics_neatly_on_the_dressing_table__0234_522, right hand, only the last of its four moves (11.3 to 15.3 s).

The person lines up a pale sponge, a green sponge, a compact and a lipstick, one after the other. Here the first three lie in their places already. The jaws close on the lipstick at 12.2 s,
turn it, set it down beside the compact at 14.0 s and open at 14.5 s. Places from clicks in the wrist video and from the hand's own path (3 to 8 mm); the compact is 70 mm wide, the lipstick 21 mm.
A guess: length of the dresser (94 cm), its legs and front, what stands behind; the mirror is dull on purpose. Sponges are stiff here.
"""
import numpy as np

from engine.materials import loose

C, YAW, H = (.141, .247), 3.8, .760                        # middle between the dresser's two small drawers; how it stands; its height
COMPACT = (.2095, .0895)


scene = dict(
    title='Lay the black lipstick on the table just behind the square black compact', task='hifi4_arrange_the_cosmetics_neatly_on_the_dressing_table__0234_522', exposure=.6,
    objects=[
        dict(name='lipstick', model='black_lipstick', at=[.2415, .1840, .0001], yaw=47, **loose('plastic', .022)),
        dict(name='compact', model='makeup_compact', at=[*COMPACT, .0001], yaw=6, **loose('plastic', .075)),
        dict(name='green_sponge', model='puff', at=[.1160, .0800, .0001], yaw=-20, **loose('foam', .012)),
        dict(name='pale_sponge', model=('puff', dict(rgb=(.90, .76, .70), length=.056, width=.042, high=.026)), at=[.0430, .0830, .0001], yaw=25, **loose('foam', .012)),
        dict(name='dresser', model='cream_dresser', at=[*C, -H], yaw=YAW),
        dict(name='card', model='flat_card', at=[-.105, .270, .0913], yaw=YAW+8),
        dict(name='room', model=('storage_hall', dict(x0=-1.5, x1=2.9, y0=-3.0, y1=.215, floor='epoxy')), at=[*C, -.020], yaw=YAW),
    ],
    views=[dict(eye=(.20, -.42, .50), target=(.17, .10, .03), fov=50), dict(eye=(.62, -.20, .42), target=(.20, .11, .02), fov=50)],
)


def success(r):
    p, c = r.points('lipstick'), r.track('compact')
    d = (p.max(0)+p.min(0))/2-c[-1]
    return dict(behind_compact=.055 < d[0] < .125 and abs(d[1]) < .032, lies_on_table=-.003 < p[:, 2].min() < .003 and p[:, 2].max() < .026, put_down=r.falls('lipstick') < 1.3, still=r.speed('lipstick') < .02,
                released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03,
                others_stay=all(np.linalg.norm(r.track(n)[-1][:2]-r.track(n)[0][:2]) < .06 for n in ('compact', 'green_sponge', 'pale_sponge')))
