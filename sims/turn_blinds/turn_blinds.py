"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0329/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=3408.120,3426.680 | 3408.120–3426.680 s | Licence: CC BY 4.0

CC BY 4.0, HiFi-UMI-2K close_the_meeting_room_blinds__0329_245
0–18.6 s. The round knob spans about one slat pitch on the wrist camera.
Assume 28 mm by 24 mm, 60 slats on 24 mm pitch, 4 grips turning about
100 degrees each from 15 to 72 degrees of slat inclination. Transmission
and resistance estimates from the coupled joint example. Concealed linkage,
rigid panes, no backlash. Franka path ours.
"""
scene = dict(title='Turn the round knob on the door frame until the blinds are closed. Let go.',
    task='turn_blinds', exposure=.56,
    objects=[
        dict(name='frame', model='blinds_blind_drive', at=[0,0,.32],
             joints=dict(knob=dict(mass=.064,friction=.06,damping=.0002),
                         shaft=dict(mass=.12,friction=.003,damping=.0001,
                                    gear=dict(source='frame/knob',ratio=1/7)))),
        dict(name='slats', model='blind_slats_hinged', at=[-.34,.020,.32],
             joints={f'blade_{i}': dict(mass=.005,friction=0.,damping=0.,
                                        gear=dict(source='frame/shaft',ratio=1.)) for i in range(60)}),
        dict(name='partition', model='blinds_partition', at=[0,0,.32])],
    views=[dict(eye=(.33,-.74,.55),target=(-.14,0,.24),fov=42),dict(wrist=1)])


def success(r):
    return dict(closed=15+r.angle('frame/shaft')>=72,
                still=abs(r.angle('frame/shaft')-r.angle('frame/shaft',-min(len(r.states),50)))<.5,
                clear=r.frame('hand')[1][1]<-.07)
