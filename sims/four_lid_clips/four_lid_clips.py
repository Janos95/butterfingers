"""Source: https://huggingface.co/datasets/agibot-world/AgiBotWorld2026/resolve/main/PhysicalReasoning/opensourcev4-20261001/lerobot/task_87261/02/videos/chunk-000/observation.images.top_head/episode_000000.mp4 | 0.6–29.6 s | Licence: CC BY-NC-SA 4.0

AgiBot World 2026, PhysicalReasoning 87261/02 episode 0. Flip the square
lid, place it on the glass container, fold both opposing pairs of clips.
Assume a 138 mm rim from the gripper scale. Dimensions, hinge resistance,
weights and friction estimated. Rigid hooks swing under the lip without
simulating the flex of a snap fit. Omit the two unused lids. Both hands
share the flip here and reach around the tub for the second pair.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from tools.run import path

CLIPS = ('east','north','west','south')
scene = dict(
    title='Turn the square lid label side up, seat it on the glass box and fold all four clips down under the rim. Leave the box standing and let go with both hands.',
    task='four_lid_clips', hands=2, exposure=1.1, head=[0,-.46,.55],
    objects=[
        dict(name='lid', model='four_tab_lid', at=[-.065,.178,.0064], quat=[1,0,0,0], mass=.084, friction=.55,
             joints={n:dict(mass=.007, damping=.0015, friction=.006, mu=.62) for n in CLIPS}),
        dict(name='box', model='square_glass_tub', at=[.045,-.046,.0002], mass=.44, friction=.52),
        dict(name='table', model='table', at=[0,0,0]),
        dict(name='room', model='room', at=[0,0,0])],
    views=[dict(eye=(.09,-.56,.58), target=(0,.06,.07), fov=44),
           dict(eye=(.32,-.32,.26), target=(.045,-.046,.06), fov=42)])


def success(r):
    a,p = r.frame('lid')
    b,t = r.frame('box')
    d = b.T @ (p-t)
    turn = b.T @ a
    angles = [r.angle('lid/'+n) for n in CLIPS]

    def under_rim(name):
        # Middle of the inward face of the hook, seen from the tub.
        q, u = r.frame('lid/'+name)
        x, y, z = b.T @ (q @ [.016, 0, -.007] + u - t)
        return max(abs(x), abs(y)) < .069 and z < .054

    return dict(seated=max(abs(d[:2]))<.004 and abs(d[2]-.061)<.002 and turn[2,2]>.9995 and max(abs(turn[0,:2]))>.998,
                standing=r.tilt('box')<4 and abs(t[2])<.002, clipped=min(angles)>83 and all(under_rim(n) for n in CLIPS),
                released=r.released('lid','box'), still=max(r.speed(n) for n in ('lid','box'))<.02,
                offset_mm=1000*np.linalg.norm(d[:2]), lowest_deg=min(angles))


def rot(axis, deg):
    return Rotation.from_euler(axis,deg,degrees=True).as_matrix()


def demo():
    def hand(side):
        keys = []
        def grip(t, c, roll, angle, gap, reach=20):
            R = rot('x',-roll) @ rot('z',0 if side==1 else 180)
            F = R @ rot('y',angle)
            p = np.array(c) + R @ [72,0,2] + F[:,0]*reach
            keys.append((t,p*.001,F[:,[1,2,0]],gap*.001))
        start = [-65,178,6.2]
        grip(0,start,180,42,76,136)
        grip(.95,start,180,42,76)
        grip(1.2,start,180,42,76)
        grip(1.5,start,180,42,50)
        grip(1.75,start,180,42,50)
        grip(2.7,[-65,178,210],180,42,50)
        for u in np.linspace(0,1,41):
            grip(3+3*u,[-65+110*u,178-224*u,210],180*(1-u),42-74*u,50)
        grip(6.25,[45,-46,210],0,-32,50)
        grip(7.25,[45,-46,72],0,-32,50)
        grip(7.6,[45,-46,62],0,-32,50)
        grip(7.9,[45,-46,62],0,-32,76)
        grip(8.3,[45,-46,62],0,-32,76,105)
        def press(t, yaw, angle):
            D = rot('z',yaw)
            R = rot('z',(-90 if yaw%180==0 else 0)+(180 if side==1 else 0))
            def move(dt, radius, z):
                p = np.array([45,-46,63])+D @ [radius,0,z]
                keys.append((t+dt,p*.001,R,.002))
            move(0,95,100)
            move(.55,95,40)
            for u in np.linspace(0,1,25):
                a = np.radians(angle+(89-angle)*u)
                move(.8+u,72+21*np.cos(a)+12*np.sin(a),-21*np.sin(a)+12*np.cos(a))
            move(2,84,-20)
            move(2.35,120,-18)
            move(2.9,120,110)
        press(9.3,0 if side==1 else 180,-35)
        press(13.3,90 if side==1 else -90,10)
        return path(keys)
    return np.concatenate([hand(1),hand(-1)],axis=1)
