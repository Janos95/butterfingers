"""Source: https://archive.org/details/Replacing-the-Keyboard-on-my-ECS-536-Notebook_2009-02-12_c0gg?start=100 | 100–166 s | Licence: CC BY-SA 3.0 US

c0g, Replacing the Keyboard on my ECS 536 Notebook. From locking the
ribbon with the board inverted through turning and seating it. The tail
starts in the socket. Omit the later trim refit. Based on 18.8 mm key
pitch. Estimated mass, latch (the gloves hide it), ribbon routing, bay
and gaps. A foam repair stand and more overhang for the robot wrists.
"""
import numpy as np
from engine.materials import loose
from tools.run import path

H = .110


def ribbon():
    # Four parallel flexible leads stand in for the laminated flex.
    # Estimate mass per length from .45 kg/m2. Bending for 0.1 mm
    # polyester, E=4.7 GPa, effective width 5.0 mm per lead.
    return [dict(name='lead'+str(i), radius=.0009, step=.0085, clear=0,
                 EI=1.96e-6, density=.00225, friction=.25, rgb=(.94,.80,.56),
                 start=dict(to='board', at=[x,-.037,-.0009], dir=[0,-1,-.55]),
                 end=dict(to='tail', at=[x,-.009,.00092], dir=[0,-1,0]),
                 points=[[x,-.078,H+.046],[x,-.057,H+.037],[x,-.021,H+.018]])
            for i,x in enumerate(np.linspace(-.0075,.0075,4))]


scene = dict(task='seat_keyboard', hands=2, exposure=.7,
    title=('Press the orange socket lock down to secure the keyboard ribbon. Turn the keyboard over, '
           'keeping the blue ribbon end in the socket, and fit it keys up in the laptop recess with '
           'the space bar next to the touchpad. Leave the keyboard seated flat and both hands clear.'),
    objects=[dict(name='board', model='keyboard_insert', at=[0,-.14349,H+.03865], quat=[-.99950656,0,0,.03141076], **loose('plastic',.185)),
             dict(name='tail', model='keyboard_tail', at=[0,-.0005,H+.016], **loose('plastic',.0013)),
             dict(name='case', model='keyboard_chassis', at=[0,0,H], **loose('plastic',2.6),
                  joints=dict(lock=dict(mass=.001, friction=.8, damping=.12))),
             dict(name='stand', model='service_riser', at=[0,0,0]),
             dict(name='table', model='table', at=[0,0,0]),
             dict(name='room', model='room', at=[0,0,0])],
    cables=ribbon(),
    views=[dict(eye=(.15,-.456,.71),target=(0,-.022,.155),fov=45),
           dict(eye=(-.28,-.26,.53),target=(0,-.044,.141),fov=41)])


def success(r):
    def corners(name,w,d):
        M,p = r.frame(name)
        a = np.array([[x,y,0] for x in (-w,w) for y in (-d,d)])
        return r.local(.001*a@M.T+p,'case')*1000-a
    board = corners('board',143,55)
    tail = corners('tail',14,9)
    return dict(locked=r.angle('case/lock')>.0026,
                connected=(abs(tail-[0,0,16])<[1.2,1.3,.65]).all(),
                seated=(abs(board-[0,0,24])<[2.1,2.1,1]).all(),
                still=max(r.speed(n) for n in ('board','case','tail'))<.015,
                clear=r.released('board','case','tail'),
                offset_mm=abs(board-[0,0,24]).max(), travel_mm=r.angle('case/lock')*1000)


def demo(right=1,left=1):
    from scipy.spatial.transform import Rotation

    def hand(s, flip):
        grip = Rotation.from_euler('y',90*s,degrees=True).as_matrix() @ np.diag([flip,flip,1])
        k = []

        def add(t,x,y,z,R,g):
            k.append((t,np.array([s*x,y,z+H*1000])*.001,R,g*.001))

        if s == 1:
            vertical = np.diag([flip,flip,1])
            for t,z in [(0,66),(.2,36),(.38,29.1),(.64,29.1),(1,136)]:
                add(t,0,2.6,z,vertical,1)
            add(2.42,184,-178,69,grip,17)
        else:
            add(0,184,-178,69,grip,17)
        add(2.65,177,-178,35,grip,17)
        add(3.05,137,-178,35,grip,17)
        add(3.32,137,-178,35,grip,3)
        add(3.58,137,-178,35,grip,3)

        def carry(t, y, z, angle):
            rot = Rotation.from_euler('x',angle,degrees=True).as_matrix()
            p = rot @ [0,35,4]
            add(t,137,y+p[1],z+p[2],rot@np.diag([1,-1,-1])@grip,3)

        carry(3.97,-134,63,180)
        carry(4.35,-98,74,180)
        for i in range(1,31):
            a = i/30
            carry(4.35+a*2.1,-98+98*a,74+21*np.sin(a*np.pi),180*(1-a))
        carry(6.75,-4,59,19)
        carry(7.05,-6,49.7,28)
        carry(7.3,-6,49.7,28)
        end = Rotation.from_euler("x",-152,degrees=True).as_matrix()@grip
        add(7.54,137,23,69.66,end,10)
        add(7.81,193,23,69.66,end,10)
        add(8.2,217,12,118,end,20)
        add(8.85,217,12,118,end,20)
        return path(k)
    return np.concatenate([hand(1,right),hand(-1,left)],axis=1)
