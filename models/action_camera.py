from models.breaker_rail import block, prism, model, K


@model
def action_camera():
    rubber=K.material('action_dark',(.122,.124,.136),.82)
    metal=K.material('pin',(.62,.62,.62),.3,.75)
    glass=K.material('screen',(.04,.052,.067),.22)
    body=block('housing',(-27.5,-12,0),(27.5,12,65),rubber,1.5)
    for lo,hi in [((-16.7,-7,24),(16.7,7,68)),((-24,-6,62),(-18,6,68)),((18,-6,61),(24,6,68))]:
        K.cut(body,block('void',lo,hi,rubber))
    K.join(body,block('key',(-16.7,5.5,24),(-15.1,7,65),rubber))
    K.join(body,block('lip',(22.8,-6,63),(24,6,65),rubber,.1))
    K.join(body,block('display',(-24,-12.2,4),(24,-12,61),glass, .08))
    K.join(body,block('lens',(-25,12,3),(2,21,30),rubber,1))
    K.join(body,K.move(K.revolve('glass',[(0,0),(.009,0),(.009,.0005),(0,.0005)],glass,32),(-.0115,.021,.0165),(-90,0,0)))
    K.join(body,K.move(K.revolve('pin',[(0,-.006),(.00075,-.006),(.00075,.006),(0,.006)],metal,32),(-.021,0,.0637),(90,0,0)))
    return [body]


@model
def action_cell():
    black=K.material('cell',(.058,.061,.066),.64)
    blue=K.material('tab',(.04,.55,.83),.58)
    shape=[(-16.4,-6.6),(16.4,-6.6),(16.4,6.6),(-14.8,6.6),(-14.8,5.2),(-16.4,5.2)]
    return [prism('pack',shape,0,38.7,black,bevel=.19),prism('pull',shape,38.7,40.7,blue,bevel=.17)]


@model
def action_door():
    rubber=K.material('action_dark',(.122,.124,.136),.82)
    latch=K.material('pull',(.22,.24,.26),.59)
    top=block('door',(-24.5,-11.8,0),(24.5,11.8,5.8),rubber,.4)
    K.cut(top,block('slot',(15,-5.8,-1),(23,5.8,7),rubber))
    link=prism('slide',[(17,5.85),(17,0),(20,0),(20,-3.2),(22,-3.2),(23.5,-2.6),
                       (23.5,-2.25),(22.35,-2.25),(22.35,5.85)],-5.35,5.35,latch,'xzy',.08)
    return [top,link],dict(slide=dict(joint='slide',axis=[-1.,0.,0.],limits=[0.,.0015]))


@model
def action_desk():
    white=K.material('white_desk',(.82,.82,.81),.76)
    dark=K.material('desk_base',(.21,.22,.24),.8)
    return [block('bench',(-470,-330,-45),(470,330,0),white,2),
            block('stand',(-380,-235,-740),(380,235,-45),dark)]
