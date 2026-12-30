from models.kit import model
from models import kit as K
from models.file_cubby import block

@model
def folding_bench():
    m = K.material('laminate', (.79, .80, .80))
    return [block('desk', (-600, -420, -32), (600, 500, 0), m),
            block('wall', (-1600, 510, -750), (1600, 540, 1600), m)]
