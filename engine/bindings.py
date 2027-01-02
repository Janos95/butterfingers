"""ctypes layouts and entry points for libmesh."""
import ctypes as C
import functools
import os
from pathlib import Path

from . import features, reel
from .gpu import MPS, cpu


HERE = Path(__file__).resolve().parent
F, I, P = C.c_float, C.c_int, C.c_void_p


class Camera(C.Structure):
    _fields_ = [('pose', F*7), ('fx', F), ('fy', F), ('cx', F), ('cy', F), ('circle', F), ('body', I), ('fish', I), ('env', I), ('samples', I)]


class Body(C.Structure):
    _fields_ = [('driver', I), ('ratio', F), ('tooth', F), ('prevailing', F), ('bit', I), ('recess', F), *[(k,F) for k in 'trigger stall grid_x grid_y dx dy down start depth crest arc fade face_z pilot zthread slope seat bearing bolt_k seat_k seat_mu'.split()], ('pitch', F), ('radius', F), ('span', F), ('kind', I), ('hand', I), ('group', I), ('invm', F), ('com', F*3), ('I', F*9), ('invI', F*9), ('pivot', F*3), ('axis', F*3), ('base', F*4), ('rest', F),
                ('lo', F), ('hi', F), ('damping', F), ('friction', F), ('mu', F), ('stiffness', F), ('spring', F), ('roll', F),
                ('on', I), ('slides', I), ('tie', C.c_ubyte), ('root', C.c_ubyte), ('many', C.c_ubyte), ('none', C.c_ubyte), ('drive', F), ('period', F), ('endless', I), ('hold', F), ('at', F), ('near', F), ('key', I), ('keyed', F)]


MAX_BODY, MAX_PAIR, MAX_TIE, MANY = 128, 4096, 16, 4096   # as in physics.h: bodies; pairs of them that can touch each other; bodies that hang on others by joints; contacts of a copy


class Pair(C.Structure):
    _fields_ = [('a', I), ('b', I), ('mu', F), ('roll', F)]


class Params(C.Structure):
    _fields_ = [('dt', F), ('substeps', I), ('searches', I), ('iterations', I), ('relax', I), ('cable_loops', I), ('nhand', I), ('hand', I*2), ('nlink', I), ('link', I*18), ('gravity', F*3),
                *[(k, F) for k in ('contact_hz contact_zeta pad_hz contact_k slop max_push servo_hz max_force max_torque gap_k invm_gap max_pinch '
                                   'max_gap max_lin max_ang max_jaw').split()], ('npair', I), ('pairs', Pair*144), ('mount', F*7), ('meets', C.c_uint*18), ('seated', I), ('geared', I), ('nfeature', I),
                                   ('chain', I), ('nchain', I), ('half_link', F), ('rigid_margin', F), ('fixed_steps', I),
                                   *reel.FIELDS, ('high', F*7), ('more', C.c_uint*54), ('all', P), ('features', P), ('rows', P)]


@functools.cache
def built():
    """The library beside this file, if it is built from the sources beside it: one of other sources reads the bodies wrongly and can take the shared card from everybody."""
    path = HERE/'build/libmesh.so'
    source = features.source()
    if not path.exists() or source.encode() not in path.read_bytes():
        raise RuntimeError(f'The engine in {HERE} is not built from the sources beside it: run engine/build.sh')
    return path


def prepare_gpu():
    # Many small replays on one GPU: with NVIDIA's sharing daemon they run side by side instead of taking turns.
    #   CUDA_MPS_PIPE_DIRECTORY=$MPS nvidia-cuda-mps-control -d      (MESH_ALONE=1: do not use it)
    if (MPS/'control').exists() and not os.environ.get('MESH_ALONE'):
        os.environ.setdefault('CUDA_MPS_PIPE_DIRECTORY', str(MPS))
    try:                                                 # wait for the GPU asleep: by default CUDA burns a whole CPU per process on it
        cuda = C.CDLL('libcuda.so.1')
        cuda.cuInit(0)
        cuda.cuDevicePrimaryCtxSetFlags_v2(0, 4)
    except (OSError, AttributeError):
        pass


def library():
    path = os.environ.get('MESH_LIB') or built()
    if not cpu():
        prepare_gpu()
    lib = C.CDLL(str(path))
    lib.mesh_error.restype = C.c_char_p
    lib.mesh_create.restype = P
    lib.mesh_create.argtypes = [I, P, P, P, P, P, P, I, I, I, P, I, P, I, P, P, F, P, I, I, I]
    lib.mesh_set_poses.argtypes = [P, P]
    lib.mesh_bake.argtypes = [P, I, I]
    if hasattr(lib, 'mesh_light'):
        lib.mesh_cells.argtypes = [P]
        lib.mesh_light.argtypes = [P, P, I]
        lib.mesh_light_source.restype = C.c_char_p
    lib.mesh_render.argtypes = [P, P, I, I, I, I, I, P]
    lib.mesh_lens.argtypes = [P, P]
    if hasattr(lib, 'mesh_dress'):
        lib.mesh_dress.argtypes = [P, P, I, P, F, P]
        lib.mesh_texture.argtypes = [P, I, P, I, I, I]
    lib.mesh_ids.argtypes = [P, P, I, I, I, P]
    lib.mesh_physics.argtypes = [P, P, P, I, P, P, P, P, P]
    lib.mesh_nodes.argtypes = [P, P, I]
    lib.mesh_followers.argtypes = [P, I, P]
    lib.mesh_params.argtypes = [P, P]
    lib.mesh_set.argtypes = [P, P]
    lib.mesh_get.argtypes = [P, P, P]
    if hasattr(lib, 'mesh_residuals'):
        lib.mesh_residuals.argtypes = [P, P]
    lib.mesh_contacts.argtypes = [P, I, P, P]
    if hasattr(lib, 'mesh_crowd'):
        lib.mesh_crowd.argtypes = [P, I, P, P, P, P]
    lib.mesh_step.argtypes = [P, P, I, P, P, P]
    lib.mesh_arm.argtypes = [I, I, P, P, P, P, P, P, P, C.c_double, P, I, P, P, P, P, P, P]
    lib.mesh_arm.restype = None
    lib.mesh_destroy.argtypes = [P]
    lib.mesh_destroy.restype = None
    return lib


def ptr(a):
    return a.ctypes.data_as(P)
