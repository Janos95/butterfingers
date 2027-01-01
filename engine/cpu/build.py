"""Compile the same translation units as CUDA, replacing launch syntax only for C++."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

from engine import features

root = Path(__file__).resolve().parents[1]
out = root/'build/cpu'
out.mkdir(parents=True, exist_ok=True)
features.generate()
cxx = os.environ.get('CXX', 'c++')
# A fused multiply-add can change which contacts survive the next step.
flags = ['-std=c++17', '-O3', '-ffp-contract=off', '-fno-math-errno', '-fno-strict-aliasing',
         '-fPIC', '-pthread', '-w', '-Icpu', '-Icuda']
if sys.platform == 'linux' and platform.machine() == 'x86_64':
    flags.append('-mtls-dialect=gnu2')                   # reach the variables of a lane without a function call
launch = re.compile(r'(\([^;\n]*?_kernel<[^;\n]*?\)|\w+_kernel)<<<(.*?)>>>\(')
cooperative = {'crowd_kernel', 'loose_kernel', 'liquid_kernel', 'bend_kernel', 'sort_kernel', 'surface_kernel'}


def call(match):
    kernel, grid = match.groups()
    sync = 'true' if kernel in cooperative else 'false'
    return f'cpu::launch<{sync}>({{{grid}}}, {kernel}, '


def compile_unit(path):
    # Slab intersections dominate rendering. Use native min/max on finite rays
    # instead of calling libm at every box. Keep the solver's IEEE arithmetic.
    extra = ['-ffinite-math-only'] if path.stem.endswith('render') else []
    if path.suffix == '.cu':
        code = launch.sub(call, path.read_text())
        code = code.replace('extern __shared__ char dyn_smem[];', 'char *dyn_smem = cpu::dynamic;')
        code = code.replace('__shared__ Shared s;', '__shared__ Shared s; if (!threadIdx.x) s = {};')
        path = out/(path.stem+'.cpp')
        path.write_text(code)
    obj = out/(path.name+'.o')
    subprocess.run([cxx, *flags, *extra, '-c', path, '-o', obj], cwd=root, check=True)
    return obj


sources = [*root.glob('cuda/*.cu'), *root.glob('cpu/*.cc')]
with ThreadPoolExecutor(max_workers=min(os.cpu_count() or 1, 8)) as pool:
    objects = list(pool.map(compile_unit, sources))
source = features.source()
lib = root/'build/libmesh.so'
subprocess.run([cxx, *flags, '-shared', *objects, 'cuda/stamp.cc', f'-DSOURCE="{source}"',
                f'-DLIGHT_SOURCE="cpu-{source}"', '-o', lib.with_suffix('.tmp')], cwd=root, check=True)
lib.with_suffix('.tmp').replace(lib)
