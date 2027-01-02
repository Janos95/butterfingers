#!/bin/bash
# Build engine/build/libmesh.so for the visible card, or run the same kernels on the CPU.
set -eu
cd "$(dirname "$0")"
mkdir -p build
export TMPDIR="$PWD/build"
cd cuda
fail() { echo "$1" >&2; exit 1; }
NVCC=/usr/local/cuda/bin/nvcc
[[ -x $NVCC ]] || NVCC=$(command -v nvcc || true)
ARCH=${CUDA_ARCH:-}
gpu=${CUDA_VISIBLE_DEVICES-0}
if [[ ${MESH_CPU:-0} != 1 && -x $NVCC && -n $gpu ]]; then
    if [[ -z $ARCH ]]; then
        capability=$(nvidia-smi -i "${gpu%%,*}" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null) || capability=
        if [[ $capability =~ ^[0-9]+\.[0-9]$ ]]; then ARCH=sm_${capability/./}; fi
    fi
else
    ARCH=
fi
if [[ -z $ARCH ]]; then
    echo "Building Many Hands for CPU (${CXX:-c++})"
    cd ../..
    exec python3 -m engine.cpu.build
fi
echo "Building Many Hands for NVIDIA GPU ($ARCH)"
command -v g++-14 >/dev/null || fail "Install g++-14 and put it on PATH before building."
BASE_FLAGS="-ccbin g++-14 -std=c++17 -arch=$ARCH -O3 --default-stream per-thread -Xcompiler=-fPIC -dc"

# Hash all sources the same way engine/__init__.py:built() checks them, and baked-light sources as lighting.py checks them.
source=$(cd ../.. && python3 -c 'from engine import features; features.generate(); print(features.source())')
light=$( (echo $ARCH; sed '/^\/\/ PICTURES/,$d; /\/\/ loose$/d' render.cu; sed -n '/^Sim \*mesh_create/,/^}/p' api.cu; sed '/\/\/ soft$/d' cable.cu; cat scene.h build.h cable.h) | sha256sum | cut -c1-40)

store=${HOME:-$TMPDIR}/.cache/sim-scaling/engine
mkdir -p "$store"

echo "Building the engine for $ARCH, about a minute"

# Compute exact per-.cu cache keys from transitive local #include "..." dependencies + compile flags.
readarray -t keyed < <(python3 - "$BASE_FLAGS" <<'PY'
import hashlib, pathlib, re, sys
flags = sys.argv[1].encode()
inc = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)
cache = {}
def deps(name):
    if name in cache:
        return cache[name]
    seen = set()
    stack = [name]
    while stack:
        f = stack.pop()
        if f in seen:
            continue
        p = pathlib.Path(f)
        if not p.exists():
            continue
        seen.add(f)
        for m in inc.findall(p.read_text(errors='ignore')):
            if m not in seen:
                stack.append(m)
    res = sorted(seen)
    cache[name] = res
    return res

# Fast hardware reciprocal/sqrt (<=2 ULP) without --use_fast_math so IEEE NaN/Inf/isfinite semantics stay intact.
# Not for pictures: with it, rays read outside their memory in some scenes.
fast = '--prec-div=false --prec-sqrt=false'
for p in sorted(pathlib.Path('.').glob('*.cu')):
    extra = '' if p.name == 'render.cu' else fast
    h = hashlib.sha256(extra.encode())
    h.update(b'dc3\0' + flags + b'\0' + p.name.encode() + b'\0')
    for d in deps(p.name):
        h.update(d.encode() + b'\0')
        h.update(pathlib.Path(d).read_bytes())
        h.update(b'\0')
    print(f'{p.name}|{h.hexdigest()[:24]}|{extra}')
PY
)

# Host-only stamp object (~50 ms): isolates SOURCE/LIGHT_SOURCE hashes from all .cu files.
g++-14 -O2 -fPIC -DSOURCE="\"$source\"" -DLIGHT_SOURCE="\"$light\"" -c stamp.cc -o ../build/stamp.o

parts=() jobs=()
for line in "${keyed[@]}"; do
    IFS='|' read -r f key extra <<< "$line"
    part="$store/$key.o"
    parts+=("$part")
    (
        flock 9
        if [ -f "$part" ]; then
            touch "$part"
        else
            for ((;;)); do
                for slot in 1 2 3 4 5 6; do exec 8>"$store/slot.$slot"; flock -n 8 && break 2; done
                sleep 1
            done
            "$NVCC" $BASE_FLAGS $extra -c "$f" -o "$part.new.o"
            mv "$part.new.o" "$part"
        fi
    ) 9>"$store/$key.lock" & jobs+=($!)
done
for j in "${jobs[@]}"; do wait "$j"; done

# Device-link only when any object changed or dlink.o is missing.
dlink_key=$( (echo "dlink2 $ARCH"; printf '%s\n' "${parts[@]}") | sha256sum | cut -c1-24)
dlink="$store/dlink-$dlink_key.o"
(
    flock 9
    if [ -f "$dlink" ]; then
        touch "$dlink"
    else
        "$NVCC" -ccbin g++-14 -arch=$ARCH -Xcompiler=-fPIC -dlink "${parts[@]}" -o "$dlink.new.o"
        mv "$dlink.new.o" "$dlink"
    fi
) 9>"$store/dlink-$dlink_key.lock"

"$NVCC" -ccbin g++-14 -arch=$ARCH -shared "${parts[@]}" "$dlink" ../build/stamp.o -o ../build/libmesh.so.tmp
mv -f ../build/libmesh.so.tmp ../build/libmesh.so
echo 'Built engine/build/libmesh.so'
find "$store" -name '*.o' -mtime +3 -delete
find "$store" -name '*.lock' -mtime +3 -delete
