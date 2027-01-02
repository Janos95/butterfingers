// The subset of the CUDA runtime used by engine/cuda. Copies and launches
// finish before returning, so the per-thread stream needs no queue.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#define __CUDACC__ 1
#define __device__
#define __host__
#define __global__
#define __constant__
#define __launch_bounds__(...)
#define __device_builtin__
#define __shared__ thread_local
#define __forceinline__ inline
#define __noinline__

using std::min;
using std::max;
using std::isfinite;
struct alignas(8) float2 { float x, y; };
struct float3 { float x, y, z; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) int2 { int x, y; };
struct int3 { int x, y, z; };
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(8) uint2 { unsigned x, y; };
struct alignas(4) uchar4 { unsigned char x, y, z, w; };
inline float2 make_float2(float x, float y) { return {x,y}; }
inline float3 make_float3(float x, float y, float z) { return {x,y,z}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x,y,z,w}; }
inline int4 make_int4(int x, int y, int z, int w) { return {x,y,z,w}; }
inline uchar4 make_uchar4(uint8_t x, uint8_t y, uint8_t z, uint8_t w) { return {x,y,z,w}; }

#ifdef __APPLE__
inline void sincosf(float x, float *s, float *c) { *s = sinf(x); *c = cosf(x); }
#endif
inline float rsqrtf(float x) { return 1.f/sqrtf(x); }
inline float cpu_fmaxf(float a, float b) { return (a > b || b != b) ? a : b; }
inline float cpu_fminf(float a, float b) { return (a < b || b != b) ? a : b; }
#define fmaxf cpu_fmaxf
#define fminf cpu_fminf
inline float __fsqrt_rn(float x) { return sqrtf(x); }
inline int __float2int_rn(float x) { return int(nearbyintf(x)); }
inline int __float2int_ru(float x) { return int(ceilf(x)); }
inline int __float_as_int(float x) { int i; memcpy(&i,&x,4); return i; }
inline float __int_as_float(int i) { float x; memcpy(&x,&i,4); return x; }
inline int __popc(unsigned i) { return __builtin_popcount(i); }
inline int __popcll(unsigned long long i) { return __builtin_popcountll(i); }
inline int __ffs(int i) { return __builtin_ffs(i); }
inline int __ffsll(long long i) { return __builtin_ffsll(i); }
inline unsigned __brev(unsigned i) {
    i = ((i & 0x55555555) << 1) | ((i >> 1) & 0x55555555);
    i = ((i & 0x33333333) << 2) | ((i >> 2) & 0x33333333);
    return __builtin_bswap32(((i & 0x0f0f0f0f) << 4) | ((i >> 4) & 0x0f0f0f0f));
}

using cudaError_t = int;
enum { cudaErrorInvalidValue = 1, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice,
       cudaStreamPerThread, cudaFuncAttributeMaxDynamicSharedMemorySize, cudaFuncAttributePreferredSharedMemoryCarveout,
       cudaSharedmemCarveoutMaxShared, cudaSharedmemCarveoutMaxL1 };
inline const char *cudaGetErrorString(int rc) { return rc == 2 ? "out of memory" : "invalid value"; }
inline int cudaGetLastError() { return 0; }
inline int cudaStreamSynchronize(int) { return 0; }
inline int cudaFuncSetAttribute(const void *, int, int) { return 0; }
template<class T> int cudaMalloc(T **p, size_t n) {
    *p = static_cast<T *>(malloc(n ? n : 1));
    return *p ? 0 : 2;
}
inline int cudaFree(void *p) { free(p); return 0; }
inline int cudaMemset(void *p, int v, size_t n) { if (n) memset(p,v,n); return 0; }
inline int cudaMemcpy(void *p, const void *q, size_t n, int) { if (n) memcpy(p,q,n); return 0; }
inline int cudaMemcpyAsync(void *p, const void *q, size_t n, int k, int) { return cudaMemcpy(p,q,n,k); }
inline int cudaMemcpy2D(void *p, size_t pitch, const void *q, size_t stride, size_t w, size_t h, int) {
    for (size_t i = 0; i < h; ++i) memcpy((char *)p+i*pitch, (const char *)q+i*stride, w);
    return 0;
}

#include "texture.h"
#include "launch.h"
#include "exchange.h"
