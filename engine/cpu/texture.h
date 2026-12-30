// The renderer uses normalized, wrapping coordinates and linear filtering
// within and between mip levels. api.cu builds and uploads each level.
#pragma once
#include <vector>

namespace cpu {
struct Level {
    int width, height;
    std::vector<uchar4> bytes;
    std::vector<float4> floats;
};
struct Texture {
    std::vector<Level> levels;
    float last, decode[256];
};
}
using cudaArray_t = cpu::Level *;
using cudaMipmappedArray_t = cpu::Texture *;
using cudaTextureObject_t = const cpu::Texture *;
enum { cudaAddressModeWrap, cudaFilterModeLinear, cudaReadModeNormalizedFloat, cudaResourceTypeMipmappedArray };
struct cudaResourceDesc { int resType; struct { struct { cudaMipmappedArray_t mipmap; } mipmap; } res; };
struct cudaTextureDesc {
    int addressMode[2], filterMode, mipmapFilterMode, readMode, normalizedCoords, sRGB;
    float maxMipmapLevelClamp;
};
template<class T> int cudaCreateChannelDesc() { return sizeof(T); }
inline int3 make_cudaExtent(int x, int y, int z) { return {x,y,z}; }
inline int cudaMallocMipmappedArray(cudaMipmappedArray_t *out, int *format, int3 size, int count) {
    *out = nullptr;
    try {
        *out = new cpu::Texture;
        (*out)->levels.resize(count);
        for (auto &l : (*out)->levels) {
            l.width = size.x; l.height = size.y;
            size_t n = size_t(size.x)*size.y;
            if (*format == sizeof(float4)) l.floats.resize(n);
            else l.bytes.resize(n);
            size.x = max(1, size.x/2); size.y = max(1, size.y/2);
        }
    } catch (const std::bad_alloc &) { delete *out; *out = nullptr; return 2; }
    return 0;
}
inline int cudaGetMipmappedArrayLevel(cudaArray_t *a, cudaMipmappedArray_t t, int i) { *a = &t->levels[i]; return 0; }
inline int cudaMemcpy2DToArray(cudaArray_t a, int x, int y, const void *p, size_t stride, size_t w, size_t h, int k) {
    bool fp = !a->floats.empty();
    size_t pitch = a->width*(fp ? sizeof(float4) : sizeof(uchar4));
    if (x < 0 || y < 0 || x+w > pitch || y+h > size_t(a->height) || w > stride) return cudaErrorInvalidValue;
    auto dst = fp ? (char *)a->floats.data() : (char *)a->bytes.data();
    return cudaMemcpy2D(dst+y*pitch+x, pitch, p, stride, w, h, k);
}
inline int cudaFreeMipmappedArray(cudaMipmappedArray_t t) { delete t; return 0; }
inline int cudaCreateTextureObject(cudaTextureObject_t *out, cudaResourceDesc *r, cudaTextureDesc *d, void *) {
    auto t = r->res.mipmap.mipmap;
    t->last = min(d->maxMipmapLevelClamp, float(t->levels.size()-1));
    for (int i = 0; i < 256; ++i) {
        float x = i/255.f;
        t->decode[i] = !d->sRGB ? x : x <= .04045f ? x/12.92f : powf((x+.055f)/1.055f, 2.4f);
    }
    *out = t;
    return 0;
}
inline int cudaDestroyTextureObject(cudaTextureObject_t) { return 0; }

namespace cpu {
inline float4 mix(float4 a, float4 b, float t) {
    return {a.x+t*(b.x-a.x), a.y+t*(b.y-a.y), a.z+t*(b.z-a.z), a.w+t*(b.w-a.w)};
}
// CUDA uses eight fractional bits for the interpolation weights.
inline float weight(float x) { return nearbyintf(x*256)/256; }
inline float4 sample(const Level &l, const float *decode, float u, float v) {
    float x = u*l.width-.5f, y = v*l.height-.5f;
    int i = int(floorf(x)), j = int(floorf(y));
    float fx = weight(x-i), fy = weight(y-j);
    if (i < 0) i += l.width;
    if (j < 0) j += l.height;
    int right = i+1 == l.width ? 0 : i+1, down = j+1 == l.height ? 0 : j+1;
    auto read = [&](int a, int b) -> float4 {
        size_t k = size_t(b)*l.width+a;
        if (!l.floats.empty()) return l.floats[k];
        uchar4 c = l.bytes[k];
        return {decode[c.x], decode[c.y], decode[c.z], c.w/255.f};
    };
    return mix(mix(read(i,j), read(right,j), fx), mix(read(i,down), read(right,down), fx), fy);
}
}
template<class T> T tex2DLod(cudaTextureObject_t t, float u, float v, float lod) {
    // Keep invalid UVs out of array indices even under -ffinite-math-only.
    if ((__float_as_int(u)&0x7fffffff) >= 0x7f800000 || (__float_as_int(v)&0x7fffffff) >= 0x7f800000) return {};
    u -= floorf(u); v -= floorf(v);
    lod = min(t->last, max(0.f, lod));
    int k = int(lod);
    float f = cpu::weight(lod-k);
    float4 a = cpu::sample(t->levels[k], t->decode, u, v);
    return f == 0 ? a : cpu::mix(a, cpu::sample(t->levels[k+1], t->decode, u, v), f);
}
