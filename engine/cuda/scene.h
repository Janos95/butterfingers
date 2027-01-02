// Shared types. Every body is one set of closed triangle meshes, used for images and contact.
#pragma once
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#define HD __host__ __device__ __forceinline__
#define D __device__ __forceinline__
#ifdef __NVCC__
constexpr int THREADS = 128, WARP = 32, WARP_SHIFT = 5, CREW = 256;
#else
constexpr int THREADS = 1, WARP = 1, WARP_SHIFT = 0, CREW = 1;
#endif
constexpr int WARPS = THREADS/WARP, CREW_WARPS = CREW/WARP;

using V = float3;
HD V v3(float x, float y, float z) { return make_float3(x, y, z); }
HD V v3(float x) { return make_float3(x, x, x); }
HD V operator+(V a, V b) { return v3(a.x+b.x, a.y+b.y, a.z+b.z); }
HD V operator-(V a, V b) { return v3(a.x-b.x, a.y-b.y, a.z-b.z); }
HD V operator-(V a) { return v3(-a.x, -a.y, -a.z); }
HD V operator*(V a, V b) { return v3(a.x*b.x, a.y*b.y, a.z*b.z); }
HD V operator*(V a, float s) { return v3(a.x*s, a.y*s, a.z*s); }
HD V operator*(float s, V a) { return a*s; }
HD V operator/(V a, float s) { return a*(1/s); }
HD V &operator+=(V &a, V b) { a = a+b; return a; }
HD V &operator*=(V &a, float k) { a = a*k; return a; }
HD V &operator-=(V &a, V b) { a = a-b; return a; }
HD float dot(V a, V b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
HD V cross(V a, V b) { return v3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x); }
HD float len2(V a) { return dot(a, a); }
HD float len(V a) { return sqrtf(len2(a)); }
HD V unit(V a) { return a/fmaxf(len(a), 1e-20f); }
HD V vmin(V a, V b) { return v3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
HD V vmax(V a, V b) { return v3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
HD V vabs(V a) { return v3(fabsf(a.x), fabsf(a.y), fabsf(a.z)); }
HD float maxc(V a) { return fmaxf(a.x, fmaxf(a.y, a.z)); }
HD float clamp(float x, float a, float b) { return fminf(fmaxf(x, a), b); }
HD float sq(float x) { return x*x; }
HD V lerp(V a, V b, float t) { return a+(b-a)*t; }
// Any unit vector and its tangents.
HD void basis(V n, V &s, V &t) {
    float g = copysignf(1.f, n.z), a = -1/(g+n.z), b = n.x*n.y*a;
    s = v3(1+g*n.x*n.x*a, g*b, -g*n.x);
    t = v3(b, g+n.y*n.y*a, -n.y);
}

struct Q { float x, y, z, w; };
HD Q operator*(Q a, Q b) {
    return {a.w*b.x+a.x*b.w+a.y*b.z-a.z*b.y, a.w*b.y-a.x*b.z+a.y*b.w+a.z*b.x,
            a.w*b.z+a.x*b.y-a.y*b.x+a.z*b.w, a.w*b.w-a.x*b.x-a.y*b.y-a.z*b.z};
}
HD Q conj(Q q) { return {-q.x, -q.y, -q.z, q.w}; }
HD Q unit(Q q) { float s = 1/sqrtf(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w); return {q.x*s, q.y*s, q.z*s, q.w*s}; }
HD V rot(Q q, V v) { V u = v3(q.x, q.y, q.z), t = 2*cross(u, v); return v+q.w*t+cross(u, t); }
HD V irot(Q q, V v) { return rot(conj(q), v); }
HD Q turn(V axis, float a) { float s = sinf(a/2); return {axis.x*s, axis.y*s, axis.z*s, cosf(a/2)}; }
HD Q expmap(V w) { float a = len(w); return a < 1e-12f ? Q{w.x/2, w.y/2, w.z/2, 1} : turn(w/a, a); }

struct Pose { V p; Q q; };
HD V operator*(const Pose &t, V x) { return t.p+rot(t.q, x); }
HD V inv(const Pose &t, V x) { return irot(t.q, x-t.p); }
HD Pose operator*(const Pose &a, const Pose &b) { return {a*b.p, a.q*b.q}; }

struct Node { float lo[3][4], hi[3][4]; int child[4], count[4]; };  // count > 0: a leaf of triangles
struct Tri { V a; int id; V e1; int mat; V e2; int feature; };      // in BVH order. mat: the material, plus GLASS if it is clear
constexpr int GLASS = 1<<30;
D int paint(const Tri &t) { return t.mat&~GLASS; }
struct Shade { V n[3]; float2 uv[3]; int cache, res; float lod; int pad; };
struct Material { V rgb; float rough, metal; V emit; int tex; float f0; };     // metal below 0: clear, a wall of it lets the share -metal of the light through, coloured rgb.
// Below -1: full of water or massive glass, the share is -metal-1, and what stands behind it is seen bent.
D bool full(const Material &m) { return m.metal < -1; }
D float lets(const Material &m) { return m.metal < -1 ? -m.metal-1 : -m.metal; }
struct Light { float cx, cy, z, hx, hy; V emit; };
struct Feature { int e[3], v[3]; };                    // vertices and edges of a triangle; ~edge on its second face
struct Vert { V p; int rims; V n; int way; V keen; float curvature; };             // way: in the middle of a straight edge, which direction of World::way that has; else -1. rims: at a corner where walls meet inwards (the rim of a square hole)
                                                       // the normals of its convex edges, each followed by up to 1 mm along that edge: the first in World::way << 3 | how many edges; else 0
                                                       // keen: the direction of its sharp edges, 0 if it has none, ALL_KEEN if they go several ways
constexpr float ALL_KEEN = 9;
struct Edge { V a; int convex; V b; int va; V n0; int vb; V n1; int keen; };  // n0, n1: the two face normals. keen: sharp
struct Cluster { V c; float r; int v0, nv, e0, ne; };  // sphere around the owned features
struct BodyMesh { int root, cluster0, nclusters, pad; V c; float r; };
struct Glass { int root; V c; float r; };               // of one body only what is clear: its tree, and a sphere around it

// The picture of a small real camera (engine/real.py): softness in pixels of the wrist camera and of those in the room, and lamps of `lamp` times their size, as bright.
struct Lens { float soft, room, lamp, saturation; };

constexpr int MAX_BODY = 128;
struct Bodies {                                          // some of the bodies, one bit each
    unsigned w[MAX_BODY/32];
    HD bool has(int b) const { return w[b>>5]>>(b&31) & 1; }
    HD void add(int b) { w[b>>5] |= 1u<<(b&31); }
    HD bool any() const { unsigned x = 0; for (unsigned y : w) x |= y; return x; }
};
struct World {
    int nb, ntri, nlight, ncell;
    Node *node; Tri *tri; Shade *shade; Material *mat; cudaTextureObject_t *tex; Feature *feat;
    Vert *vert; Edge *edge; int *vlist, *elist; Cluster *cluster; BodyMesh *body; float4 *cache;
    // The cable mesh: its body, where the straight original starts, and per-environment bent copies.
    int dbody, dsrc, dtris, dtri0, dnsrc, dnodes, dnode0, dsecond; V *dnrm;
    // dsecond: root offset of the sheets after the cable tree, or 0.
    // Both trees occupy adjacent spans of the same per-copy allocation.
    Light light[8];
    float exposure;
    Lens lens;
    Bodies clear, full;                                  // bodies with something clear on them, and with something full (struct Material)
    Node *cnode; Tri *ctri; Glass *glass;                // the clear triangles once more in trees of their own, so that a ray finds them without going through the room; id: their place in tri
    V *way;                                              // directions of straight edges with points on them, and normals of edges, see Vert
    V glow;                                              // the baked light times this: other lamps than those it was baked with
};
struct Camera { Pose pose; float fx, fy, cx, cy, circle; int body, fish, env, samples; };

struct Hit { float t, u, v; int tri, body; };
constexpr int STACK = 40;

// Light left behind one wall of a clear thing that the ray meets at this cosine: at a slant it reflects more and the way through it is longer. Thin walls do not bend light; what is full does (behind).
D float mirrored(const Material &m, float k) {           // k: 1 minus the cosine. A thin wall reflects on both its sides
    k = .04f+.96f*k*k*k*k*k;
    return full(m) ? k : 2*k/(1+k);
}
D V wall(const Material &m, float c) {
    c = fmaxf(c, .02f);
    float k = 1-c, way = 1/fmaxf(c, .2f);
    k = mirrored(m, k);
    return v3(powf(m.rgb.x, way), powf(m.rgb.y, way), powf(m.rgb.z, way))*(powf(lets(m), way)*(1-k));
}
// Closest (or any) front or back hit along a ray in the frame of one body. SEE: 0 everything, 1 not what is clear, 2 only that, 3 like 1, but `left` says what was clear on the way:
// with ANY the light its walls leave, else .x = 0 if there may have been something. So one walk through the tree does for both.
template<bool ANY, int SEE = 0> D bool trace(const World &w, int root, V o, V d, float tmin, float &tmax, Hit &h, int body, V *left = nullptr) {
    int stack[STACK], n = 0;
    V id = v3(1/(fabsf(d.x) > 1e-12f ? d.x : copysignf(1e-12f, d.x)), 1/(fabsf(d.y) > 1e-12f ? d.y : copysignf(1e-12f, d.y)),
              1/(fabsf(d.z) > 1e-12f ? d.z : copysignf(1e-12f, d.z)));
    bool found = false;
    stack[n++] = root;
    while (n) {
        const Node &k = (SEE == 2 ? w.cnode : w.node)[stack[--n]];
        float dist[4];
        int order[4], m = 0;
        for (int i = 0; i < 4; i++) {
            float x0 = (k.lo[0][i]-o.x)*id.x, x1 = (k.hi[0][i]-o.x)*id.x, y0 = (k.lo[1][i]-o.y)*id.y, y1 = (k.hi[1][i]-o.y)*id.y,
                  z0 = (k.lo[2][i]-o.z)*id.z, z1 = (k.hi[2][i]-o.z)*id.z;
            float a = fmaxf(fmaxf(fminf(x0, x1), fminf(y0, y1)), fmaxf(fminf(z0, z1), tmin)),
                  b = fminf(fminf(fmaxf(x0, x1), fmaxf(y0, y1)), fminf(fmaxf(z0, z1), tmax));
            if (k.count[i] < 0 || a > b*1.0000004f) continue;
            int j = m++;
            for (; j > 0 && dist[j-1] < a; j--) { dist[j] = dist[j-1]; order[j] = order[j-1]; }
            dist[j] = a; order[j] = i;
        }
        // Leaves first, then the nearest box ends on top of the stack.
        for (int j = m-1; j >= 0; j--) if (int c = k.count[order[j]]) {
            if (dist[j] > tmax) continue;
            for (int f = k.child[order[j]], e = f+c; f < e; f++) {
                const Tri &t = (SEE == 2 ? w.ctri : w.tri)[f];
                V p = cross(d, t.e2);
                float det = dot(t.e1, p);
                if (fabsf(det) < 1e-20f) continue;
                float r = 1/det;
                V s = o-t.a, q = cross(s, t.e1);
                float u = dot(s, p)*r, v = dot(d, q)*r, x = dot(t.e2, q)*r;
                // Only ordered hits may become light-cache indices in surface().
                if (!(u >= 0 && v >= 0 && u+v <= 1 && x > tmin && x < tmax)) continue;
                if (SEE == 1 && t.mat&GLASS) continue;
                if constexpr (SEE == 3) if (t.mat&GLASS) {
                    if (ANY) {
                        Material m = w.mat[paint(t)];
                        if (m.tex >= 0 && w.dbody && f >= w.dtri0) {
                            // Only the printed portion of a clear film casts a coloured shadow.
                            const Shade &sh = w.shade[w.dsrc+(f-w.dtri0)%w.dtris];
                            float2 a = sh.uv[0], b = sh.uv[1], c = sh.uv[2];
                            float x = a.x*(1-u-v)+b.x*u+c.x*v, y = a.y*(1-u-v)+b.y*u+c.y*v;
                            m.rgb = v3(1)+(m.rgb-v3(1))*tex2DLod<float4>(w.tex[m.tex], x, y, 0).z;
                        }
                        *left = *left*wall(m, fabsf(dot(unit(cross(t.e1, t.e2)), d)));
                    }
                    else left->x = 0;
                    continue;
                }
                tmax = x; found = true;
                h = {x, u, v, SEE == 2 ? t.id : f, body};
                if (ANY) return true;
            }
        }
        for (int j = 0; j < m; j++) if (!k.count[order[j]] && dist[j] <= tmax && n < STACK) stack[n++] = k.child[order[j]];
    }
    return found;
}
