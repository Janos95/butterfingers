// Grain BVH builder and ray intersection, compiled independently of render.cu.
#include "sim.h"
#include "loose.h"
#include <map>

namespace {
template<bool ANY, int SEE> D bool trace_loose_t(const World &w, const LooseView &g, int env, V o, V d, float tmin, float &tmax, Hit &h, V *left) {
    const float4 *low = g.low+size_t(env)*g.boxes, *high = g.high+size_t(env)*g.boxes;
    const Pose *pose = g.pose+size_t(env)*g.n; const int *order = g.order+size_t(env)*g.n;
    const V id = v3(1/(fabsf(d.x) > 1e-12f ? d.x : copysignf(1e-12f, d.x)), 1/(fabsf(d.y) > 1e-12f ? d.y : copysignf(1e-12f, d.y)), 1/(fabsf(d.z) > 1e-12f ? d.z : copysignf(1e-12f, d.z)));
    auto enters = [&](int k) {
        const float4 lo = low[k], hi = high[k];
        const float x0 = (lo.x-o.x)*id.x, x1 = (hi.x-o.x)*id.x, y0 = (lo.y-o.y)*id.y, y1 = (hi.y-o.y)*id.y, z0 = (lo.z-o.z)*id.z, z1 = (hi.z-o.z)*id.z;
        const float a = fmaxf(fmaxf(fminf(x0, x1), fminf(y0, y1)), fmaxf(fminf(z0, z1), tmin)), b = fminf(fminf(fmaxf(x0, x1), fmaxf(y0, y1)), fminf(fmaxf(z0, z1), tmax));
        return a <= b*1.0000004f ? a : 1e30f;
    };
    int stack[STACK], n = 0;
    bool hit = false;
    if (enters(g.from[g.levels-1]) < 1e30f) stack[n++] = (g.levels-1)<<16;
    while (n) {
        const int at = stack[--n], level = at>>16, i = at&0xffff;
        if (!level) {
            const int k = order[i]; const Pose &p = pose[k];
            if (trace<ANY, SEE>(w, w.body[g.shape[g.kind[k]].body].root, inv(p, o), irot(p.q, d), tmin, tmax, h, MAX_BODY+k, left)) { hit = true; if (ANY) return true; }
            continue;
        }
        float dist[4]; int next[4], m = 0;
        for (int c = 4*i; c < min(4*i+4, g.many[level-1]); c++) {
            const float a = enters(g.from[level-1]+c);
            if (a >= 1e30f) continue;
            int j = m++;
            for (; j > 0 && dist[j-1] < a; j--) { dist[j] = dist[j-1]; next[j] = next[j-1]; }
            dist[j] = a; next[j] = c;
        }
        for (int j = 0; j < m; j++) if (n < STACK) stack[n++] = (level-1)<<16|next[j];
    }
    return hit;
}

// Sorts the grains of every copy by place and puts the boxes around them.
__global__ void sort_kernel(const LooseView g, const Grain *grains) {
    __shared__ float part[WARPS][6]; __shared__ unsigned code[MAX_GRAIN];
    const int tid = threadIdx.x, T = blockDim.x; const size_t en = blockIdx.x;
    const Grain *in = grains+en*g.n; Pose *pose = g.pose+en*g.n; int *order = g.order+en*g.n; float4 *low = g.low+en*g.boxes, *high = g.high+en*g.boxes;
    float e[6] = {1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f};
    for (int i = tid; i < g.n; i += T) {
        const V x = v3(in[i].x); pose[i] = {x, in[i].q};
        if (len2(x) < 1e12f) { e[0] = fminf(e[0], x.x); e[1] = fminf(e[1], x.y); e[2] = fminf(e[2], x.z); e[3] = fminf(e[3], -x.x); e[4] = fminf(e[4], -x.y); e[5] = fminf(e[5], -x.z); }
    }
    for (int k = 0; k < 6; k++) { for (int o = WARP>>1; o; o >>= 1) e[k] = fminf(e[k], __shfl_down_sync(0xffffffff, e[k], o)); if (!(tid&(WARP-1))) part[tid>>WARP_SHIFT][k] = e[k]; }
    __syncthreads();
    for (int k = 0; k < 6; k++) for (int j = 0; j < WARPS; j++) e[k] = fminf(e[k], part[j][k]);
    const V lo = v3(e[0], e[1], e[2]); const float per = 1023/fmaxf(fmaxf(-e[3]-e[0], -e[4]-e[1]), fmaxf(-e[5]-e[2], 1e-6f));
    auto spread = [](unsigned v) { v = (v|v<<16)&0x030000FF; v = (v|v<<8)&0x0300F00F; v = (v|v<<4)&0x030C30C3; return (v|v<<2)&0x09249249; };
    for (int i = tid; i < g.n; i += T) { const V x = (pose[i].p-lo)*per; code[i] = spread(unsigned(clamp(x.x, 0, 1023)))|spread(unsigned(clamp(x.y, 0, 1023)))<<1|spread(unsigned(clamp(x.z, 0, 1023)))<<2; }
    __syncthreads();
    for (int i = tid; i < g.n; i += T) { int r = 0; for (int j = 0; j < g.n; j++) r += code[j] < code[i] || (code[j] == code[i] && j < i); order[r] = i; }
    __syncthreads();
    for (int i = tid; i < g.n; i += T) {
        const int k = order[i]; const Shape &s = g.shape[g.kind[k]]; V a = v3(1e30f), b = v3(-1e30f);
        for (int j = 0; j < s.n; j++) { const V p = pose[k]*s.p[j]; a = vmin(a, p); b = vmax(b, p); }
        low[i] = f4(a-v3(s.r)); high[i] = f4(b+v3(s.r));
    }
    __syncthreads();
    for (int l = 1; l < g.levels; l++) {
        for (int i = tid; i < g.many[l]; i += T) {
            V a = v3(1e30f), b = v3(-1e30f);
            for (int c = 4*i; c < min(4*i+4, g.many[l-1]); c++) { a = vmin(a, v3(low[g.from[l-1]+c])); b = vmax(b, v3(high[g.from[l-1]+c])); }
            low[g.from[l]+i] = f4(a); high[g.from[l]+i] = f4(b);
        }
        __syncthreads();
    }
}

std::map<const Sim *, LooseView *> dev_views;
}

__device__ bool trace_loose(const World &w, const LooseView &g, int env, V o, V d, float tmin, float &tmax, Hit &h, V *left, bool any, int see) {
    if (any) {
        if (see == 0) return trace_loose_t<true, 0>(w, g, env, o, d, tmin, tmax, h, left);
        if (see == 1) return trace_loose_t<true, 1>(w, g, env, o, d, tmin, tmax, h, left);
        if (see == 2) return trace_loose_t<true, 2>(w, g, env, o, d, tmin, tmax, h, left);
        return trace_loose_t<true, 3>(w, g, env, o, d, tmin, tmax, h, left);
    }
    if (see == 0) return trace_loose_t<false, 0>(w, g, env, o, d, tmin, tmax, h, left);
    if (see == 1) return trace_loose_t<false, 1>(w, g, env, o, d, tmin, tmax, h, left);
    if (see == 2) return trace_loose_t<false, 2>(w, g, env, o, d, tmin, tmax, h, left);
    return trace_loose_t<false, 3>(w, g, env, o, d, tmin, tmax, h, left);
}

const LooseView &loose_view(const Sim &, const Grain *&grains);
int arrange_loose(Sim &s, RenderExtra &ex) {
    const Grain *g; const LooseView &v = loose_view(s, g);
    LooseView *&dv = dev_views[&s];
    if (!dv) { CHECK(cudaMalloc(&dv, sizeof(LooseView))); CHECK(cudaMemcpy(dv, &v, sizeof(LooseView), cudaMemcpyHostToDevice)); }
    sort_kernel<<<s.batch, THREADS>>>(v, g);
    ex = {1, v.shapes, v.pose, v.n, dv, nullptr};
    return cudaGetLastError();
}
void loose_unseen(const Sim &s) {
    auto it = dev_views.find(&s);
    if (it != dev_views.end()) { cudaFree(it->second); dev_views.erase(it); }
}
