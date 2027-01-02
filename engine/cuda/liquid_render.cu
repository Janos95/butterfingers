// Liquid surface-net builder and ray intersection, compiled independently of render.cu.
#include "sim.h"
#include "liquid.h"
#include <map>

struct LMeta { int nblock, ntri, levels, from[10], many[10]; };
struct LiquidView {                                      // for all copies, then of each
    int n, body, mat, blocks, tris, boxes, base; Bodies shapes; float d, cell; const float4 *x;
    LMeta *meta; int *slot; int *list; int *start, *order; float *field; int *first; float4 *low, *high;
};

namespace {
constexpr int EDGE = 4, SPAN = EDGE+2, SLOTS = 32768, LEAF = 4;

template<bool ANY, int SEE> D bool trace_liquid_t(const World &w, const LiquidView &g, int env, V o, V d, float tmin, float &tmax, Hit &h, V *left, const Bodies &skip) {
    const LMeta &m = g.meta[env];
    if (SEE == 1 || skip.has(g.body) || !m.ntri) return false;
    const float4 *low = g.low+size_t(env)*g.boxes, *high = g.high+size_t(env)*g.boxes;
    const int first = g.base+env*g.tris;
    const V id = v3(1/(fabsf(d.x) > 1e-12f ? d.x : copysignf(1e-12f, d.x)), 1/(fabsf(d.y) > 1e-12f ? d.y : copysignf(1e-12f, d.y)), 1/(fabsf(d.z) > 1e-12f ? d.z : copysignf(1e-12f, d.z)));
    auto enters = [&](int k) {
        const float4 lo = low[k], hi = high[k];
        const float x0 = (lo.x-o.x)*id.x, x1 = (hi.x-o.x)*id.x, y0 = (lo.y-o.y)*id.y, y1 = (hi.y-o.y)*id.y, z0 = (lo.z-o.z)*id.z, z1 = (hi.z-o.z)*id.z;
        const float a = fmaxf(fmaxf(fminf(x0, x1), fminf(y0, y1)), fmaxf(fminf(z0, z1), tmin)), b = fminf(fminf(fmaxf(x0, x1), fmaxf(y0, y1)), fminf(fmaxf(z0, z1), tmax));
        return a <= b*1.0000004f ? a : 1e30f;
    };
    int stack[STACK], n = 0;
    bool hit = false;
    if (enters(m.from[m.levels-1]) < 1e30f) stack[n++] = (m.levels-1)<<24;
    while (n) {
        const int at = stack[--n], level = at>>24, i = at&0xffffff;
        if (!level) {
            for (int f = LEAF*i; f < min(LEAF*i+LEAF, m.ntri); f++) {
                const Tri &t = w.tri[first+f];
                const V p = cross(d, t.e2); const float det = dot(t.e1, p);
                if (fabsf(det) < 1e-20f) continue;
                const float r = 1/det; const V s = o-t.a, q = cross(s, t.e1);
                const float u = dot(s, p)*r, v = dot(d, q)*r, x = dot(t.e2, q)*r;
                if (u < 0 || v < 0 || u+v > 1 || x <= tmin || x >= tmax) continue;
                if constexpr (SEE == 3) {
                    if (ANY) *left = *left*wall(w.mat[paint(t)], fabsf(dot(unit(cross(t.e1, t.e2)), d))); else left->x = 0;
                    continue;
                }
                tmax = x; hit = true; h = {x, u, v, first+f, g.body};
                if (ANY) return true;
            }
            continue;
        }
        float dist[4]; int next[4], k = 0;
        for (int c = 4*i; c < min(4*i+4, m.many[level-1]); c++) {
            const float a = enters(m.from[level-1]+c);
            if (a >= 1e30f) continue;
            int j = k++;
            for (; j > 0 && dist[j-1] < a; j--) { dist[j] = dist[j-1]; next[j] = next[j-1]; }
            dist[j] = a; next[j] = c;
        }
        for (int j = 0; j < k; j++) if (n < STACK) stack[n++] = (level-1)<<24|next[j];
    }
    return hit;
}

D bool cast_bodies(const World &w, const Pose *pose, int env, V o, V d, float tmax, Hit &h, const Bodies &skip) {
    h.t = tmax; h.tri = -1;
    bool hit = trace<false, 0>(w, w.body[0].root, o, d, 0, tmax, h, 0, nullptr);
    for (int b = 1; b < w.nb; b++) if (!skip.has(b)) {
        const BodyMesh &m = w.body[b];
        if (b == w.dbody || (w.dsecond && b == w.dbody+1)) {
            const int first = w.dnode0+env*w.dnodes+(b == w.dbody ? 0 : w.dsecond);
            if (trace<false, 0>(w, first, o, d, 0, tmax, h, b, nullptr)) hit = true;
            continue;
        }
        V c = pose[b]*m.c-o;
        float s = dot(c, d);
        if (s < -m.r || s-m.r > tmax || !(len2(c)-s*s <= m.r*m.r)) continue;
        if (trace<false, 0>(w, m.root, inv(pose[b], o), irot(pose[b].q, d), 0, tmax, h, b, nullptr)) hit = true;
    }
    return hit;
}

#define ALL(i, n) for (int i = threadIdx.x; i < (n); i += blockDim.x)
D int sums(int *a, int n, int *scan) {
    const int T = blockDim.x, part = (n+T-1)/T, from = min(int(threadIdx.x)*part, n), to = min(from+part, n);
    int sum = 0;
    for (int i = from; i < to; i++) sum += a[i];
    scan[threadIdx.x] = sum;
    __syncthreads();
    if (!threadIdx.x) { int t = 0; for (int i = 0; i < T; i++) { const int k = scan[i]; scan[i] = t; t += k; } scan[T] = t; }
    __syncthreads();
    int at = scan[threadIdx.x];
    for (int i = from; i < to; i++) { const int k = a[i]; a[i] = at; at += k; }
    const int all = scan[T];
    __syncthreads();
    return all;
}
D int bucket(int a, int b, int c) { return (a&31)|(b&31)<<5|(c&15)<<10; }
D unsigned mixed(int a, int b, int c) {
    auto spread = [](unsigned v) { v &= 1023; v = (v|v<<16)&0x030000FF; v = (v|v<<8)&0x0300F00F; v = (v|v<<4)&0x030C30C3; return (v|v<<2)&0x09249249; };
    return spread(a+512)|spread(b+512)<<1|spread(c+512)<<2;
}
D int unmixed(unsigned v) { v &= 0x09249249; v = (v|v>>2)&0x030C30C3; v = (v|v>>4)&0x0300F00F; v = (v|v>>8)&0x030000FF; v = (v|v>>16)&1023; return int(v)-512; }

__global__ void surface_kernel(const World w, const LiquidView g, const Pose *poses) {
    __shared__ int scan[THREADS+1], count;
    const int en = blockIdx.x, tid = threadIdx.x, n = g.n;
    const float4 *x = g.x+size_t(en)*n; LMeta &m = g.meta[en];
    int *slot = g.slot+size_t(en)*SLOTS, *list = g.list+size_t(en)*2*g.blocks, *start = g.start+size_t(en)*(BUCKETS+1), *order = g.order+size_t(en)*n, *first = g.first+size_t(en)*(g.blocks+1);
    float *field = g.field+size_t(en)*g.blocks*SPAN*SPAN*SPAN; float4 *low = g.low+size_t(en)*g.boxes, *high = g.high+size_t(en)*g.boxes;
    const float R = 2*g.d, per = 1/R, cell = g.cell, block = EDGE*cell, wide = 1.2f*g.d;
    const Pose *pose = poses+size_t(en)*w.nb;
    ALL(i, BUCKETS+1) start[i] = 0;
    ALL(i, SLOTS) slot[i] = -1;
    if (!tid) count = 0;
    __syncthreads();
    auto in = [&](int i) { const float4 a = x[i]; return bucket(int(floorf(a.x*per)), int(floorf(a.y*per)), int(floorf(a.z*per))); };
    ALL(i, n) { atomicAdd(start+in(i), 1); order[i] = -1; }
    __syncthreads();
    sums(start, BUCKETS+1, scan);
    ALL(i, n) for (int k = start[in(i)];; k++) if (atomicCAS(order+k, -1, i) == -1) break;
    __syncthreads();
    ALL(b, BUCKETS) for (int j = start[b]+1; j < start[b+1]; j++) { const int k = order[j]; int q = j; for (; q > start[b] && order[q-1] > k; q--) order[q] = order[q-1]; order[q] = k; }
    ALL(i, n) {
        const V p = v3(x[i]);
        if (!(fmaxf(fabsf(p.x), fmaxf(fabsf(p.y), fabsf(p.z))) < 500*block)) continue;
        const V a = (p-v3(wide))/block, b = (p+v3(wide))/block;
        for (int k = floorf(a.z); k <= int(floorf(b.z)); k++) for (int j = floorf(a.y); j <= int(floorf(b.y)); j++) for (int l = floorf(a.x); l <= int(floorf(b.x)); l++) {
            const int name = int(mixed(l, j, k));
            for (unsigned at = unsigned(name)*2654435761u>>17, t = 0; t < 4096; t++, at = (at+1)&(SLOTS-1)) {
                const int was = slot[at];
                if (was == name) break;
                if (was != -1) continue;
                const int now = atomicCAS(slot+at, -1, name);
                if (now == name) break;
                if (now == -1) { const int to = atomicAdd(&count, 1); if (to < g.blocks) list[to] = name; break; }
            }
        }
    }
    __syncthreads();
    const int nb = min(count, g.blocks); int *line = list+g.blocks;
    ALL(i, nb) { int r = 0; for (int j = 0; j < nb; j++) r += list[j] < list[i]; line[r] = list[i]; }
    __syncthreads();
    auto corner_of = [&](int b) { const unsigned k = line[b]; return v3(unmixed(k), unmixed(k>>1), unmixed(k>>2))*block-v3(cell); };
    ALL(b, nb) {
        const V o = corner_of(b); float *f = field+b*SPAN*SPAN*SPAN;
        for (int k = 0; k < SPAN; k++) for (int j = 0; j < SPAN; j++) for (int i = 0; i < SPAN; i++) {
            const V p = o+v3(i, j, k)*cell; V mean = v3(0); float sum = 0;
            const int a = floorf(p.x*per), c = floorf(p.y*per), d = floorf(p.z*per);
            for (int z = -1; z < 2; z++) for (int y = -1; y < 2; y++) for (int xx = -1; xx < 2; xx++) {
                const int h = bucket(a+xx, c+y, d+z);
                for (int q = start[h]; q < start[h+1]; q++) { const V r = v3(x[order[q]])-p; const float s = 1-len2(r)*per*per; if (s > 0) { mean += r*(s*s*s); sum += s*s*s; } }
            }
            f[(k*SPAN+j)*SPAN+i] = sum > 1e-6f ? len(mean)/sum-.55f*g.d : g.d;
        }
    }
    __syncthreads();
    for (int round = 0; round < 2; round++) {
        ALL(b, nb) {
            const V o = corner_of(b); const float *f = field+b*SPAN*SPAN*SPAN;
            auto at = [&](int i, int j, int k) { return f[(k*SPAN+j)*SPAN+i]; };
            int to = round ? first[b] : 0; const int end = round ? first[b+1] : 0;
            auto corner = [&](int i, int j, int k, V &where, V &up) {
                V sum = v3(0), grad = v3(0); int c = 0;
                float v[8]; for (int q = 0; q < 8; q++) v[q] = at(i+(q&1), j+(q>>1&1), k+(q>>2));
                for (int q = 0; q < 8; q++) for (int a = 1; a < 8; a <<= 1) if (!(q&a) && (v[q] < 0) != (v[q|a] < 0)) {
                    const float t = v[q]/(v[q]-v[q|a]);
                    sum += v3((q&1)+(a == 1 ? t : 0), (q>>1&1)+(a == 2 ? t : 0), (q>>2)+(a == 4 ? t : 0)); c++;
                }
                const V s = sum*(1.f/max(c, 1));
                for (int q = 0; q < 8; q++) {
                    const float a = q&1 ? s.x : 1-s.x, b = q&2 ? s.y : 1-s.y, c = q&4 ? s.z : 1-s.z;
                    grad += v3((q&1 ? 1 : -1)*b*c, (q&2 ? 1 : -1)*a*c, (q&4 ? 1 : -1)*a*b)*v[q];
                }
                where = o+(v3(i, j, k)+s)*cell; up = unit(grad);
                Hit h; const V from = where-up*(.8f*g.d);
                if (cast_bodies(w, pose, en, from, up, 1.7f*g.d, h, g.shapes)) {
                    const Tri &t = w.tri[h.tri]; V N = unit(cross(t.e1, t.e2)); if (h.body) N = rot(pose[h.body].q, N);
                    if (dot(N, up) < -.2f) { where = from+up*(h.t+1e-4f); up = -N; }
                }
            };
            for (int k = 1; k <= EDGE; k++) for (int j = 1; j <= EDGE; j++) for (int i = 1; i <= EDGE; i++) for (int a = 0; a < 3; a++) {
                const bool here = at(i, j, k) < 0, there = at(i+(a == 0), j+(a == 1), k+(a == 2)) < 0;
                if (here == there) continue;
                if (!round) { to += 2; continue; }
                if (to+2 > end) continue;
                const int ui = a == 2, uj = a == 0, uk = a == 1, vi = a == 1, vj = a == 2, vk = a == 0;
                V c[4], up[4];
                for (int q = 0; q < 4; q++) { const int p = q == 0 || q == 3, r = q < 2; corner(i-p*ui-r*vi, j-p*uj-r*vj, k-p*uk-r*vk, c[q], up[q]); }
                if (!here) { V y = c[1]; c[1] = c[3]; c[3] = y; y = up[1]; up[1] = up[3]; up[3] = y; }
                const int flip = len2(c[0]-c[2]) > len2(c[1]-c[3]);
                for (int q = 0; q < 2; q++) {
                    const int A = flip, B = (flip+1+q)&3, C_ = (flip+2+q)&3, out = g.base+en*g.tris+to++;
                    Tri &t = const_cast<Tri &>(w.tri[out]); Shade &s = const_cast<Shade &>(w.shade[out]);
                    t = {}; t.a = c[A]; t.e1 = c[B]-c[A]; t.e2 = c[C_]-c[A]; t.mat = g.mat|GLASS; t.id = out;
                    s = {}; s.n[0] = up[A]; s.n[1] = up[B]; s.n[2] = up[C_]; s.res = 1;
                }
            }
            if (!round) first[b] = to;
        }
        __syncthreads();
        if (!round) {
            if (!tid) first[nb] = 0;
            __syncthreads();
            sums(first, nb+1, scan);
            ALL(b, nb+1) first[b] = min(first[b], g.tris);
            __syncthreads();
        }
    }
    if (!tid) {
        m.nblock = nb; m.ntri = nb ? first[nb] : 0; m.levels = 0; int at = 0;
        for (int k = (m.ntri+LEAF-1)/LEAF; k; k = (k+3)/4) { m.from[m.levels] = at; m.many[m.levels++] = k; at += k; if (k == 1) break; }
    }
    __syncthreads();
    for (int l = 0; l < m.levels; l++) {
        ALL(i, m.many[l]) {
            V a = v3(1e30f), b = v3(-1e30f);
            if (!l) for (int f = LEAF*i; f < min(LEAF*i+LEAF, m.ntri); f++) { const Tri &t = w.tri[g.base+en*g.tris+f]; for (V p : {t.a, t.a+t.e1, t.a+t.e2}) { a = vmin(a, p); b = vmax(b, p); } }
            else for (int c = 4*i; c < min(4*i+4, m.many[l-1]); c++) { a = vmin(a, v3(low[m.from[l-1]+c])); b = vmax(b, v3(high[m.from[l-1]+c])); }
            low[m.from[l]+i] = f4(a-v3(1e-6f)); high[m.from[l]+i] = f4(b+v3(1e-6f));
        }
        __syncthreads();
    }
}

struct Seen { World w; LiquidView see; LiquidView *dev; std::vector<void *> held; };
std::map<const Sim *, Seen> seen;
template<class T> int room(Seen &h, T *&to, size_t n) { CHECK(cudaMalloc(&to, sizeof(T)*n)); h.held.push_back(to); return cudaMemset(to, 0, sizeof(T)*n); }
}

__device__ bool trace_liquid(const World &w, const LiquidView &g, int env, V o, V d, float tmin, float &tmax, Hit &h, V *left, const Bodies &skip, bool any, int see) {
    if (any) {
        if (see == 0) return trace_liquid_t<true, 0>(w, g, env, o, d, tmin, tmax, h, left, skip);
        if (see == 1) return trace_liquid_t<true, 1>(w, g, env, o, d, tmin, tmax, h, left, skip);
        if (see == 2) return trace_liquid_t<true, 2>(w, g, env, o, d, tmin, tmax, h, left, skip);
        return trace_liquid_t<true, 3>(w, g, env, o, d, tmin, tmax, h, left, skip);
    }
    if (see == 0) return trace_liquid_t<false, 0>(w, g, env, o, d, tmin, tmax, h, left, skip);
    if (see == 1) return trace_liquid_t<false, 1>(w, g, env, o, d, tmin, tmax, h, left, skip);
    if (see == 2) return trace_liquid_t<false, 2>(w, g, env, o, d, tmin, tmax, h, left, skip);
    return trace_liquid_t<false, 3>(w, g, env, o, d, tmin, tmax, h, left, skip);
}

const float4 *liquid_places(const Sim &s, int &n, float &d);
int arrange_liquid(Sim &s, RenderExtra &ex, World &w_out) {
    if (!seen.count(&s)) {
        Seen &h = seen[&s] = {}; h.w = s.w; LiquidView &v = h.see; v = {};
        v.x = liquid_places(s, v.n, v.d); v.cell = .6f*v.d; v.body = s.w.nb-1; v.shapes = {}; v.shapes.add(v.body);
        const size_t B = s.batch, nt = s.w.ntri;
        v.blocks = min(8*v.n, 16384); v.tris = (20*v.n+8192)/4*4; v.base = nt; v.boxes = v.tris/LEAF*4/3+16;
        CHECK(room(h, v.meta, B)); CHECK(room(h, v.slot, B*SLOTS)); CHECK(room(h, v.list, B*2*v.blocks)); CHECK(room(h, v.start, B*(BUCKETS+1))); CHECK(room(h, v.order, B*v.n));
        CHECK(room(h, v.field, B*v.blocks*SPAN*SPAN*SPAN)); CHECK(room(h, v.first, B*(v.blocks+1))); CHECK(room(h, v.low, B*v.boxes)); CHECK(room(h, v.high, B*v.boxes));
        CHECK(room(h, h.w.tri, nt+B*v.tris)); CHECK(room(h, h.w.shade, nt+B*v.tris));
        CHECK(cudaMemcpy(h.w.tri, s.w.tri, sizeof(Tri)*nt, cudaMemcpyDeviceToDevice)); CHECK(cudaMemcpy(h.w.shade, s.w.shade, sizeof(Shade)*nt, cudaMemcpyDeviceToDevice));
        Tri t; CHECK(cudaMemcpy(&t, s.w.tri+0, sizeof t, cudaMemcpyDeviceToHost));
        BodyMesh b; CHECK(cudaMemcpy(&b, s.w.body+v.body, sizeof b, cudaMemcpyDeviceToHost));
        Node k; CHECK(cudaMemcpy(&k, s.w.node+b.root, sizeof k, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 4; i++) if (k.count[i] > 0) CHECK(cudaMemcpy(&t, s.w.tri+k.child[i], sizeof t, cudaMemcpyDeviceToHost));
        v.mat = t.mat&~GLASS;
        CHECK(room(h, h.dev, 1)); CHECK(cudaMemcpy(h.dev, &v, sizeof v, cudaMemcpyHostToDevice));
    }
    const Seen &h = seen.at(&s);
    w_out = s.w; w_out.tri = h.w.tri; w_out.shade = h.w.shade;
    surface_kernel<<<s.batch, THREADS>>>(w_out, h.see, s.poses);
    ex = {2, h.see.shapes, nullptr, 0, nullptr, h.dev};
    return cudaGetLastError();
}
void liquid_unseen(const Sim &s) {
    auto h = seen.find(&s);
    if (h == seen.end()) return;
    for (void *p : h->second.held) cudaFree(p);
    seen.erase(h);
}
