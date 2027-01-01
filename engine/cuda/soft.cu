// Soft bodies outside of the tick: making them, their state, and their picture.
#include "sim.h"
#include "soft.h"
#include "soft_history.h"
#include <cstring>
#include <algorithm>
#include <map>
#include <set>

namespace {
constexpr int THREADS = 128;
// Both sides of every sheet and its border, from the places of the nodes; then the boxes, from the leaves up.
__global__ void bend_kernel(const World w, const Soft *soft, const int *order, const int *levels, int nlevel, int source, int prefix) {
    const Soft &o = *soft;
    const int tid = threadIdx.x, en = blockIdx.x;
    const D3 *x = o.x+size_t(en)*o.n; V *up = o.bank.n ? nullptr : o.normal+size_t(en)*o.n;           // the tick makes its own again
    if (!o.bank.n) for (int i = tid; i < o.n; i += THREADS) {
        V m = v3(0);
        for (int k = o.tri_first[i]; k < o.tri_first[i+1]; k++) { const STri &t = o.tri[o.tri_of[k]>>2]; m += cross(x[t.v[1]]-x[t.v[0]], x[t.v[2]]-x[t.v[0]]); }
        up[i] = unit(m);
    }
    __syncthreads();
    auto tri_n = [&](int ti) { const STri &tr = o.tri[ti]; return unit(cross(x[tr.v[1]]-x[tr.v[0]], x[tr.v[2]]-x[tr.v[0]])); };
    Tri *tri = w.tri+w.dtri0+size_t(en)*w.dtris;
    V *nrm = w.dnrm+size_t(en)*w.dtris*3;
    for (int f = prefix+tid; f < w.dtris; f += THREADS) {
        const Tri &s = w.tri[w.dsrc+f]; Tri &t = tri[f];
        const SkinCorner *k = o.skin+3*(s.id-source);
        const int kind = o.bank.n ? 0 : k[0].kind;
        V p[3], nm[3]; bool rim = false;
        if (kind == 0) {
            for (int j = 0; j < 3; j++) {
                if (o.bank.n) { p[j] = v3(x[k[j].node]); rim = true; continue; }
                const V m = up[k[j].node]; const float a = clamp(k[j].side, -1, 1);
                p[j] = v3(x[k[j].node])+m*(a*o.stuff[o.node[k[j].node].stuff].half);
                nm[j] = m*a; rim |= a == 0 || fabsf(k[j].side) > 1;
            }
        } else if (kind == 1) {
            const bool flat = k[0].side == k[1].side && k[1].side == k[2].side;
            if (!flat) {
                for (int j = 0; j < 3; j++) { p[j] = v3(x[k[0].node]); nm[j] = v3(0); }
            } else {
                const V fn = tri_n(k[0].aux);
                for (int j = 0; j < 3; j++) {
                    const float h = o.stuff[o.node[k[j].node].stuff].half;
                    p[j] = v3(x[k[j].node])+fn*(k[j].side*h);
                    nm[j] = fn*k[j].side;
                }
            }
        } else if (kind == 2) {
            if (k[0].u > .5f) {
                for (int j = 0; j < 3; j++) { p[j] = v3(x[k[0].node]); nm[j] = v3(0); }
            } else {
                const int ti = k[0].aux>>2, ek = k[0].aux&3;
                const STri &tr = o.tri[ti];
                const V fn = tri_n(ti), e = unit(v3(x[tr.v[(ek+1)%3]])-v3(x[tr.v[ek]])), out = cross(e, fn);
                for (int j = 0; j < 3; j++) {
                    const float phi = k[j].side, h = o.stuff[o.node[k[j].node].stuff].half;
                    const V dir = fn*cosf(phi)+out*sinf(phi);
                    p[j] = v3(x[k[j].node])+dir*h;
                    nm[j] = dir;
                }
            }
        } else if (kind == 3) {
            const SHinge &hg = o.hinge[k[0].aux];
            const V fn0 = tri_n(hg.tri[0]>>2), fn1 = tri_n(hg.tri[1]>>2);
            const V e = unit(v3(x[hg.v[1]])-v3(x[hg.v[0]])), out0 = cross(e, fn0);
            const float sn = dot(cross(fn0, fn1), e), cs = dot(fn0, fn1);
            const float ang = cs < -.999999f ? 3.14159265f : atan2f(sn, cs);
            const float sgn = ang >= 0.f ? 1.f : -1.f, aa = fabsf(ang);
            if (k[0].u > .5f || aa < 1e-3f) {
                for (int j = 0; j < 3; j++) { p[j] = v3(x[hg.v[0]]); nm[j] = v3(0); }
            } else {
                const V n0 = fn0*sgn;
                for (int j = 0; j < 3; j++) {
                    const float phi = k[j].side*aa, h = o.stuff[o.node[k[j].node].stuff].half;
                    const V dir = n0*cosf(phi)+out0*sinf(phi);
                    p[j] = v3(x[k[j].node])+dir*h;
                    nm[j] = dir;
                }
                if (sgn < 0.f) { V tp = p[1]; p[1] = p[2]; p[2] = tp; V tn = nm[1]; nm[1] = nm[2]; nm[2] = tn; }
            }
        } else {
            for (int j = 0; j < 3; j++) {
                const float h = o.stuff[o.node[k[j].node].stuff].half;
                const V dir = v3(k[j].side, k[j].u, k[j].v);
                p[j] = v3(x[k[j].node])+dir*h;
                nm[j] = dir;
            }
        }
        t.id = s.id; t.mat = s.mat; t.feature = s.feature;
        t.a = p[0]; t.e1 = p[1]-p[0]; t.e2 = p[2]-p[0];
        if (rim) { const V m = unit(cross(t.e1, t.e2)); for (int j = 0; j < 3; j++) nrm[3*f+j] = m; }
        else for (int j = 0; j < 3; j++) nrm[3*f+j] = nm[j];
    }
    __syncthreads();
    const int first = w.dnode0+en*w.dnodes;
    for (int l = 0; l < nlevel; l++) {
        for (int q = levels[l]+tid; q < levels[l+1]; q += THREADS) {
            const Node &s = w.node[w.dnsrc+order[q]];
            Node &r = w.node[first+order[q]];
            for (int i = 0; i < 4; i++) {
                r.count[i] = s.count[i];
                V lo = v3(1e30f), hi = v3(-1e30f);
                if (s.count[i] > 0) {
                    r.child[i] = s.child[i]-w.dsrc+w.dtri0+en*w.dtris;
                    for (int f = r.child[i]; f < r.child[i]+s.count[i]; f++) {
                        const Tri &t = w.tri[f];
                        for (V p : {t.a, t.a+t.e1, t.a+t.e2}) { lo = vmin(lo, p); hi = vmax(hi, p); }
                    }
                } else if (!s.count[i]) {
                    r.child[i] = s.child[i]-w.dnsrc+first;
                    const Node &k = w.node[r.child[i]];
                    for (int j = 0; j < 4; j++) if (k.count[j] >= 0) { lo = vmin(lo, v3(k.lo[0][j], k.lo[1][j], k.lo[2][j])); hi = vmax(hi, v3(k.hi[0][j], k.hi[1][j], k.hi[2][j])); }
                }
                r.lo[0][i] = lo.x; r.lo[1][i] = lo.y; r.lo[2][i] = lo.z; r.hi[0][i] = hi.x; r.hi[1][i] = hi.y; r.hi[2][i] = hi.z;
            }
        }
        __syncthreads();
    }
}
struct Part { char *now, *was; size_t each; };           // what every copy has for itself, and how it was, see soft_keep
struct SoftHost { Soft o; Soft *card; std::vector<void *> held; std::vector<Part> own; size_t batch; std::vector<D3> start; std::vector<float> rest; int source; };
std::map<const Sim *, SoftHost> made;
template<class T> int put(SoftHost &h, const T *&to, const T *from, size_t n) {
    T *p; CHECK(cudaMalloc(&p, sizeof(T)*std::max<size_t>(n, 1))); h.held.push_back(p); to = p;
    return n ? cudaMemcpy(p, from, sizeof(T)*n, cudaMemcpyHostToDevice) : 0;
}
template<class T> int room(SoftHost &h, T *&to, size_t n) {
    CHECK(cudaMalloc(&to, sizeof(T)*n)); h.held.push_back(to);
    return cudaMemset(to, 0, sizeof(T)*n);
}
#include "net_plan.h"
struct HistorySize {
    size_t *words;
    template<class T> HD void operator()(T *, size_t, int capacity, int) const {
        static_assert(sizeof(T)%sizeof(unsigned) == 0);
        *words += capacity*(sizeof(T)/sizeof(unsigned));
    }
};
int reserve_history(SoftHost &h) {
    Soft &o = h.o;
    o.history_words = 3;  // live rows, contact list selector, CCD entries
    soft_history(o, 0, 0, 0, 0, HistorySize{&o.history_words});
    return room(h, o.history, h.batch*o.history_words);
}
template<class T> int apiece(SoftHost &h, T *&to, size_t n) {  // the same for all copies
    CHECK(room(h, to, n));
    T *was; CHECK(room(h, was, n)); h.own.push_back({(char *)to, (char *)was, sizeof(T)*n/h.batch});
    return 0;
}
template<class T> int fetch(std::vector<T> &to, const T *from, size_t n) { to.resize(n); return n ? cudaMemcpy(to.data(), from, sizeof(T)*n, cudaMemcpyDeviceToHost) : 0; }
// Corners where three or more sharp edges of a rigid thing meet: the points that a sheet between its nodes would not notice.
int corners(const Sim &s, const Body *bodies, std::vector<SCorner> &out) {
    std::vector<BodyMesh> body; CHECK(fetch(body, s.w.body, s.w.nb));
    int nc = 0;
    for (const BodyMesh &m : body) nc = std::max(nc, m.cluster0+m.nclusters);
    std::vector<Cluster> cluster; CHECK(fetch(cluster, s.w.cluster, nc));
    int nv = 0, ne = 0;
    for (const Cluster &c : cluster) { nv = std::max(nv, c.v0+c.nv); ne = std::max(ne, c.e0+c.ne); }
    std::vector<int> vlist, elist; CHECK(fetch(vlist, s.w.vlist, nv)); CHECK(fetch(elist, s.w.elist, ne));
    int me = 0; for (int e : elist) me = std::max(me, e+1);
    std::vector<Edge> edge; CHECK(fetch(edge, s.w.edge, me));
    for (int b = 0; b < s.w.nb; b++) if (body[b].root >= 0 && bodies[b].kind != CABLE) {
        std::map<int, int> sharp; std::set<int> own;
        for (int k = body[b].cluster0; k < body[b].cluster0+body[b].nclusters; k++) {
            const Cluster &c = cluster[k];
            for (int j = c.v0; j < c.v0+c.nv; j++) own.insert(vlist[j]);
            for (int j = c.e0; j < c.e0+c.ne; j++) { const Edge &e = edge[elist[j]]; if (dot(e.n0, e.n1) < .94f) { sharp[e.va]++; sharp[e.vb]++; } }
        }
        for (auto [v, n] : sharp) if (n > 2 && own.count(v)) out.push_back({b, v});
    }
    return 0;
}
int begin(Sim &s, SoftHost &h, int from, int to) {       // every sheet as it was at first
    const Soft &o = h.o;
    std::vector<SEnv> env(1); env[0] = {}; env[0].fresh = 1;
    for (int e = from; e < to; e++) {
        CHECK(cudaMemcpy(o.env+e, env.data(), sizeof(SEnv), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(o.x+size_t(e)*o.n, h.start.data(), sizeof(D3)*o.n, cudaMemcpyHostToDevice));
        if (o.nhinge) CHECK(cudaMemcpy(o.rest+size_t(e)*o.nhinge, h.rest.data(), sizeof(float)*o.nhinge, cudaMemcpyHostToDevice));
        if (o.glue) { std::vector<Bond> none(o.n); for (Bond &b : none) { b = {}; b.body = UNGLUED; } CHECK(cudaMemcpy(o.bond+size_t(e)*o.n, none.data(), sizeof(Bond)*o.n, cudaMemcpyHostToDevice)); }
        if (o.npin) CHECK(cudaMemset(o.holes+size_t(e)*o.npin, 0, sizeof(Hole)*o.npin));
        CHECK(cudaMemset(o.v+size_t(e)*o.n, 0, sizeof(float4)*o.n));
        if (o.nwall) { CHECK(cudaMemset(o.wall_now+size_t(e)*o.nwall, 0, sizeof(SWallNow)*o.nwall)); CHECK(cudaMemset(o.kept+size_t(e)*o.n, 0, sizeof(D3)*o.n)); }
        if (o.ccd_cap) CHECK(cudaMemset(o.ccd_pairs+size_t(e)*o.ccd_cap, 0, sizeof(int4)));
        CHECK(cudaMemset(o.rub+size_t(e)*o.ntri, 255, sizeof(SRub)*o.ntri));      // not a number: nothing rubs yet, whatever its shape
    }
    return 0;
}
}

int sharp_edges(const Sim &s, uint8_t *tri, uint8_t *node);
// count: nodes, triangles, hinges, spots, stuffs. After mesh_physics, which knows the bodies.
extern "C" int mesh_soft(Sim *s, const Body *bodies, const int *count, const Stuff *stuff, const SNode *node, const STri *tri, const SHinge *hinge, const SSpot *spot, const SkinCorner *skin,
                         const D3 *start, const float *rest, const unsigned *kin, const Brick *brick, const int3 *ranges, const M3 *inverse,
                         const SWall *wall, const SLot *lot, const int *seat, const int *line, const int *stage, const float4 *factor) {
    Work work;
    auto make = [&]() -> int {
        for (int i = 0; i < count[4] && !count[5]; i++) if (!(stuff[i].core >= 0)) return cudaErrorInvalidValue;      // below 0 says: a solid. Without bricks the card would read lists that are not there
        SoftHost &h = made[s] = {}; Soft &o = h.o;
        o.n = count[0]; o.ntri = count[1]; o.nhinge = count[2]; o.nspot = count[3]; o.nstuff = count[4];
        if (o.n > 16384 || o.ntri > 2*o.n+MAX_STRI || !s->w.dbody) return cudaErrorInvalidValue;
        h.start.assign(start, start+o.n); h.rest.assign(rest, rest+o.nhinge);
        std::vector<int> f[2], of[2];                    // triangles and hinges of every node
        for (int k = 0; k < 2; k++) {
            const int m = k ? o.nhinge : o.ntri, each = k ? 4 : 3;
            auto node_of = [&](int i, int j) { return k ? hinge[i].v[j] : tri[i].v[j]; };
            f[k].assign(o.n+1, 0); of[k].resize(size_t(m)*each);
            for (int i = 0; i < m; i++) for (int j = 0; j < each; j++) f[k][node_of(i, j)+1]++;
            for (int i = 0; i < o.n; i++) f[k][i+1] += f[k][i];
            std::vector<int> at = f[k];
            for (int i = 0; i < m; i++) for (int j = 0; j < each; j++) of[k][at[node_of(i, j)]++] = 4*i+j;
        }
        std::vector<int> around{0}; std::vector<SNear> near;
        for (int i = 0; i < o.n; i++) {
            std::multimap<int, SNear> of_i;
            for (int k = f[0][i]; k < f[0][i+1]; k++) for (int q = 0; q < 3; q++) {
                const int t = of[0][k]>>2, z = of[0][k]&3, j = tri[t].v[q];
                if (q == z) continue;
                auto it = of_i.upper_bound(j);           // two triangles fill an entry; an edge on a seam may have more, then the neighbour has another one
                if (it == of_i.begin() || (--it)->first != j || it->second.tri[1] >= 0) it = of_i.emplace(j, SNear{j, {-1, -1}});
                it->second.tri[it->second.tri[0] >= 0] = 16*t+4*z+q;
            }
            // Tubes project transverse shear over the pair of triangles
            // along each cell diagonal. Its other two corners couple too.
            for (int k = f[0][i]; k < f[0][i+1]; k++) {
                int t = of[0][k]>>2;
                if ((of[0][k]&3) != 1 || stuff[tri[t].stuff].press != -3 || stuff[tri[t].stuff].stuck) continue;
                if (tri[t].hinge[2] < 0 || tri[t].hinge[2] >= o.nhinge) return cudaErrorInvalidValue;
                const SHinge &g = hinge[tri[t].hinge[2]];
                int other = (g.tri[0]>>2) == t ? g.tri[1]>>2 : g.tri[0]>>2;
                if (other < 0 || other >= o.ntri || tri[other].hinge[2] != tri[t].hinge[2] || tri[t].stuff != tri[other].stuff) return cudaErrorInvalidValue;
                int j = tri[other].v[1];
                if (!of_i.count(j)) of_i.emplace(j, SNear{j, {-2-16*t, -1}});
            }
            for (auto &[j, x] : of_i) near.push_back(x);
            around.push_back(int(near.size()));
        }
        std::vector<int> slice{0};
        for (int i = 0; i < o.n; i += 32) { int most = 0; for (int j = i; j < std::min(i+32, o.n); j++) most = std::max(most, around[j+1]-around[j]); slice.push_back(slice.back()+most); }
        o.wide = 0;
        for (int i = 0; i < o.ntri; i++) {               // two edges of the triangle at rest: from `inv`, or of a solid (it has none) from its nodes
            const float *z = tri[i].inv, d = z[0]*z[3]-z[1]*z[2]; const V p0 = node[tri[i].v[0]].flat;
            const V a = d ? v3(z[3], -z[2], 0)/d : node[tri[i].v[1]].flat-p0, b = d ? v3(-z[1], z[0], 0)/d : node[tri[i].v[2]].flat-p0;
            for (V p : {a+b, a*2-b, b*2-a}) o.wide = fmaxf(o.wide, len(p)/3);
        }
        std::vector<SCorner> sharp; CHECK(corners(*s, bodies, sharp)); o.ncorner = int(sharp.size());
        std::vector<BodyMesh> body; CHECK(fetch(body, s->w.body, s->w.nb));
        std::vector<Tri> own; CHECK(fetch(own, (const Tri *)s->w.tri+s->w.dsrc+s->cable_faces, s->w.dtris-s->cable_faces));
        h.source = 1<<30; for (const Tri &t : own) h.source = std::min(h.source, t.id);
        CHECK(put(h, o.stuff, stuff, o.nstuff)); CHECK(put(h, o.node, node, o.n)); CHECK(put(h, o.tri, tri, o.ntri)); CHECK(put(h, o.hinge, hinge, o.nhinge)); CHECK(put(h, o.spot, spot, o.nspot)); o.kins = (o.ntri+31)/32; CHECK(put(h, o.kin, kin, size_t(o.nspot)*o.kins));
        o.kin_shared_only = true;
        for (int i = o.n; i < o.nspot && o.kin_shared_only; i++) {
            const int i0 = spot[i].v[0], i1 = spot[i].v[1];
            const unsigned *ki = kin+size_t(i)*o.kins;
            for (int f = 0; f < o.ntri; f++) if (ki[f>>5]>>(f&31)&1) {
                const int *tv = tri[f].v;
                if (tv[0] != i0 && tv[1] != i0 && tv[2] != i0 && tv[0] != i1 && tv[1] != i1 && tv[2] != i1) { o.kin_shared_only = false; break; }
            }
        }
        CHECK(put(h, o.corner, sharp.data(), sharp.size())); CHECK(put(h, o.skin, skin, own.size()*3));
        CHECK(put(h, o.tri_first, f[0].data(), f[0].size())); CHECK(put(h, o.tri_of, of[0].data(), of[0].size()));
        CHECK(put(h, o.hinge_first, f[1].data(), f[1].size())); CHECK(put(h, o.hinge_of, of[1].data(), of[1].size()));
        CHECK(put(h, o.near_first, around.data(), around.size())); CHECK(put(h, o.near, near.data(), near.size())); CHECK(put(h, o.slice, slice.data(), slice.size()));
        const size_t B = h.batch = s->batch, n = B*o.n;
        o.nb = count[5];
        if (o.n > MAX_SOFT || o.ntri > MAX_STRI) {
            if (!o.nb || o.ntri > 3*o.n) return cudaErrorInvalidValue;
            CHECK(apiece(h, o.work, n));
        }
        o.paired = count[12] != 0;
        if (o.paired) {
            if (!o.nb || o.nspot != o.n) return cudaErrorInvalidValue;
            o.nspot += o.ntri;  // extra quadrature points, implicit in the triangles
        }
        o.ring = o.nb && o.nstuff == 1 && stuff[0].core == -3;
        o.tube = o.nstuff == 1 && stuff[0].press == -3;
        o.bonded = o.nb && !count[6] && o.nstuff == 1;
        o.foundation = o.bonded && stuff[0].firm > 0;
        if (o.foundation) { CHECK(put(h, o.anchor, start, o.n)); }
        if (o.nb) {
            std::vector<int> bf(o.n+1), bo(8*o.nb);
            for (int i = 0; i < o.nb; i++) for (int v : brick[i].v) bf[v+1]++;
            for (int i = 0; i < o.n; i++) bf[i+1] += bf[i];
            auto cursor = bf;
            for (int i = 0; i < o.nb; i++) for (int j = 0; j < 8; j++) bo[cursor[brick[i].v[j]]++] = 8*i+j;
            CHECK(put(h, o.bf, bf.data(), bf.size())); CHECK(put(h, o.bo, bo.data(), bo.size()));
            CHECK(put(h, o.ranges, ranges, o.n)); CHECK(put(h, o.inverse, inverse, count[6]));
            CHECK(put(h, o.brick, brick, o.nb)); CHECK(apiece(h, o.frame, B*o.nb)); CHECK(apiece(h, o.local, B*o.nb*o.stride()));
        }
        o.nwall = count[7]; o.nstage = count[9]; o.nfactor = count[10]; o.nsweep = count[11];
        if (o.nwall) {
            CHECK(put(h, o.wall, wall, o.nwall)); CHECK(put(h, o.lot, lot, count[8])); CHECK(put(h, o.seat, seat, 2*size_t(o.n))); CHECK(put(h, o.line, line, stage[o.nstage])); CHECK(put(h, o.stage, stage, o.nstage+1));
            CHECK(put(h, o.factor0, factor, o.nfactor));
            CHECK(apiece(h, o.factor_step, B)); CHECK(apiece(h, o.wall_now, B*o.nwall)); CHECK(apiece(h, o.kept, n)); CHECK(apiece(h, o.factor, B*o.nfactor)); CHECK(apiece(h, o.sweep, 2*B*o.nsweep));
        }
        o.rows = o.nspot*SPOT_ROWS+NEAR_CORNERS;         // all that a search can find
        if (o.rows < o.n) return cudaErrorInvalidValue;  // node scratch in now, checkpoints and slip in raw
        CHECK(room(h, o.full, 3)); CHECK(cudaMemset(o.full, 0, 3*sizeof(int)));
        CHECK(apiece(h, o.env, B)); CHECK(apiece(h, o.x, n)); CHECK(apiece(h, o.v, n)); CHECK(apiece(h, o.imp, n)); CHECK(apiece(h, o.rest, B*std::max(o.nhinge, 1))); CHECK(apiece(h, o.rub, B*o.ntri));
        CHECK(apiece(h, o.raw, B*(size_t(o.nspot)*SPOT_ROWS+NEAR_CORNERS))); CHECK(apiece(h, o.row, 2*B*o.rows)); CHECK(apiece(h, o.first, B*(o.nspot+2)));
        CHECK(apiece(h, o.link, B*(o.n+1))); CHECK(apiece(h, o.links, B*6*o.rows)); CHECK(apiece(h, o.fill, n)); CHECK(apiece(h, o.listed, B*o.ntri)); CHECK(apiece(h, o.seen, B*o.nspot));
        CHECK(apiece(h, o.normal, n)); CHECK(apiece(h, o.was, n)); CHECK(apiece(h, o.force, n)); CHECK(apiece(h, o.block, 96*B*slice.back())); CHECK(cudaMemset(o.block, 0, sizeof(float4)*96*B*slice.back())); CHECK(apiece(h, o.busy, n)); CHECK(apiece(h, o.hard, B*6*o.rows)); CHECK(apiece(h, o.live, B*(o.rows+1))); CHECK(apiece(h, o.press, 4*B*o.rows)); CHECK(apiece(h, o.face, 5*B*o.rows)); CHECK(apiece(h, o.now, 2*B*o.rows)); CHECK(apiece(h, o.packed, B*6*o.rows)); CHECK(apiece(h, o.felt, B*o.rows)); CHECK(apiece(h, o.own, 2*n)); CHECK(apiece(h, o.t, B*o.ntri)); CHECK(apiece(h, o.h, B*std::max(o.nhinge, 1)));
        CHECK(apiece(h, o.r, n)); CHECK(apiece(h, o.q, n)); CHECK(apiece(h, o.d, n)); CHECK(apiece(h, o.diag, 2*n)); CHECK(apiece(h, o.base, 2*n));
        CHECK(room(h, o.sharp_tri, s->w.ntri)); CHECK(room(h, o.sharp_node, s->w.ntri+s->w.nb)); CHECK(sharp_edges(*s, o.sharp_tri, o.sharp_node));
        bool has_sheet = false;
        for (int i = 0; i < o.nstuff; i++) has_sheet |= stuff[i].core >= 0;
        const bool sheet = has_sheet && !o.nb && !o.nwall && !o.paired && o.ntri >= 2;
        if (sheet) CHECK(plan_net(h, stuff, node, hinge, around, near, slice));
        o.ccd_cap = sheet ? 32768 : 0;
        if (o.ccd_cap) CHECK(apiece(h, o.ccd_pairs, B*size_t(o.ccd_cap)));
        CHECK(reserve_history(h));
        const Soft *card; CHECK(put(h, card, &o, 1)); s->soft = h.card = const_cast<Soft *>(card);
        return begin(*s, h, 0, s->batch);
    };
    return fail(make());
}
// Root nodes keep their mass. Their positions are prescribed by the
// rigid frame and their impulses are projected back to it in soft_solve.
extern "C" int mesh_soft_mount(Sim *s, const int *parent, const D3 *anchor) {
    Work work;
    auto mount = [&]() -> int {
        SoftHost &h = made.at(s); Soft &o = h.o;
        for (int i = 0; i < o.n; i++)
            if (parent[i] <= -s->w.nb || parent[i] >= s->w.nb) return cudaErrorInvalidValue;
        CHECK(put(h, o.parent, parent, o.n));
        CHECK(put(h, o.anchor, anchor, o.n));
        CHECK(cudaMemcpy(h.card, &o, sizeof o, cudaMemcpyHostToDevice));
        s->mounted = true;
        return 0;
    };
    return fail(mount());
}
extern "C" int mesh_pinboard(Sim *s, int n, const Needle *pin) {
    Work work;
    auto attach = [&]() -> int {
        SoftHost &h = made.at(s); Soft &o = h.o;
        if (n <= 0 || n > 128 || o.npin || o.bank.n) return cudaErrorInvalidValue;
        std::set<int> seen;
        for (int i = 0; i < n; i++)
            if (pin[i].body <= 0 || pin[i].body >= s->w.nb || pin[i].board <= 0 ||
                pin[i].board >= s->w.nb || !seen.insert(pin[i].body).second) return cudaErrorInvalidValue;
        o.npin = n;
        CHECK(put(h, o.pin, pin, n));
        CHECK(apiece(h, o.holes, h.batch*n));
        CHECK(room(h, o.saved_holes, h.batch*n));
        CHECK(cudaMemcpy(h.card, &o, sizeof o, cudaMemcpyHostToDevice));
        return 0;
    };
    return fail(attach());
}
#include "finger_host.h"
// The state of one copy: get (set 0), put back (1), or as at the start (2; env -1: all copies). Places as doubles (n x 3), and `rest` of it: everything else, exactly. Returns nothing but an error.
extern "C" int mesh_soft_state(Sim *s, int env, int set, void *blob, long long *bytes) {
    Work work;
    auto go = [&]() -> int {
        SoftHost &h = made.at(s); const Soft &o = h.o;
        if (o.bank.n) return bank_state(*s, h, env, set, blob, bytes);
        if (set == 2) return begin(*s, h, env < 0 ? 0 : env, env < 0 ? s->batch : env+1);
        if (env < 0 || env >= s->batch) return cudaErrorInvalidValue;
        const size_t e = env; SEnv v;
        if (set) memcpy(&v, (char *)blob+sizeof(D3)*o.n, sizeof v); else CHECK(cudaMemcpy(&v, o.env+e, sizeof v, cudaMemcpyDeviceToHost));
        const std::pair<void *, size_t> parts[] = {
            {o.x+e*o.n, sizeof(D3)*o.n}, {o.env+e, sizeof(SEnv)}, {o.v+e*o.n, sizeof(float4)*o.n}, {o.was+e*o.n, sizeof(V)*o.n}, {o.rest+e*o.nhinge, sizeof(float)*o.nhinge}, {o.rub+e*o.ntri, sizeof(SRub)*o.ntri},
            {o.first+e*(o.nspot+2), sizeof(int)*(o.nspot+2)}, {o.seen+e*o.nspot, sizeof(SSpotNow)*o.nspot}, {o.link+e*(o.n+1), sizeof(int)*(o.n+1)},
            {o.npin ? o.holes+e*o.npin : nullptr, sizeof(Hole)*o.npin},
            {o.row+(2*e+v.flip)*o.rows, sizeof(SRow)*v.nrow}, {o.links+e*6*o.rows, sizeof(int)*6*v.nrow},
            {o.wall_now+e*o.nwall, sizeof(SWallNow)*o.nwall}, {o.kept+e*o.n, o.nwall ? sizeof(D3)*o.n : 0}, {o.glue ? o.bond+e*o.n : nullptr, o.glue ? sizeof(Bond)*o.n : 0}};
        size_t at = 0;
        for (auto [p, n] : parts) {
            if (blob && n) CHECK(set ? cudaMemcpy(p, (char *)blob+at, n, cudaMemcpyHostToDevice) : cudaMemcpy((char *)blob+at, p, n, cudaMemcpyDeviceToHost));
            at += n;
        }
        if (set && o.nwall) {                            // the factors are not part of the state: they are made again from `kept`
            std::vector<SWallNow> walls; CHECK(fetch(walls, o.wall_now+e*o.nwall, o.nwall));
            for (SWallNow &w : walls) w.stale = 1;
            CHECK(cudaMemcpy(o.wall_now+e*o.nwall, walls.data(), sizeof(SWallNow)*o.nwall, cudaMemcpyHostToDevice));
        }
        if (set && o.ccd_cap) CHECK(cudaMemset(o.ccd_pairs+e*size_t(o.ccd_cap), 0, sizeof(int4)));
        *bytes = (long long)at;
        return 0;
    };
    return fail(go());
}
// Was there ever no room for a contact, since the last time this was asked? Then how much was wanted, see Soft.full.
extern "C" int mesh_soft_full(Sim *s, int *full) {
    Work work;
    auto go = [&]() -> int {
        const Soft &o = made.at(s).o;
        CHECK(cudaMemcpy(full, o.full, 3*sizeof(int), cudaMemcpyDeviceToHost));
        if (full[0] || full[1] || full[2]) CHECK(cudaMemset(o.full, 0, 3*sizeof(int)));
        return 0;
    };
    return fail(go());
}
int soft_count(const Sim &s) { return made.at(const_cast<Sim *>(&s)).o.n; }
int soft_nodes(const Sim &s, float *y, int from, int to) {
    const Soft &o = made.at(const_cast<Sim *>(&s)).o; const size_t n = size_t(to-from)*o.n;
    std::vector<D3> x; std::vector<float4> v;
    CHECK(fetch(x, o.x+size_t(from)*o.n, n)); CHECK(fetch(v, o.v+size_t(from)*o.n, n));
    for (size_t i = 0; i < n; i++, y += 6) { y[0] = float(x[i].x); y[1] = float(x[i].y); y[2] = float(x[i].z); y[3] = v[i].x; y[4] = v[i].y; y[5] = v[i].z; }
    return 0;
}
int bend_soft(Sim &s) {
    const int n = int(s.levels.size())-1;
    bend_kernel<<<s.batch, THREADS>>>(s.w, s.soft, s.order, s.order+s.w.dnodes, n, made.at(&s).source, s.cable_faces);
    return cudaGetLastError();
}
int soft_keep(Sim &s, int from, int copies, bool back) {
    for (const Part &p : made.at(&s).own) CHECK(cudaMemcpyAsync((back ? p.now : p.was)+from*p.each, (back ? p.was : p.now)+from*p.each, p.each*copies, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    return 0;
}
void soft_destroy(Sim &s) {
    auto h = made.find(&s);
    if (h == made.end()) return;
    for (void *p : h->second.held) cudaFree(p);
    made.erase(h); s.soft = nullptr; s.mounted = false;
}

// Pieces of stiff sheets (patch.h, engine/patch.py): counts: pieces, blocks, stages, float4 of a factor and of a vector.
extern "C" int mesh_soft_patch(Sim *s, const int *count, const SLot *lot, const int *of, const int *first, const int *node, const int *home, const int *list, const int *line, const int *stage) {
    Work work;
    auto patch = [&]() -> int {
        SoftHost &h = made.at(s); Soft &o = h.o; const size_t B = s->batch, n = B*o.n; const int g = count[0], *hf = home+2*g+1;
        o.npatch = g; o.nplot = count[1]; o.npstage = count[2]; o.npfactor = count[3]; o.npsweep = count[4];
        CHECK(put(h, o.plot, lot, o.nplot)); CHECK(put(h, o.pof, of, o.n)); CHECK(put(h, o.pfirst, first, g+1)); CHECK(put(h, o.pnode, node, first[g])); CHECK(put(h, o.phome, home, 3*size_t(g)+2));
        CHECK(put(h, o.plist, list, size_t(home[2*g])+hf[g])); CHECK(put(h, o.pline, line, stage[o.npstage])); CHECK(put(h, o.pstage, stage, o.npstage+1));
        CHECK(apiece(h, o.pbase, B*o.npfactor)); CHECK(apiece(h, o.pfactor, B*o.npfactor)); CHECK(apiece(h, o.psweep, 2*B*o.npsweep)); CHECK(apiece(h, o.parm, n)); CHECK(apiece(h, o.pload, 4*n));
        return cudaMemcpy(h.card, &o, sizeof(Soft), cudaMemcpyHostToDevice);
    };
    return fail(patch());
}
// What sticks (glue.h), for every node.
extern "C" int mesh_soft_glue(Sim *s, const Glue *glue) {
    Work work;
    auto stick = [&]() -> int {
        SoftHost &h = made.at(s); Soft &o = h.o;
        CHECK(put(h, o.glue, glue, o.n)); CHECK(apiece(h, o.bond, size_t(s->batch)*o.n));
        CHECK(room(h, o.saved_bond, h.batch*o.n));
        CHECK(cudaMemcpy(h.card, &o, sizeof(Soft), cudaMemcpyHostToDevice));
        return begin(*s, h, 0, s->batch);
    };
    return fail(stick());
}
