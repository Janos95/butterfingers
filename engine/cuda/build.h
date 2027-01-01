// Host-side preparation: BVH over each body, contact features and their clusters.
#pragma once
#include "scene.h"
#include <algorithm>
#include <array>
#include <map>
#include <stdexcept>
#include <vector>

struct Box { V lo = v3(1e30f), hi = v3(-1e30f);
    void add(V p) { lo = vmin(lo, p); hi = vmax(hi, p); }
    void add(const Box &b) { lo = vmin(lo, b.lo); hi = vmax(hi, b.hi); }
    float area() const { V d = hi-lo; return d.x < 0 ? 0 : d.x*d.y+d.y*d.z+d.z*d.x; } };

struct Builder {
    std::vector<Box> box; std::vector<V> mid; std::vector<int> order;
    std::vector<Node> node;
    static float at(V a, int i) { return i == 0 ? a.x : i == 1 ? a.y : a.z; }
    Box bounds(int b, int e) const { Box r; for (int i = b; i < e; i++) r.add(box[order[i]]); return r; }
    // Binned surface-area split of [b, e). Returns b when a leaf is better.
    int split(int b, int e) {
        int n = e-b;
        if (n <= 1) return b;
        Box c;
        for (int i = b; i < e; i++) c.add(mid[order[i]]);
        constexpr int K = 24;
        float best = 1e30f, parent = bounds(b, e).area();
        int axis = -1, cut = 0;
        for (int a = 0; a < 3; a++) {
            float lo = at(c.lo, a), w = at(c.hi, a)-lo;
            if (w < 1e-9f) continue;
            Box bin[K]; int count[K] = {};
            for (int i = b; i < e; i++) {
                int k = std::min(K-1, int((at(mid[order[i]], a)-lo)/w*K));
                bin[k].add(box[order[i]]); count[k]++;
            }
            float right[K]; Box r; int m = 0;
            for (int k = K-1; k > 0; k--) { r.add(bin[k]); m += count[k]; right[k] = r.area()*m; }
            Box l; m = 0;
            for (int k = 1; k < K; k++) {
                l.add(bin[k-1]); m += count[k-1];
                if (m && m < n && l.area()*m+right[k] < best) { best = l.area()*m+right[k]; axis = a; cut = k; }
            }
        }
        if (n <= 4 && best+parent >= parent*n) return b;
        if (axis < 0) return n <= 4 ? b : (b+e)/2;
        float lo = at(c.lo, axis), w = at(c.hi, axis)-lo;
        auto m = std::partition(order.begin()+b, order.begin()+e,
                                [&](int i) { return std::min(K-1, int((at(mid[i], axis)-lo)/w*K)) < cut; });
        int r = int(m-order.begin());
        return r == b || r == e ? (b+e)/2 : r;
    }
    int make(int b, int e) {
        std::vector<std::pair<int, int>> kids = {{b, e}};
        std::vector<char> leaf = {0};
        while (kids.size() < 4) {
            int pick = -1; float big = -1;
            for (size_t i = 0; i < kids.size(); i++) if (!leaf[i]) {
                float a = bounds(kids[i].first, kids[i].second).area();
                if (a > big) { big = a; pick = int(i); }
            }
            if (pick < 0) break;
            auto [x, y] = kids[pick];
            int m = split(x, y);
            if (m == x) { leaf[pick] = 1; continue; }
            kids[pick] = {x, m}; leaf[pick] = 0;
            kids.push_back({m, y}); leaf.push_back(0);
        }
        int id = int(node.size());
        node.push_back({});
        Node r;
        for (int i = 0; i < 4; i++) {
            Box q; r.child[i] = 0; r.count[i] = -1;
            if (i < int(kids.size())) {
                auto [x, y] = kids[i];
                q = bounds(x, y);
                bool l = leaf[i];
                if (!l && y-x <= 4) { int m = split(x, y); l = m == x; }
                if (l) { r.child[i] = x; r.count[i] = y-x; } else { r.child[i] = make(x, y); r.count[i] = 0; }
            }
            for (int a = 0; a < 3; a++) { r.lo[a][i] = at(q.lo, a); r.hi[a][i] = at(q.hi, a); }
        }
        node[id] = r;
        return id;
    }
};

constexpr float KEEN = .9f, BLUNT = .0005f;              // rad, m: an edge that turns farther or is rounded less than this is sharp, see Vert::keen
struct HostWorld {
    std::vector<Node> node; std::vector<Tri> tri; std::vector<Shade> shade; std::vector<Feature> feat; std::vector<Vert> vert;
    std::vector<Edge> edge; std::vector<int> vlist, elist; std::vector<Cluster> cluster; std::vector<BodyMesh> body; std::vector<V> way;
    int ncell = 0;
};

// pos, nrm: 9 floats per triangle; uv: 6. Triangles of one body must be contiguous. Vertex numbers are welded per part.
inline HostWorld build_world(int nt, const float *pos, const float *nrm, const float *uv, const int *mat, const int *body,
                             const int *index, int nv, int nb, const Material *mats, const int *texdim) {
    HostWorld w;
    Builder b;
    std::vector<V> P(3*nt), G(nt);
    for (int i = 0; i < 3*nt; i++) P[i] = v3(pos[3*i], pos[3*i+1], pos[3*i+2]);
    b.box.resize(nt); b.mid.resize(nt); b.order.resize(nt);
    for (int i = 0; i < nt; i++) {
        for (int k = 0; k < 3; k++) b.box[i].add(P[3*i+k]);
        b.mid[i] = (b.box[i].lo+b.box[i].hi)*.5f;
        b.order[i] = i;
        G[i] = unit(cross(P[3*i+1]-P[3*i], P[3*i+2]-P[3*i]));
    }
    w.body.resize(nb);
    std::vector<int> first(nb+1, 0);
    for (int i = 0; i < nt; i++) first[body[i]+1]++;
    for (int i = 0; i < nb; i++) first[i+1] += first[i];
    for (int i = 0; i < nt; i++) if (i < first[body[i]] || i >= first[body[i]+1]) throw std::runtime_error("bodies must be contiguous");
    // Vertex normals weighted by corner angle; edges shared by exactly two faces.
    w.vert.assign(nv, {});
    std::map<std::pair<int, int>, std::array<int, 2>> half;
    for (int i = 0; i < nt; i++) for (int k = 0; k < 3; k++) {
        int a = index[3*i+k], c = index[3*i+(k+1)%3];
        V p = P[3*i+k], x = unit(P[3*i+(k+1)%3]-p), y = unit(P[3*i+(k+2)%3]-p);
        w.vert[a].p = p;
        w.vert[a].n += G[i]*acosf(clamp(dot(x, y), -1, 1));
        half[{a, c}] = {i, k};
    }
    for (auto &v : w.vert) { v.n = unit(v.n); v.rims = 0; v.keen = v3(0); }
    w.feat.assign(nt, {});
    std::vector<int> edge_body;
    std::vector<std::vector<V>> ways(nv), rims(nv);
    std::vector<char> dent(nv, 0);
    auto area2 = [&](int i) { return len(cross(P[3*i+1]-P[3*i], P[3*i+2]-P[3*i])); };
    // Fit a sphere tangent at each vertex. For each chord d to a neighbour,
    // |d|^2 / R = -2 n.d. Sum before dividing so tiny edges have little weight.
    std::vector<float> chords(nv);
    for (auto &[key, f] : half) {
        auto [a, c] = key;
        if (a > c) continue;
        auto it = half.find({c, a});
        if (it == half.end()) throw std::runtime_error("mesh is not closed");
        auto g = it->second;
        Edge e{w.vert[a].p, 0, w.vert[c].p, a, G[f[0]], c, G[g[0]], 0};
        float bend = dot(cross(e.n0, e.n1), unit(e.b-e.a)), cosine = dot(e.n0, e.n1);
        e.convex = bend > .012f || (cosine < -.99f);   // about 0.7 degrees or sharper
        if (bend > .004f) w.vert[a].rims = w.vert[c].rims = 1;          // for now: it sticks out
        if (fabsf(bend) > .012f || cosine < -.99f) { V d = unit(e.b-e.a); ways[a].push_back(d); ways[c].push_back(-d); }     // inward bends too: at them the surface goes on
        if (e.convex) for (int v : {a, c}) { rims[v].push_back(unit(e.n0+e.n1)); rims[v].push_back((v == a ? e.b-e.a : e.a-e.b)*fminf(.5f, .001f/fmaxf(len(e.b-e.a), 1e-9f))); }
        if (bend < -.35f) dent[a] = dent[c] = 1;           // 20 degrees or more inwards
        // Sharp: it turns by more than KEEN, or so soon that what is meant is a rounding of less than BLUNT.
        const float turned = acosf(clamp(cosine, -1, 1)), across = fminf(area2(f[0]), area2(g[0]))/fmaxf(len(e.b-e.a), 1e-9f);
        e.keen = bend > 0 && (turned > KEEN || (turned > .05f && across < BLUNT*turned));
        if (e.keen) for (int v : {a, c}) {
            const V d = unit(e.b-e.a); V &k = w.vert[v].keen;
            k = k.x == ALL_KEEN || (len2(k) > 0 && fabsf(dot(k, d)) < .85f) ? v3(ALL_KEEN) : d;
        }
        for (int v : {a, c}) {
            const V d = w.vert[a+c-v].p-w.vert[v].p;
            w.vert[v].curvature -= 2*dot(w.vert[v].n, d);
            chords[v] += len2(d);
        }
        int id = int(w.edge.size());
        w.feat[f[0]].e[f[1]] = id; w.feat[g[0]].e[g[1]] = ~id;   // the second face does not own the edge
        w.edge.push_back(e); edge_body.push_back(body[f[0]]);
    }
    for (int i = 0; i < nv; i++) {
        Vert &v = w.vert[i];
        v.curvature = len2(v.keen) > 0 ? 1/BLUNT : fmaxf(0, v.curvature/fmaxf(chords[i], 1e-20f));
        const auto &u = ways[i];
        w.vert[i].way = -1;
        if (u.size() == 2 && dot(u[0], u[1]) < -.9998f) { w.vert[i].way = int(w.way.size()); w.way.push_back(u[0]); }       // straight within a degree
    }
    std::vector<char> out(nv);
    for (int i = 0; i < nv; i++) out[i] = w.vert[i].rims != 0;
    for (int i = 0; i < nv; i++) {                       // where two walls of a hole meet at its rim, each piece of the rim has its own face to touch: their normals, see Vert::rims
        w.vert[i].rims = 0;
        std::vector<V> own;                              // each followed by a short way along that edge
        if (dent[i]) for (size_t k = 0; k < rims[i].size() && own.size() < 14; k += 2) {
            bool twice = false;
            for (size_t j = 0; j < own.size(); j += 2) twice |= dot(own[j], rims[i][k]) > .95f;
            if (!twice) { own.push_back(rims[i][k]); own.push_back(rims[i][k+1]); }
        }
        if (own.size() < 4) continue;
        w.vert[i].rims = int(w.way.size())<<3 | int(own.size()/2);
        w.way.insert(w.way.end(), own.begin(), own.end());
    }
    if (w.way.empty()) w.way.push_back(v3(0));
    for (int i = 0; i < nt; i++) for (int k = 0; k < 3; k++) w.feat[i].v[k] = index[3*i+k];
    std::vector<char> vdone(nv, 0), edone(w.edge.size(), 0);
    for (int i = 0; i < nb; i++) {
        BodyMesh m{};
        m.cluster0 = int(w.cluster.size());
        if (first[i] == first[i+1]) { m.root = -1; w.body[i] = m; continue; }
        m.root = b.make(first[i], first[i+1]);
        Box all = b.bounds(first[i], first[i+1]);
        m.c = (all.lo+all.hi)*.5f;
        for (int t = first[i]; t < first[i+1]; t++) for (int k = 0; k < 3; k++) m.r = fmaxf(m.r, len(P[3*t+k]-m.c));
        // Clusters follow BVH order, so neighbours in space stay together.
        for (int s = first[i]; s < first[i+1]; s += 16) {
            Cluster c{}; Box q;
            c.v0 = int(w.vlist.size()); c.e0 = int(w.elist.size());
            for (int j = s; j < std::min(s+16, first[i+1]); j++) for (int k = 0; k < 3; k++) {
                int t = b.order[j], v = w.feat[t].v[k], e = w.feat[t].e[k];
                if (e < 0) e = ~e;
                if (!vdone[v]) { vdone[v] = 1; if (out[v]) { w.vlist.push_back(v); q.add(w.vert[v].p); } }
                if (!edone[e]) { edone[e] = 1; if (w.edge[e].convex) { w.elist.push_back(e); q.add(w.edge[e].a); q.add(w.edge[e].b); } }
            }
            c.nv = int(w.vlist.size())-c.v0; c.ne = int(w.elist.size())-c.e0;
            if (!c.nv && !c.ne) continue;
            c.c = (q.lo+q.hi)*.5f;
            for (int j = c.v0; j < c.v0+c.nv; j++) c.r = fmaxf(c.r, len(w.vert[w.vlist[j]].p-c.c));
            for (int j = c.e0; j < c.e0+c.ne; j++) c.r = fmaxf(c.r, fmaxf(len(w.edge[w.elist[j]].a-c.c), len(w.edge[w.elist[j]].b-c.c)));
            w.cluster.push_back(c);
        }
        m.nclusters = int(w.cluster.size())-m.cluster0;
        w.body[i] = m;
    }
    w.node = b.node;
    std::vector<Feature> feat(nt);
    for (int j = 0; j < nt; j++) {
        int i = b.order[j];
        V a = P[3*i], e1 = P[3*i+1]-a, e2 = P[3*i+2]-a;
        w.tri.push_back({a, i, e1, mat[i], e2, 0});
        feat[j] = w.feat[i];
        Shade s{};
        for (int k = 0; k < 3; k++) {
            s.n[k] = v3(nrm[9*i+3*k], nrm[9*i+3*k+1], nrm[9*i+3*k+2]);
            s.uv[k] = make_float2(uv[6*i+2*k], uv[6*i+2*k+1]);
        }
        float area = len(cross(e1, e2)), size = fmaxf(len(e1), fmaxf(len(e2), len(e2-e1)));
        s.res = std::max(1, std::min(64, int(ceilf(size/.04f))));
        s.cache = w.ncell;
        w.ncell += s.res*s.res;
        int tex = mats[mat[i]].tex;
        if (tex >= 0) {
            float2 x = s.uv[0], y = s.uv[1], z = s.uv[2];
            float q = fabsf((y.x-x.x)*(z.y-x.y)-(y.y-x.y)*(z.x-x.x))*texdim[2*tex]*texdim[2*tex+1];
            s.lod = .5f*log2f(fmaxf(q, 1e-12f)/fmaxf(area, 1e-20f));
        }
        w.shade.push_back(s);
    }
    w.feat = feat;
    return w;
}

// Trees of the clear triangles alone, one per body (struct Glass). tri: in the order of the whole trees, feature: the body.
inline void build_glass(const std::vector<Tri> &tri, const Material *mats, int nb, std::vector<Node> &node, std::vector<Tri> &out, std::vector<Glass> &glass) {
    Builder b;
    std::vector<int> at;
    glass.assign(nb, {-1, v3(0), 0});
    for (int i = 0; i < nb; i++) {
        const int first = int(at.size());
        for (int f = 0; f < int(tri.size()); f++) if (tri[f].feature == i && mats[tri[f].mat].metal < 0) {
            Box q; q.add(tri[f].a); q.add(tri[f].a+tri[f].e1); q.add(tri[f].a+tri[f].e2);
            b.order.push_back(int(at.size())); b.box.push_back(q); b.mid.push_back((q.lo+q.hi)*.5f);
            at.push_back(f);
        }
        const int end = int(at.size());
        if (first == end) continue;
        Glass g{b.make(first, end), v3(0), 0};
        Box all = b.bounds(first, end);
        g.c = (all.lo+all.hi)*.5f;
        for (int j = first; j < end; j++) for (V p : {tri[at[j]].a, tri[at[j]].a+tri[at[j]].e1, tri[at[j]].a+tri[at[j]].e2}) g.r = fmaxf(g.r, len(p-g.c));
        g.r *= 1.00001f;
        glass[i] = g;
    }
    for (int j : b.order) { out.push_back(tri[at[j]]); out.back().id = at[j]; }
    node = b.node;
}
