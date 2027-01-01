// Symbolic block Cholesky of the mesh operator via nested dissection.
// Omit bending hinges that are weak compared to nodal mass so cloth nets keep
// 1-hop sparsity; stiff sheets and belts retain them automatically.
// If fill still exceeds the budget, bisect into independent principal blocks.
// Only the preconditioner drops omitted edges; the product keeps every coupling.
int plan_net(SoftHost &h, const Stuff *stuff, const SNode *node, const SHinge *hinge,
             const std::vector<int> &around, const std::vector<SNear> &near, const std::vector<int> &slice) {
    Soft &o = h.o;
    const int n = o.n;
    std::vector<std::map<int, std::vector<int3>>> terms(n);
    for (int i = 0; i < n; i++)
        for (int u = around[i]; u < around[i+1]; u++) {
            int pos = 96*(slice[i/32]+u-around[i])+i%32;
            terms[i][near[u].node].push_back({-1-pos, 0, 0});
        }
    for (int g = 0; g < o.nhinge; g++) {
        const Stuff &st = stuff[hinge[g].stuff];
        const float alt = hinge[g].high / std::max(hinge[g].width, 1e-6f);
        const float k_bend = answers(st, 0.001f) * hinge[g].k / std::max(alt*alt, 1e-8f);
        float m_min = node[hinge[g].v[0]].mass;
        for (int a = 1; a < 4; a++) m_min = std::min(m_min, node[hinge[g].v[a]].mass);
        if (k_bend < 2.0f * m_min) continue;
        for (int j = -1; j < 4; j++) {
            int b = j < 0 ? g : hinge[g].near[j];
            if (b < 0 || (j >= 0 && !hinge[g].by[j])) continue;
            if (j >= 0 && std::abs(hinge[g].by[j]) * k_bend < 2.0f * m_min * std::max(hinge[g].k, 1e-12f)) continue;
            for (int a = 0; a < 4; a++) for (int k = 0; k < 4; k++)
                terms[hinge[g].v[a]][hinge[b].v[k]].push_back({4*g+a, 4*b+k, j});
        }
    }
    using Graph = std::vector<std::set<int>>;
    Graph graph(n);
    for (int i = 0; i < n; i++) for (auto &[j, t] : terms[i]) if (j != i) {
        graph[i].insert(j);
        graph[j].insert(i);
    }
    // A 3x3 block product and subtraction costs 54 operations. Count
    // the neighbour matvecs and both hinge passes in a mesh product.
    const int work = 18*(n+int(near.size()))+64*o.nhinge;
    const size_t room = o.rows*sizeof(SRow)-(6*n+o.rows)*sizeof(float4);
    std::vector<int> order, stage;
    Graph later(n);
    int cost = 0;
    for (;;) {
        // Assign nested-dissection ranks: leaves get highest rank (eliminated first),
        // top separators get rank 0 (eliminated last).
        std::vector<int> nd_rank(n, 0), mark(n, 0), side(n, 0);
        int stamp = 0;
        auto dissect = [&](auto &&self, const std::vector<int> &verts, int level) -> void {
            if (verts.size() <= 16) {
                for (int v : verts) nd_rank[v] = std::max(nd_rank[v], level);
                return;
            }
            const int s_in = ++stamp;
            for (int v : verts) mark[v] = s_in;
            // Split into connected components within verts.
            std::vector<std::vector<int>> comps;
            const int s_seen = ++stamp;
            for (int v : verts) if (mark[v] == s_in) {
                std::vector<int> c{v}; mark[v] = s_seen;
                for (size_t u = 0; u < c.size(); u++)
                    for (int nb : graph[c[u]]) if (mark[nb] == s_in) { mark[nb] = s_seen; c.push_back(nb); }
                comps.push_back(std::move(c));
            }
            if (comps.size() > 1) {
                for (auto &c : comps) self(self, c, level);
                return;
            }
            const auto &C = comps[0];
            // 2-pass BFS peripheral bisection.
            const int s_a = ++stamp;
            for (int v : C) mark[v] = s_a;
            int far = C[0];
            {
                const int s_v = ++stamp;
                std::vector<int> q{C[0]}; side[C[0]] = s_v;
                for (size_t u = 0; u < q.size(); u++)
                    for (int nb : graph[q[u]]) if (mark[nb] == s_a && side[nb] != s_v) { side[nb] = s_v; q.push_back(nb); }
                far = q.back();
            }
            std::vector<int> bfs{far};
            {
                const int s_v = ++stamp;
                side[far] = s_v;
                for (size_t u = 0; u < bfs.size(); u++)
                    for (int nb : graph[bfs[u]]) if (mark[nb] == s_a && side[nb] != s_v) { side[nb] = s_v; bfs.push_back(nb); }
            }
            const size_t mid = bfs.size() / 2;
            const int s_l = ++stamp, s_r = ++stamp;
            for (size_t t = 0; t < bfs.size(); t++) side[bfs[t]] = t < mid ? s_l : s_r;
            std::vector<int> sep1, sep2;
            for (int v : C) {
                if (side[v] == s_l) {
                    for (int nb : graph[v]) if (mark[nb] == s_a && side[nb] == s_r) { sep1.push_back(v); break; }
                } else {
                    for (int nb : graph[v]) if (mark[nb] == s_a && side[nb] == s_l) { sep2.push_back(v); break; }
                }
            }
            const auto &sep = sep1.size() <= sep2.size() ? sep1 : sep2;
            if (sep.empty() || sep.size()*2 >= C.size()) {
                for (int v : C) nd_rank[v] = std::max(nd_rank[v], level);
                return;
            }
            const int s_sep = ++stamp;
            for (int v : sep) { nd_rank[v] = level; side[v] = s_sep; }
            std::vector<int> L, R;
            for (int v : C) {
                if (side[v] == s_l) L.push_back(v);
                else if (side[v] == s_r) R.push_back(v);
            }
            self(self, L, level + 1);
            self(self, R, level + 1);
        };
        std::vector<int> all(n);
        for (int i = 0; i < n; i++) all[i] = i;
        dissect(dissect, all, 0);

        Graph live = graph;
        std::vector<bool> done(n);
        order.clear(); stage.clear(); cost = 0;
        size_t blocks = 0;
        const int budget = 20 * work;
        while (int(order.size()) < n && cost <= budget && blocks*sizeof(M3) <= room) {
            stage.push_back(int(order.size()));
            std::vector<std::pair<int,int>> queue;
            for (int i = 0; i < n; i++) if (!done[i]) {
                bool blocked = false;
                for (int j : live[i]) if (nd_rank[j] > nd_rank[i]) { blocked = true; break; }
                if (!blocked) queue.emplace_back(int(live[i].size()), i);
            }
            std::sort(queue.begin(), queue.end());
            std::vector<bool> skip(n);
            for (auto [d, i] : queue) {
                if (d > 2*queue.front().first+8 || skip[i]) continue;
                later[i] = live[i];
                order.push_back(i);
                done[i] = true;
                for (int j : live[i]) skip[j] = true;
                blocks += 1+d;
                cost += 54*(1+d+d*(d+1)/2);
            }
            for (int k = stage.back(); k < int(order.size()); k++) {
                int i = order[k];
                for (int j : later[i]) {
                    live[j].erase(i);
                    for (int m : later[i]) if (m != j) live[j].insert(m);
                }
            }
        }
        if (int(order.size()) == n && cost <= budget && blocks*sizeof(M3) <= room) break;
        // Bisect the largest remaining component in peripheral BFS order.
        std::vector<int> largest;
        std::vector<bool> seen(n);
        for (int i = 0; i < n; i++) if (!seen[i]) {
            std::vector<int> patch{i}; seen[i] = true;
            for (size_t u = 0; u < patch.size(); u++) for (int j : graph[patch[u]]) if (!seen[j]) {
                patch.push_back(j); seen[j] = true;
            }
            if (patch.size() > largest.size()) largest.swap(patch);
        }
        if (largest.size() < 2) return cudaErrorInvalidValue;
        std::vector<bool> in_l(n); for (int v : largest) in_l[v] = true;
        std::vector<bool> vis(n); std::vector<int> q{largest.back()}; vis[largest.back()] = true;
        for (size_t u = 0; u < q.size(); u++) for (int j : graph[q[u]]) if (in_l[j] && !vis[j]) { vis[j] = true; q.push_back(j); }
        std::vector<bool> side_b(n);
        for (size_t k = 0; k < q.size()/2; k++) side_b[q[k]] = true;
        for (int i : q) if (!side_b[i]) for (auto it = graph[i].begin(); it != graph[i].end();) {
            if (side_b[*it]) { graph[*it].erase(i); it = graph[i].erase(it); }
            else ++it;
        }
    }
    std::vector<int4> nodes, levels;
    std::vector<int3> source;
    std::vector<int2> incoming, product;
    std::vector<NetBlock> blocks;
    std::vector<std::map<int,int>> earlier(n);
    for (int i : order) {
        int start = int(blocks.size());
        auto emit = [&](int j) {
            blocks.push_back({j, start, int(source.size()), int(product.size())});
            auto it = terms[j].find(i);
            if (it != terms[j].end()) source.insert(source.end(), it->second.begin(), it->second.end());
            for (auto [k, b] : earlier[i]) {
                auto u = earlier[j].find(k);
                if (u != earlier[j].end()) product.push_back({u->second, b});
            }
        };
        emit(i);
        for (int j : later[i]) { emit(j); earlier[j][i] = int(blocks.size())-1; }
        nodes.push_back({i, start, int(blocks.size()), int(incoming.size())});
        for (auto [k, b] : earlier[i]) incoming.push_back({k, b});
    }
    nodes.push_back({0,int(blocks.size()),0,int(incoming.size())});
    blocks.push_back({0,0,int(source.size()),int(product.size())});
    stage.push_back(n);
    for (size_t i = 1; i < stage.size(); i++) {
        int a = stage[i-1], b = stage[i];
        levels.push_back({a,b,nodes[a].y,nodes[b].y});
    }
    NetPlan &p = o.net;
    p.levels = int(levels.size());
    p.delay = std::max(4, (cost+work-1)/work + (p.levels > 32 ? p.levels/4 : 0));
    CHECK(put(h, p.stage, levels.data(), levels.size()));
    CHECK(put(h, p.node, nodes.data(), nodes.size()));
    CHECK(put(h, p.incoming, incoming.data(), incoming.size()));
    CHECK(put(h, p.block, blocks.data(), blocks.size()));
    CHECK(put(h, p.source, source.data(), source.size()));
    CHECK(put(h, p.product, product.data(), product.size()));
    return 0;
}
