// Symbolic block Cholesky of the mesh operator. Eliminate independent
// low-degree nodes together so a long strip has logarithmic depth.
// If fill costs more than two long CG solves, bisect along the graph
// and factor the resulting principal blocks. Only the preconditioner
// drops those edges. The matrix-vector product keeps every coupling.
int plan_net(SoftHost &h, const SHinge *hinge, const std::vector<int> &around,
             const std::vector<SNear> &near, const std::vector<int> &slice) {
    Soft &o = h.o;
    const int n = o.n;
    std::vector<std::map<int, std::vector<int3>>> terms(n);
    for (int i = 0; i < n; i++)
        for (int u = around[i]; u < around[i+1]; u++) {
            int pos = 96*(slice[i/32]+u-around[i])+i%32;
            terms[i][near[u].node].push_back({-1-pos, 0, 0});
        }
    for (int g = 0; g < o.nhinge; g++) for (int j = -1; j < 4; j++) {
        int b = j < 0 ? g : hinge[g].near[j];
        if (b < 0 || (j >= 0 && !hinge[g].by[j])) continue;
        for (int a = 0; a < 4; a++) for (int k = 0; k < 4; k++)
            terms[hinge[g].v[a]][hinge[b].v[k]].push_back({4*g+a, 4*b+k, j});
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
        Graph live = graph;
        std::vector<bool> done(n);
        order.clear(); stage.clear(); cost = 0;
        size_t blocks = 0;
        while (int(order.size()) < n && cost <= 160*work && blocks*sizeof(M3) <= room) {
            stage.push_back(int(order.size()));
            std::vector<std::pair<int,int>> queue;
            for (int i = 0; i < n; i++) if (!done[i]) queue.emplace_back(live[i].size(), i);
            std::sort(queue.begin(), queue.end());
            std::vector<bool> skip(n);
            for (auto [d, i] : queue) {
                // Independent interior nodes are worth grouping. Defer wide
                // separators until the cheaper neighbours have gone.
                if (d > 2*queue.front().first+10 || skip[i]) continue;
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
        if (int(order.size()) == n && cost <= 160*work && blocks*sizeof(M3) <= room) break;
        // Bisect the largest remaining component in breadth-first order.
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
        std::vector<bool> side(n);
        for (size_t k = 0; k < largest.size()/2; k++) side[largest[k]] = true;
        for (int i : largest) if (!side[i]) for (auto it = graph[i].begin(); it != graph[i].end();) {
            if (side[*it]) { graph[*it].erase(i); it = graph[i].erase(it); }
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
    p.delay = std::max((cost+work-1)/work, 4*p.levels);
    CHECK(put(h, p.stage, levels.data(), levels.size()));
    CHECK(put(h, p.node, nodes.data(), nodes.size()));
    CHECK(put(h, p.incoming, incoming.data(), incoming.size()));
    CHECK(put(h, p.block, blocks.data(), blocks.size()));
    CHECK(put(h, p.source, source.data(), source.size()));
    CHECK(put(h, p.product, product.data(), product.size()));
    return 0;
}
