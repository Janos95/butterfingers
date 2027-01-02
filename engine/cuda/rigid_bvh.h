namespace {
// Internal-linkage BVH helpers: zero cross-TU ABI spills for narrow_vertices / narrow_edges.
D bool near_surface(const World &w, int root, V p, float r) {
    const float r2 = r*r;
    int stack[STACK], n = 0;
    stack[n++] = root;
    while (n) {
        const Node &k = w.node[stack[--n]];
        for (int i = 0; i < 4; i++) if (k.count[i] >= 0 && outside(k, i, p) < r2) {
            if (k.count[i]) {
                for (int f = k.child[i], e = f+k.count[i]; f < e; f++) {
                    const Tri &t = w.tri[f];
                    const V up = cross(t.e1, t.e2);
                    const float d = dot(up, p-t.a);
                    if (d*d >= r2*len2(up)) continue;
                    int z;
                    if (len2(p-corner(t, p, z)) < r2) return true;
                }
            } else if (n < STACK) stack[n++] = k.child[i];
        }
    }
    return false;
}

D float bvh_dist(const World &w, int root, V p, float max_r) {
    float best = max_r*max_r, sdist[STACK];
    int stack[STACK], top = 0;
    stack[top] = root; sdist[top++] = 0.f;
    while (top) {
        if (sdist[--top] >= best) continue;
        const Node &k = w.node[stack[top]];
        float dist[4]; int order[4], m = 0;
        for (int i = 0; i < 4; i++) {
            if (k.count[i] < 0) continue;
            float d = outside(k, i, p);
            if (d >= best) continue;
            int j = m++;
            for (; j > 0 && dist[j-1] < d; j--) { dist[j] = dist[j-1]; order[j] = order[j-1]; }
            dist[j] = d; order[j] = i;
        }
        for (int j = m-1; j >= 0; j--) if (int c = k.count[order[j]]) for (int f = k.child[order[j]], e = f+c; f < e; f++) {
            const Tri &t = w.tri[f];
            const V up = cross(t.e1, t.e2);
            const float d = dot(up, p-t.a);
            if (d*d >= best*len2(up)) continue;
            int z;
            best = fminf(best, len2(p-corner(t, p, z)));
        }
        for (int j = 0; j < m; j++) if (!k.count[order[j]] && dist[j] < best && top < STACK) { stack[top] = k.child[order[j]]; sdist[top++] = dist[j]; }
    }
    return sqrtf(best);
}

__device__ __noinline__ bool inside_mesh(const World &w, int root, V p) {
    return winding(w, root, p, v3(.2672612f, .5345225f, .8017837f)) > 0 && winding(w, root, p, v3(.7715167f, .1543033f, .6172134f)) > 0;
}

__device__ __noinline__ bool segment_cuts_mesh(const World &w, int root, V p, V q) {
    const V lo = vmin(p, q), hi = vmax(p, q), mid = (p+q)*.5f, half = (q-p)*.5f, f = vabs(half)+v3(1e-7f);
    int stack[STACK], top = 0;
    stack[top++] = root;
    while (top) {
        const Node &k = w.node[stack[--top]];
        for (int g = 0; g < 4; g++) {
            if (k.count[g] < 0 || k.lo[0][g] > hi.x || k.hi[0][g] < lo.x || k.lo[1][g] > hi.y || k.hi[1][g] < lo.y || k.lo[2][g] > hi.z || k.hi[2][g] < lo.z) continue;
            const V c = v3(k.lo[0][g]+k.hi[0][g], k.lo[1][g]+k.hi[1][g], k.lo[2][g]+k.hi[2][g])*.5f-mid,
                    e = v3(k.hi[0][g]-k.lo[0][g], k.hi[1][g]-k.lo[1][g], k.hi[2][g]-k.lo[2][g])*.5f+v3(1e-6f), x = vabs(cross(c, half));
            if (x.x > e.y*f.z+e.z*f.y || x.y > e.x*f.z+e.z*f.x || x.z > e.x*f.y+e.y*f.x) continue;
            if (!k.count[g]) { if (top < STACK) stack[top++] = k.child[g]; continue; }
            for (int i = k.child[g], z = i+k.count[g]; i < z; i++) {
                const Tri &t = w.tri[i];
                const V up = cross(t.e1, t.e2);
                const float a = dot(up, p-t.a), b = dot(up, q-t.a);
                if (a*b > 0 || a == b) continue;
                const V at = p+(q-p)*(a/(a-b))-t.a;
                const float u = dot(cross(at, t.e2), up), v = dot(cross(t.e1, at), up), l = len2(up);
                if (u >= -1e-3f*l && v >= -1e-3f*l && u+v <= 1.001f*l) return true;
            }
        }
    }
    return false;
}

__device__ __noinline__ bool find_facing_surface(const World &w, int root, V p, V na, float r, V &q, V &n, float &sep, float lean = -.05f, float deepest = DEPTH, bool *rim = nullptr) {
    int stack[STACK], top = 0, tri = -1, region = 0;
    // Keep child lower bounds on the stack so nodes pushed before best shrinks are skipped on pop.
    float best = r*r, sdist[STACK];
    int winner = 0;
    stack[top] = root; sdist[top++] = 0.f;
    while (top) {
        if (sdist[--top] >= best) continue;
        const Node &k = w.node[stack[top]];
        float dist[4]; int order[4], m = 0;
        for (int i = 0; i < 4; i++) {
            if (k.count[i] < 0) continue;
            float d = outside(k, i, p);
            if (d >= best) continue;
            int j = m++;
            for (; j > 0 && dist[j-1] < d; j--) { dist[j] = dist[j-1]; order[j] = order[j-1]; }
            dist[j] = d; order[j] = i;
        }
        for (int j = m-1; j >= 0; j--) if (int c = k.count[order[j]]) for (int f = k.child[order[j]], e = f+c; f < e; f++) {
            const Tri &t = w.tri[f];
            const V g = cross(t.e1, t.e2);
            const float s = dot(g, na);
            if (lean < 0.f && s > 0.f) continue;
            const float gl2 = len2(g);
            if (s*fabsf(s) > lean*fabsf(lean)*gl2) continue;
            // Any point on the triangle is at least |dot(g, p-t.a)| / |g| from p.
            const float pd = dot(g, p-t.a);
            if (pd*pd > best*gl2) continue;
            int z; V x = corner(t, p, z);
            float d = len2(p-x);
            if (d < best || (d == best && t.id < winner)) { best = d; tri = f; winner = t.id; region = z; q = x; }
        }
        for (int j = 0; j < m; j++) if (!k.count[order[j]] && dist[j] < best && top < STACK) { stack[top] = k.child[order[j]]; sdist[top++] = dist[j]; }
    }
    if (tri < 0) { sep = 1e9f; return false; }
    const Tri &t = w.tri[tri];
    const Feature &f = w.feat[tri];
    V g = unit(cross(t.e1, t.e2)), pseudo = g;
    if (region >= 4) { int e = f.e[region-4]; const Edge &x = w.edge[e < 0 ? ~e : e]; pseudo = unit(x.n0+x.n1); }
    else if (region) pseudo = w.vert[f.v[region-1]].n;
    V d = p-q;
    float side = dot(d, pseudo), l = sqrtf(best);
    if (rim) *rim = region;
    if (region == 0) { n = g; sep = dot(d, g); }
    else if (l < 2e-5f) { n = pseudo; sep = side; }
    else { n = side < 0 ? -d/l : d/l; sep = side < 0 ? -l : l; }
    return sep > -deepest && dot(n, na) < -.05f;
}

// Least way out of a solid from an interior point p, skipping faces buried inside overlapping boxes.
__device__ __noinline__ bool nearest_exit(const World &w, int root, V p, float r, V &y0, V &n0, float &near0) {
    if (r <= 0.f) return false;
    int stack[STACK], top = 0, tri = -1, region = 0, winner = 0;
    float best = r*r, sdist[STACK];
    V best_g = v3(0);
    stack[top] = root; sdist[top++] = 0.f;
    while (top) {
        if (sdist[--top] >= best) continue;
        const Node &k = w.node[stack[top]];
        float dist[4]; int order[4], m = 0;
        for (int i = 0; i < 4; i++) {
            if (k.count[i] < 0) continue;
            float d = outside(k, i, p);
            if (d >= best) continue;
            int j = m++;
            for (; j > 0 && dist[j-1] < d; j--) { dist[j] = dist[j-1]; order[j] = order[j-1]; }
            dist[j] = d; order[j] = i;
        }
        for (int j = m-1; j >= 0; j--) if (int c = k.count[order[j]]) for (int f = k.child[order[j]], e = f+c; f < e; f++) {
            const Tri &t = w.tri[f];
            V g = cross(t.e1, t.e2);
            const float gl2 = len2(g);
            if (gl2 < 1e-24f) continue;
            // Skip triangles whose plane is farther than best or facing away beyond 1e-5 m.
            const float pd = dot(g, p-t.a);
            if (pd*pd > best*gl2 || (pd > 0.f && pd*pd > 1e-10f*gl2)) continue;
            int z; V x = corner(t, p, z);
            const float d = len2(p-x);
            if (d > best || (d == best && (tri < 0 || t.id >= winner))) continue;
            g = g*rsqrtf(gl2);
            if (dot(p-x, g) > 1e-5f) continue;
            const V to_c = t.a+(t.e1+t.e2)*(1.f/3.f)-x;
            const float tl = len2(to_c);
            const V probe = x+(tl > 1e-10f ? to_c*(1e-5f*rsqrtf(tl)) : to_c*.5f)+g*3e-5f;
            if (inside_mesh(w, root, probe)) continue;
            best = d; tri = f; winner = t.id; region = z; y0 = x; best_g = g;
        }
        for (int j = 0; j < m; j++) if (!k.count[order[j]] && dist[j] < best && top < STACK) { stack[top] = k.child[order[j]]; sdist[top++] = dist[j]; }
    }
    if (tri < 0) return false;
    const float l = sqrtf(best);
    if (region == 0) { n0 = best_g; near0 = dot(p-y0, best_g); }
    else if (l < 2e-5f) { n0 = best_g; near0 = -l; }
    else { n0 = (y0-p)*(1.f/l); near0 = -l; }
    return true;
}

__device__ __noinline__ bool find_entry_face(const World &w, int root, V p, V q, V v, V &n, float &sep) {
    int stack[STACK], top = 0;
    float last = -1;
    stack[top++] = root;
    while (top) {
        const Node &k = w.node[stack[--top]];
        for (int g = 0; g < 4; g++) if (k.count[g] >= 0 && outside(k, g, q) < 1e-12f) {
            if (!k.count[g]) { if (top < STACK) stack[top++] = k.child[g]; continue; }
            for (int f = k.child[g], e = f+k.count[g]; f < e; f++) {
                const Tri &t = w.tri[f];
                int z; if (len2(q-corner(t, q, z)) > 1e-12f) continue;
                const V up = unit(cross(t.e1, t.e2));
                const float a = dot(p-q, up), fall = -dot(v, up), when = fall > 1e-6f ? a/fall : 1e6f*(1+a);
                if (a > 0 && when > last) { last = when; n = up; sep = a; }
            }
        }
    }
    return last >= 0;
}
}

__device__ bool inside(const World &w, int root, V p) { return inside_mesh(w, root, p); }
