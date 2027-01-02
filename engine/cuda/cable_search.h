__device__ __noinline__ void cable_search_dev(Shared &s, CableShared &cs, const Cord &C, CableEnv &c, const World &w, const Body *body,
                                              const Params &P, const uint8_t *tri_cmask, const uint8_t *node_cmask, int nn, int nb, int searches, float reach) {
    const int tid = threadIdx.x;
    float quick = 0;
    ONCE { s.fast = 0; c.nraw = 0; c.nold = c.nrow; }
    sync128();
    for (int i = tid; i < nn; i += THREADS) quick = fmaxf(quick, len(cs.v[i]));
    atomicMax(&s.fast, int(quick*1e6f));
    sync128();
    const float ahead = fminf(reach+1.2f*P.dt/searches*s.fast*1e-6f, .006f);
    auto put = [&](const CRow &r) { int k = atomicAdd(&c.nraw, 1); if (k < MAX_CROW) c.raw[k] = r; else atomicOr(&s.overflow,16); };
    for (int q = tid; q < nn*nb; q += THREADS) {
        const int i = q/nb, b = q%nb;
        const BodyMesh &m = w.body[b];
        if (m.root < 0 || body[b].kind == CABLE) continue;
        const Pose &t = s.pose[b];
        V p = inv(t, cs.x[i]);
        if (!(len2(p) < 1e12f)) continue;
        bool seg = C.rest[i] > 0;
        V p1 = seg ? inv(t, cs.x[i+1]) : p;
        if (b && len(p-m.c) > m.r+C.rest[i]+C.bound(i)+ahead) continue;
        if (C.glue[i] < 0 && C.own[i] != b) {
            Touch z[3];
            for (int k = 0, n = touching(w, m.root, p, C.radius[i], ahead, z); k < n; k++) {
                CRow r{}; r.key = unsigned(i)<<24 | NODE_FACE<<22 | b<<8 | k; r.i = i; r.j = -1; r.b = b; r.lb = z[k].q; r.n = rot(t.q, z[k].n);
                put(r);
            }
        }
        if (seg && C.own[i] != b && C.own[i+1] != b && !(C.glue[i] >= 0 && C.glue[i+1] >= 0)) {
            Touch z[2]; float at[2];
            for (int k = 0, n = crossing(w, m.root, p, p1, C.bound(i), ahead, z, at, tri_cmask, node_cmask); k < n; k++) {
                CRow r{}; r.key = unsigned(i)<<24 | SEG_EDGE<<22 | b<<8 | k; r.i = i; r.j = -1; r.b = b; r.s = at[k]; r.lb = z[k].q; r.n = rot(t.q, z[k].n);
                put(r);
            }
        }
    }
    for (int i = tid; i < nn; i += THREADS) if (C.rest[i] > 0) {
        float arc = 0;
        for (int j = i+1; j < nn; j++) {
            const float far = C.bound(i)+C.bound(j)+ahead;
            if (arc >= 0) { arc = C.rest[j-1] > 0 ? arc+C.rest[j-1] : -1; if (arc >= 0 && arc < C.rest[i]+4*C.radius[i]) continue; }
            if (!(C.rest[j] > 0)) continue;
            V r = cs.x[i]-cs.x[j];
            if (len2(r) > sq(far+C.rest[i]+C.rest[j])) continue;
            V d1 = cs.x[i+1]-cs.x[i], d2 = cs.x[j+1]-cs.x[j];
            float a = len2(d1), e = len2(d2), f = dot(d2, r), g = dot(d1, r), b = dot(d1, d2), det = a*e-b*b;
            float x = det > 1e-6f*a*e ? clamp((b*f-g*e)/det, 0, 1) : 0, y = (b*x+f)/e;
            if (y < 0) { y = 0; x = clamp(-g/a, 0, 1); } else if (y > 1) { y = 1; x = clamp((b-g)/a, 0, 1); }
            if ((x >= 1 && C.rest[i+1] > 0) || (y >= 1 && C.rest[j+1] > 0)) continue;
            V n = r+d1*x-d2*y; float l = len(n);
            if (l > far || l < 1e-7f || (C.profile && l > C.at_radius(i,x)+C.at_radius(j,y)+ahead)) continue;
            if ((C.glue[i] >= 0 && C.glue[i+1] == C.glue[i]) ||
                (C.glue[j] >= 0 && C.glue[j+1] == C.glue[j])) continue;
            CRow z{}; z.key = unsigned(i)<<24 | SEG_SEG<<22 | j<<8; z.i = i; z.j = j; z.b = 0; z.s = x; z.t = y; z.n = n/l;
            put(z);
        }
    }
    sync128();
    ONCE if (c.nraw > MAX_CROW) c.nraw = MAX_CROW;
    sync128();
    const int fresh = c.nraw;
    for (int k = tid; k < fresh; k += THREADS) {
        CRow &r = c.raw[k];
        r.radius = C.at_radius(r.i,r.s)+(r.j < 0 ? 0 : C.at_radius(r.j,r.t));
        r.mu = r.j < 0 ? sqrtf(C.mu*body[r.b].mu) : C.mu;
        basis(r.n, r.u, r.w);
        float best = .8f;
        for (int j = 0; j < c.nold; j++) {
            const CRow &o = c.row[j];
            if (o.key>>8 != r.key>>8 || (r.j >= 0 && o.j != r.j)) continue;
            float d = dot(o.n, r.n);
            if (d > best) { best = d; V f = o.u*o.ju+o.w*o.jw; r.jn = o.jn; r.ju = dot(f, r.u); r.jw = dot(f, r.w); }
        }
    }
    sync128();
    for (int k = tid; k < fresh; k += THREADS) {
        int rank = 0;
        for (int j = 0; j < fresh; j++) rank += c.raw[j].key < c.raw[k].key;
        c.row[rank] = c.raw[k];
    }
    sync128();
    ONCE c.nrow = fresh;
    sync128();
}

__device__ __noinline__ void cable_substep_prep_dev(Shared &s, CableShared &cs, const Cord &C, CableEnv &c, const Params &P, int nn, float h) {
    const int tid = threadIdx.x;
    ONCE c.nmixed = 0;
    sync128();
    for (int i = tid; i < nn; i += THREADS) {
        if (C.glue[i] < 0) cs.v[i] = (cs.v[i]+P.gravity*h)*(1/(1+C.drag*h));
        if (C.rest[i] > 0) { V d = cs.x[i+1]-cs.x[i]; float l = len(d); cs.dir[i] = d/fmaxf(l, 1e-9f); cs.err[i] = l-C.rest[i]; }
    }
    for (int k = tid; k < c.nrow; k += THREADS) {
        CRow &r = c.row[k];
        V p = lerp(cs.x[r.i], cs.x[r.s > 0 ? r.i+1 : r.i], r.s), q;
        if (r.j >= 0) q = lerp(cs.x[r.j], cs.x[r.t > 0 ? r.j+1 : r.j], r.t);
        else {
            q = s.pose[r.b]*r.lb;
            r.r = q-s.kin[r.b].x;
        }
        r.sep = dot(p-q, r.n)-r.radius;
    }
    sync128();
}
