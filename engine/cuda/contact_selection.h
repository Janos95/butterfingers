// Which of two equally good ones comes first. Their numbers will not do: those are the order in which threads came by, another in every run.
D bool contact_precedes(const Raw *raw, int i, int j) {
    if (i < 0 || j < 0) return j < i;
    const Raw &x = raw[i], &y = raw[j];
    if (x.pair != y.pair) return x.pair > y.pair;
    const float a[9] = {x.p.x, x.p.y, x.p.z, x.n.x, x.n.y, x.n.z, x.q.x, x.q.y, x.q.z}, b[9] = {y.p.x, y.p.y, y.p.z, y.n.x, y.n.y, y.n.z, y.q.x, y.q.y, y.q.z};
    for (int k = 0; k < 9; k++) if (a[k] != b[k]) return a[k] > b[k];
    return x.keen > y.keen;
}

__device__ __noinline__ void choose_contacts(Shared &s, EnvView &e, Raw *raw, Job *work, const Params &P, int nraw) {
    constexpr float COS8[8] = {0.955336511f, 0.466560543f, -0.295520306f, -0.884489357f, -0.955336452f, -0.466560692f, 0.295520395f, 0.884489298f};
    constexpr float SIN8[8] = {0.295520216f, 0.884489238f,  0.955336452f,  0.466560394f, -0.295520246f, -0.884489179f, -0.955336452f, -0.466560513f};
    const int tid = threadIdx.x, lane = tid&31, warp = tid>>5;
    int *act0 = (int *)work, *act1 = act0+s.max_raw;
    int nact = nraw;
    bool first = true;
    auto &red = s.u.red;
    while (nact > 0) {
        u64 bs = ~0ull; int bi = -1;
        for (int pos = tid; pos < nact; pos += THREADS) {
            int i = first ? pos : act0[pos];
            u64 sc = u64(unsigned((raw[i].sep+1)*1e8f))<<32 | raw[i].key;
            if (sc < bs || (sc == bs && contact_precedes(raw, i, bi))) { bs = sc; bi = i; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            u64 os = __shfl_down_sync(0xffffffff, bs, o);
            int oi = __shfl_down_sync(0xffffffff, bi, o);
            if (os < bs || (os == bs && contact_precedes(raw, oi, bi))) { bs = os; bi = oi; }
        }
        if (lane == 0) { red.wfar[warp][0] = bs; red.wpick[warp][0] = bi; }
        sync128();
        ONCE {
            u64 gs = ~0ull; int gi = -1;
            for (int w = 0; w < THREADS/32; w++) {
                u64 os = red.wfar[w][0]; int oi = red.wpick[w][0];
                if (os < gs || (os == gs && contact_precedes(raw, oi, gi))) { gs = os; gi = oi; }
            }
            s.seedi = gi; s.next = 0;
        }
        sync128();
        const int seedi = s.seedi;
        if (seedi < 0) break;
        const Raw r0 = raw[seedi];
        V t, u; basis(r0.n, t, u);
        const bool impact = s.quick[PAIR(r0.pair).a]+s.quick[PAIR(r0.pair).b] > 1;
        const float w_even = 50.f, w_odd = impact ? 10.f : 50.f;
        u64 lf[8]; int lp[8];
        for (int k = 0; k < 8; k++) { lf[k] = 0; lp[k] = -1; }
        const int lim = (nact+31)&~31;
        for (int pos = tid; pos < lim; pos += THREADS) {
            bool keep = false; int i = -1;
            if (pos < nact) {
                i = first ? pos : act0[pos];
                const Raw r = raw[i];
                const bool mem = r.pair == r0.pair && dot(r.n, r0.n) > .966f && ((r.sep < 1e-5f) == (r0.sep < 1e-5f));
                if (mem) {
                    V d = r.p-r0.p;
                    float dt = dot(d, t), du = dot(d, u), ds = r.sep-r0.sep;
                    for (int k = 0; k < 8; k++) {
                        float x = dt*COS8[k]+du*SIN8[k]-((k&1) ? w_odd : w_even)*ds;
                        u64 sc = u64(unsigned((x+10)*1e8f))<<32 | r.key;
                        if (sc > lf[k] || (sc == lf[k] && contact_precedes(raw, i, lp[k]))) { lf[k] = sc; lp[k] = i; }
                    }
                } else if (i != seedi) {
                    keep = true;
                }
            }
            unsigned mask = __ballot_sync(0xffffffff, keep);
            int base = 0;
            if (lane == 0 && mask) base = atomicAdd(&s.next, __popc(mask));
            base = __shfl_sync(0xffffffff, base, 0);
            if (keep) act1[base+__popc(mask & ((1u<<lane)-1))] = i;
        }
        for (int k = 0; k < 8; k++) {
            u64 f = lf[k]; int p = lp[k];
            for (int o = 16; o > 0; o >>= 1) {
                u64 of = __shfl_down_sync(0xffffffff, f, o);
                int op = __shfl_down_sync(0xffffffff, p, o);
                if (of > f || (of == f && contact_precedes(raw, op, p))) { f = of; p = op; }
            }
            if (lane == 0) { red.wfar[warp][k] = f; red.wpick[warp][k] = p; }
        }
        sync128();
        ONCE {
            int pick[9];
            for (int k = 0; k < 8; k++) {
                u64 bf = 0; int bp = -1;
                for (int w = 0; w < THREADS/32; w++) {
                    u64 of = red.wfar[w][k]; int op = red.wpick[w][k];
                    if (of > bf || (of == bf && contact_precedes(raw, op, bp))) { bf = of; bp = op; }
                }
                pick[k] = bp;
            }
            pick[8] = seedi;
            for (int k = 8; k >= 0; k--) {
                int i = pick[k];
                if (i < 0) continue;
                bool dup = false;
                for (int j = k+1; j < 9; j++) dup |= pick[j] >= 0 && (pick[j] == i || len2(raw[pick[j]].p-raw[i].p) < 1e-8f);
                if (dup) { pick[k] = -1; continue; }
                const Raw &r = raw[i];
                int idx = s.nrow;
                if (idx < s.max_row) s.nrow++;
                else {
                    float wide = r.sep+1e-6f; idx = -1;
                    for (int j = 0; j < s.max_row; j++) {
                        const float gap = dot(s.row[j].n, s.pose[s.row[j].a]*e.meta[j].la-s.pose[s.row[j].b]*e.meta[j].lb);
                        if (gap > wide) { wide = gap; idx = j; }
                    }
                    const int a = idx < 0 ? PAIR(r.pair).a : s.row[idx].a, b = idx < 0 ? PAIR(r.pair).b : s.row[idx].b;
                    if (wide < 2e-5f+1.2f*P.dt/P.searches*(s.quick[a]+s.quick[b])) s.overflow |= 4;
                    if (idx < 0) continue;
                    e.turn[idx] = v3(0);
                }
                Row &x = s.row[idx];
                x = {};
                x.a = uint8_t(PAIR(r.pair).a); x.b = uint8_t(PAIR(r.pair).b); x.n = r.n;
                x.mu = PAIR(r.pair).mu;
                e.meta[idx] = {inv(s.pose[x.a], r.p), inv(s.pose[x.b], r.q), r.pair, r.keen, r.key, 0.f, r.radius};
            }
        }
        sync128();
        nact = s.next;
        int *tmp = act0; act0 = act1; act1 = tmp;
        first = false;
    }
}
