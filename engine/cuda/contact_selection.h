// Which of two equally good ones comes first. Their numbers will not do: those are the order in which threads came by, another in every run.
D bool contact_precedes(const Raw *raw, int i, int j) {
    if (i < 0 || j < 0) return j < i;
    const Raw &x = raw[i], &y = raw[j];
    if (x.pair != y.pair) return x.pair > y.pair;
    const float a[9] = {x.p.x, x.p.y, x.p.z, x.n.x, x.n.y, x.n.z, x.q.x, x.q.y, x.q.z}, b[9] = {y.p.x, y.p.y, y.p.z, y.n.x, y.n.y, y.n.z, y.q.x, y.q.y, y.q.z};
    for (int k = 0; k < 9; k++) if (a[k] != b[k]) return a[k] > b[k];
    return x.keen > y.keen;
}

struct PatchOut { u64 score; int seed; int pick[9]; };

__device__ __noinline__ void choose_contacts(Shared &s, EnvView &e, Raw *raw, Job *work, const Params &P, int nraw) {
    if (nraw <= 0) return;
    constexpr float COS8[8] = {0.955336511f, 0.466560543f, -0.295520306f, -0.884489357f, -0.955336452f, -0.466560692f, 0.295520395f, 0.884489298f};
    constexpr float SIN8[8] = {0.295520216f, 0.884489238f,  0.955336452f,  0.466560394f, -0.295520246f, -0.884489179f, -0.955336452f, -0.466560513f};
    const int tid = threadIdx.x;
    // Sort the contacts by pair (in the spare room of `work`), let one thread choose for each pair, then write the rows down with the deepest patch first.
    int *pcount = (int *)work;
    int *poff = pcount+MANY_PAIR;
    int *pcur = poff+MANY_PAIR+1;
    int *plist = pcur+MANY_PAIR;
    int *order = plist+MANY_PAIR;
    PatchOut *patches = (PatchOut *)(work+((4*MANY_PAIR+1+s.max_raw+1)/2));

    for (int p = tid; p < P.npair; p += THREADS) pcount[p] = 0;
    ONCE { s.nlive = 0; s.next = 0; }
    sync128();
    for (int i = tid; i < nraw; i += THREADS) {
        const int pr = raw[i].pair;
        if (atomicAdd(&pcount[pr], 1) == 0) plist[atomicAdd(&s.nlive, 1)] = pr;
    }
    sync128();
    ONCE {
        int off = 0;
        for (int j = 0; j < s.nlive; j++) {
            const int pr = plist[j];
            poff[j] = off;
            pcur[pr] = off;
            off += pcount[pr];
        }
        poff[s.nlive] = off;
    }
    sync128();
    for (int i = tid; i < nraw; i += THREADS) {
        const int pr = raw[i].pair;
        order[atomicAdd(&pcur[pr], 1)] = i;
    }
    sync128();
    const int np = s.nlive;
    for (int j = tid; j < np; j += THREADS) {
        int *a = order+poff[j];
        int m = poff[j+1]-poff[j];
        while (m > 0) {
            u64 bs = ~0ull; int bi = -1;
            for (int q = 0; q < m; q++) {
                const int i = a[q];
                const u64 sc = u64(unsigned((raw[i].sep+1)*1e8f))<<32 | raw[i].key;
                if (sc < bs || (sc == bs && contact_precedes(raw, i, bi))) { bs = sc; bi = i; }
            }
            const Raw r0 = raw[bi];
            V t, u; basis(r0.n, t, u);
            const bool impact = s.quick[PAIR(r0.pair).a]+s.quick[PAIR(r0.pair).b] > 1;
            const float w_even = 50.f, w_odd = impact ? 10.f : 50.f;
            u64 lf[8]; int lp[8];
            for (int k = 0; k < 8; k++) { lf[k] = 0; lp[k] = -1; }
            int nm = 0;
            for (int q = 0; q < m; q++) {
                const int i = a[q];
                const Raw r = raw[i];
                const bool mem = dot(r.n, r0.n) > .966f && ((r.sep < 1e-5f) == (r0.sep < 1e-5f));
                if (mem) {
                    const V d = r.p-r0.p;
                    const float dt = dot(d, t), du = dot(d, u), ds = r.sep-r0.sep;
                    for (int k = 0; k < 8; k++) {
                        const float x = dt*COS8[k]+du*SIN8[k]-((k&1) ? w_odd : w_even)*ds;
                        const u64 sc = u64(unsigned((x+10)*1e8f))<<32 | r.key;
                        if (sc > lf[k] || (sc == lf[k] && contact_precedes(raw, i, lp[k]))) { lf[k] = sc; lp[k] = i; }
                    }
                } else if (i != bi) {
                    a[nm++] = i;
                }
            }
            m = nm;
            const int out_i = atomicAdd(&s.next, 1);
            PatchOut &po = patches[out_i];
            po.score = bs; po.seed = bi;
            for (int k = 0; k < 8; k++) po.pick[k] = lp[k];
            po.pick[8] = bi;
        }
    }
    sync128();
    ONCE {
        const int npatches = s.next;
        auto before = [&](const PatchOut &x, const PatchOut &y) {
            return x.score < y.score || (x.score == y.score && contact_precedes(raw, x.seed, y.seed));
        };
        for (int gap = npatches>>1; gap > 0; gap >>= 1) {
            for (int i = gap; i < npatches; i++) {
                const PatchOut tmp = patches[i];
                int j = i;
                for (; j >= gap && before(tmp, patches[j-gap]); j -= gap) patches[j] = patches[j-gap];
                patches[j] = tmp;
            }
        }
        for (int pi = 0; pi < npatches; pi++) {
            int *pick = patches[pi].pick;
            for (int k = 8; k >= 0; k--) {
                const int i = pick[k];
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
    }
    sync128();
}
