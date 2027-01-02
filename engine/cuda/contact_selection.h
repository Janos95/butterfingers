// Which of two equally good ones comes first. Their numbers will not do: those are the order in which threads came by, another in every run.
D bool contact_precedes(const Raw *raw, int i, int j) {
    if (i < 0 || j < 0) return j < i;
    const Raw &x = raw[i], &y = raw[j];
    if (x.pair != y.pair) return x.pair > y.pair;
    const float a[9] = {x.p.x, x.p.y, x.p.z, x.n.x, x.n.y, x.n.z, x.q.x, x.q.y, x.q.z}, b[9] = {y.p.x, y.p.y, y.p.z, y.n.x, y.n.y, y.n.z, y.q.x, y.q.y, y.q.z};
    for (int k = 0; k < 9; k++) if (a[k] != b[k]) return a[k] > b[k];
    return x.keen > y.keen;
}

struct PatchOut { u64 score; int seed, npick, out_off; int pick[9]; };

// Select patches for one pair: one thread for small pairs (<=32, no warp shuffles) or one warp for dense pairs,
// fusing the next patch's seed search into the compaction pass so each patch scans a[] once instead of twice.
template<bool USE_WARP>
D void select_pair(Shared &s, const Raw *raw, const Params &P, int *a, int m, PatchOut *patches) {
    constexpr float COS8[8] = {0.955336511f, 0.466560543f, -0.295520306f, -0.884489357f, -0.955336452f, -0.466560692f, 0.295520395f, 0.884489298f};
    constexpr float SIN8[8] = {0.295520216f, 0.884489238f,  0.955336452f,  0.466560394f, -0.295520246f, -0.884489179f, -0.955336452f, -0.466560513f};
    const int lane = USE_WARP ? (threadIdx.x&(WARP-1)) : 0, step = USE_WARP ? WARP : 1;
    auto min_warp = [&](u64 &bs, int &bi) {
        if constexpr (USE_WARP) {
            for (int o = WARP>>1; o; o >>= 1) {
                const u64 os = __shfl_down_sync(~0u, bs, o);
                const int oi = __shfl_down_sync(~0u, bi, o);
                if (os < bs || (os == bs && contact_precedes(raw, oi, bi))) { bs = os; bi = oi; }
            }
            bs = __shfl_sync(~0u, bs, 0); bi = __shfl_sync(~0u, bi, 0);
        }
    };
    u64 bs = ~0ull; int bi = -1;
    for (int q = lane; q < m; q += step) {
        const int i = a[q];
        const u64 sc = u64(unsigned((raw[i].sep+1)*1e8f))<<32 | raw[i].key;
        if (sc < bs || (sc == bs && contact_precedes(raw, i, bi))) { bs = sc; bi = i; }
    }
    min_warp(bs, bi);
    while (m > 0) {
        const Raw r0 = raw[bi];
        V t, u; basis(r0.n, t, u);
        const bool impact = s.quick[PAIR(r0.pair).a]+s.quick[PAIR(r0.pair).b] > 1;
        const float w_even = 50.f, w_odd = impact ? 10.f : 50.f;
        u64 lf[8]; int lp[8];
        for (int k = 0; k < 8; k++) { lf[k] = 0; lp[k] = -1; }
        u64 nbs = ~0ull; int nbi = -1, nm = 0;
        for (int base = 0; base < m; base += step) {
            const int q = base+lane;
            bool keep = false; int i = -1;
            if (q < m) {
                i = a[q];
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
                    keep = true;
                    const u64 sc = u64(unsigned((r.sep+1)*1e8f))<<32 | r.key;
                    if (sc < nbs || (sc == nbs && contact_precedes(raw, i, nbi))) { nbs = sc; nbi = i; }
                }
            }
            if constexpr (USE_WARP) {
                const unsigned mask = __ballot_sync(~0u, keep);
                if (keep) a[nm+__popc(mask & ((1u<<lane)-1))] = i;
                nm += __popc(mask);
            } else if (keep) a[nm++] = i;
        }
        if constexpr (USE_WARP) for (int k = 0; k < 8; k++) {
            u64 sk = lf[k]; int pk = lp[k];
            for (int o = WARP>>1; o; o >>= 1) {
                const u64 os = __shfl_down_sync(~0u, sk, o);
                const int oi = __shfl_down_sync(~0u, pk, o);
                if (os > sk || (os == sk && contact_precedes(raw, oi, pk))) { sk = os; pk = oi; }
            }
            lp[k] = pk;
        }
        if (!lane) {
            int tmp[9], out[9], npk = 0;
            for (int k = 0; k < 8; k++) tmp[k] = lp[k];
            tmp[8] = bi;
            for (int k = 8; k >= 0; k--) {
                const int i = tmp[k];
                if (i < 0) continue;
                bool dup = false;
                const V pi = raw[i].p;
                for (int j = 0; j < npk; j++) dup |= out[j] == i || len2(raw[out[j]].p-pi) < 1e-8f;
                if (!dup) out[npk++] = i;
            }
            PatchOut &po = patches[atomicAdd(&s.next, 1)];
            po.score = bs; po.seed = bi; po.npick = npk;
            for (int k = 0; k < npk; k++) po.pick[k] = out[k];
        }
        m = nm; bs = nbs; bi = nbi;
        if (m > 0) min_warp(bs, bi);
    }
}

__device__ __noinline__ void choose_contacts(Shared &s, EnvView &e, Raw *raw, Job *work, const Params &P, int nraw) {
    if (nraw <= 0) return;
    const int tid = threadIdx.x;
    // Sort the contacts by pair (in the spare room of `work`), choose patches per pair, then write the rows down with the deepest patch first.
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
            poff[j] = off; pcur[pr] = off;
            off += pcount[pr];
        }
        poff[s.nlive] = off;
    }
    sync128();
    for (int i = tid; i < nraw; i += THREADS) order[atomicAdd(&pcur[raw[i].pair], 1)] = i;
    sync128();
    const int np = s.nlive;
    for (int j = tid; j < np; j += THREADS) {
        const int m = poff[j+1]-poff[j];
        if (m <= 32) select_pair<false>(s, raw, P, order+poff[j], m, patches);
    }
    sync128();
    for (int j = tid>>WARP_SHIFT; j < np; j += WARPS) {
        const int m = poff[j+1]-poff[j];
        if (m > 32) select_pair<true>(s, raw, P, order+poff[j], m, patches);
    }
    sync128();
    const int npatches = s.next;
    int *pidx = (int *)(patches+npatches);
    auto write_row = [&](int idx, const Raw &r) {
        Row &x = s.row[idx];
        x = {};
        x.a = uint8_t(PAIR(r.pair).a); x.b = uint8_t(PAIR(r.pair).b); x.n = r.n;
        x.mu = PAIR(r.pair).mu;
        e.meta[idx] = {inv(s.pose[x.a], r.p), inv(s.pose[x.b], r.q), r.pair, r.keen, r.key, 0.f, r.radius};
    };
    ONCE {
        for (int i = 0; i < npatches; i++) pidx[i] = i;
        auto before = [&](int xi, int yi) {
            const PatchOut &x = patches[xi], &y = patches[yi];
            return x.score < y.score || (x.score == y.score && contact_precedes(raw, x.seed, y.seed));
        };
        for (int gap = npatches>>1; gap > 0; gap >>= 1) {
            for (int i = gap; i < npatches; i++) {
                const int tmp = pidx[i]; int j = i;
                for (; j >= gap && before(tmp, pidx[j-gap]); j -= gap) pidx[j] = pidx[j-gap];
                pidx[j] = tmp;
            }
        }
        int total = s.nrow;
        for (int pi = 0; pi < npatches; pi++) { PatchOut &po = patches[pidx[pi]]; po.out_off = total; total += po.npick; }
        if (total <= s.max_row) { s.nrow = total; s.any = true; }
        else {
            s.any = false;
            for (int pi = 0; pi < npatches; pi++) {
                const PatchOut &po = patches[pidx[pi]];
                for (int k = 0; k < po.npick; k++) {
                    const Raw &r = raw[po.pick[k]];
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
                    write_row(idx, r);
                }
            }
        }
    }
    sync128();
    if (s.any) {
        for (int pi = tid; pi < npatches; pi += THREADS) {
            const PatchOut &po = patches[pidx[pi]];
            for (int k = 0; k < po.npick; k++) write_row(po.out_off+k, raw[po.pick[k]]);
        }
        sync128();
    }
}
