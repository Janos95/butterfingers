// Each substep solves for all velocities together. Rigid contacts impose a unilateral
// normal impulse and a Coulomb ellipsoid. Hold its radius fixed during each line search.
// A Newton step factors the sparse matrix in blocks of up to six coordinates.
// See Todorov (2014), Convex and analytically-invertible dynamics, and Macklin
// et al. (2019), Non-smooth Newton methods.
constexpr float MISS = 1e-3f, SOFT_MISS = .1f;           // R as a share of how fast the contact gives way: at the end, and to begin with where a step has changed which contacts push or slip. A function so steep has sharp bends, and
                                                         // Newton's method crawls along them; from the soft one the pushes are nearly known
constexpr float EVEN = 1e-5f;             // m/s: so near are all velocities to those of the lowest point, and so near do the contacts keep their law, when it ends. What still pushes a thing then is not lost: the next solution begins with it
constexpr float LEAST_MISS = 1e-5f;                      // and R where the pushes come nearer too slowly: a screw turned against its seat has its pitch as a lever and pushes a thousand times harder than the hand turns; in steps of MISS
                                                         // that took some hundred solutions. Below this, 24 bits no longer tell what is left of the free motions
// Linear contact rows and angular clamps have different conditioning.
// At smaller regularization many redundant points on one patch erase the
// mass pivots in float. Accepted impulses still iterate to the same law.
constexpr float CONTACT_MISS = .01f;
constexpr int NEWTON = 40;
constexpr int DISK_STEPS = 48;    // reserve for balancing a changed friction disk at the iteration limit
constexpr float DISK_ERROR = .001f;  // m/s, a tenth of the per-body failure threshold

// After a search: which contacts belong together, in which order the things are eliminated, and what goes where. By thread 0 but for the clearing.
__device__ __noinline__ void whole_build(Shared &s, const Body *body, const EnvView &e, const Params &P, int nb, bool fresh, bool searched, bool tied) {
    Whole &W = *s.whole;
    const WholeExtTable &ext = *s.ext;
    // Between searches (and across ticks once prev_valid >= 2, never across a fresh reset),
    // the same rigid rows, tied chains, seated clamps and mechanism edges yield the same elimination graph.
    const bool cacheable = (!fresh || *e.prev_valid >= 2) && !s.ctx.soft && !s.ctx.cord && W.n > 0 && !ext.nextra && ext.nedge == W.ext_nedge;
    if (cacheable && !searched && !s.mechanisms && !P.seated && W.nmine == s.nrow) return;
    const int tid = threadIdx.x;
    if (fresh) {
        for (int i = tid; i < P.npair; i += THREADS) W.wind[0][i] = W.wind[1][i] = 0;
        ONCE W.like[0] = W.like[1] = false;
        sync128();
    } else if (searched) for (int f = 0; f < 2; f++) {                   // the changes go with their contacts
        for (int i = tid; i < s.nrow; i += THREADS) { const int o = W.was[i]; W.other[0][i] = o < 0 ? v3(0) : W.dj[f][o]; W.other[1][i] = o < 0 ? v3(0) : W.dt[f][o]; }
        sync128();
        for (int i = tid; i < s.nrow; i += THREADS) { W.dj[f][i] = W.other[0][i]; W.dt[f][i] = W.other[1][i]; }
        sync128();
    }
    auto pack_once = [&](bool ok) {
        int from = 0;
        for (int k = 0; k < W.nspan; k++) { W.span[k].from = from; from += W.span[k].n; W.span[k].n = 0; }
        for (int i = 0; ok && i < s.nrow; i++) {
            const int k = W.slot[e.meta[i].pair]; Span &z = W.span[k];
            const int c = z.from+z.n++; W.mine[c] = short(i); W.home[c] = short(k);
        }
        W.nmine = from; W.nseg = 0;
        for (int k = 0; k < W.nspan; k++) {              // segments break at span starts and multiples of 32
            W.span[k].seg = short(W.nseg);
            if (!W.span[k].n) continue;
            const int a = W.span[k].from, b = a+W.span[k].n-1;
            W.seg[W.nseg++] = short(a);
            for (int q = (a>>5)+1, qe = b>>5; q <= qe; q++) W.seg[W.nseg++] = short(q<<5);
        }
        W.seg[W.nseg] = short(W.nmine);
        for (int k = W.nspan; k <= W.nelem; k++) W.span[k].seg = short(W.nseg);
    };
    auto fill_sum_of = [&]() {
        for (int c = tid; c < W.nmine; c += THREADS) {
            const Span &z = W.span[W.home[c]];
            W.sum_of[c] = short(z.seg+((c>>5)-(z.from>>5)));
        }
    };
    if (cacheable) {
        const bool recount = searched || W.nmine != s.nrow;
        if (recount) for (int k = tid; k < W.nspan; k += THREADS) W.span[k].n = 0;
        ONCE s.more = false;
        sync128();
        bool miss = false;
        if (s.mechanisms) for (int k = tid; k < ext.nedge; k += THREADS)
            if (ext.edge[k].a != W.ext_edge[k].a || ext.edge[k].b != W.ext_edge[k].b) miss = true;
        if (recount) for (int i = tid; i < s.nrow; i += THREADS) {
            const short at = W.slot[e.meta[i].pair];
            if (at < 0) miss = true; else atomicAdd(&W.span[at].n, 1);
        }
        if (miss) s.more = true;
        sync128();
        if (!s.more) {
            if (P.seated) {
                ONCE {
                    int nc_chk = 0;
                    for (int k = 0; k < P.npair && !s.more; ++k) {
                        const Pair q = PAIR(k); int i, j;
                        const bool cl = clamps(q, body, i, j);
                        if (!cl) {
                            if (W.slot[k] < 0 || !W.span[W.slot[k]].n || !drives(q, body, i, j)) continue;
                        } else if (W.slot[k] < 0 || !W.span[W.slot[k]].n) {
                            if (!body[j].prevailing) { if (W.slot[k] >= 0) s.more = true; continue; }
                            const Pose B = thread_pose(s.pose[j], body[j], s.pose[i].p);
                            const Pose A = facing(thread_pose(s.pose[i], body[i], s.pose[j].p), B, body[i]);
                            if (drag(body[j], body[i], {inv(B, A.p), conj(B.q)*A.q}, 1.f) <= 0) { if (W.slot[k] >= 0) s.more = true; continue; }
                            if (W.slot[k] < 0) { s.more = true; break; }
                        }
                        if (nc_chk >= W.nclamp || W.clamp[nc_chk].pair != short(k) || W.clamp[nc_chk].elem != W.slot[k]) { s.more = true; break; }
                        nc_chk++;
                    }
                    if (nc_chk != W.nclamp) s.more = true;
                    if (recount) for (int k = 0; k < W.nspan && !s.more; k++) if (!W.span[k].n) {
                        bool is_clamp = false;
                        for (int c = 0; c < W.nclamp; c++) if (W.clamp[c].elem == k) is_clamp = true;
                        if (!is_clamp) s.more = true;
                    }
                }
            } else if (recount) {
                bool drop = false;
                for (int k = tid; k < W.nspan; k += THREADS) if (!W.span[k].n) drop = true;
                if (drop) s.more = true;
            }
        }
        sync128();
        if (!s.more) {
            if (recount) { ONCE pack_once(true); sync128(); fill_sum_of(); sync128(); }
            return;
        }
    }
    for (int b = tid; b < nb; b += THREADS) W.at_body[b] = false;
    for (int i = tid; i < P.npair; i += THREADS) W.slot[i] = -1;
    const int end = ext.nextra ? MAX_BODY+min(ext.nextra, WHOLE_MAX_EXTRA) : nb;
    for (int i = tid; i < end*end; i += THREADS) W.where[i/end][i%end] = -1;
    sync128();
    ONCE {
        W.nspan = W.nelem = W.nmine = W.nseg = W.nblock = W.nadd = W.n = 0;
        bool fits = true;
        for (int i = 0; i < s.nrow; i++) {
            const int pr = e.meta[i].pair;
            W.slot[pr] = W.slot[pr] < 0 ? 1 : short(W.slot[pr]+1);
        }
        // Order spans by canonical pair index so cache hits and full rebuilds sum W.add in the same order.
        for (int pr = 0; pr < P.npair && fits; pr++) if (W.slot[pr] > 0) {
            if (W.nspan == MOST_SPAN) { fits = false; break; }
            const int cnt = W.slot[pr]; const Pair q = PAIR(pr);
            W.slot[pr] = short(W.nspan);
            W.span[W.nspan++] = {0, cnt, uint8_t(q.a), uint8_t(q.b)};
        }
        // Interference can hold a screw between the flanks even when no
        // normal is active. Give these pairs a span in the same graph.
        W.nclamp = 0;
        if (P.seated) for (int k = 0; k < P.npair && fits; ++k) {
            const Pair q = PAIR(k);
            int i, j;
            if (!clamps(q,body,i,j)) {
                if (W.slot[k] < 0 || !drives(q,body,i,j)) continue;
            } else if (W.slot[k] < 0) {
                if (!body[j].prevailing) continue;
                const Pose B = thread_pose(s.pose[j],body[j],s.pose[i].p);
                const Pose A = facing(thread_pose(s.pose[i],body[i],s.pose[j].p),B,body[i]);
                if (drag(body[j],body[i],{inv(B,A.p),conj(B.q)*A.q},1.f) <= 0) continue;
                if (W.nspan == MOST_SPAN) { fits = false; break; }
                W.slot[k] = short(W.nspan);
                W.span[W.nspan++] = {0,0,uint8_t(q.a),uint8_t(q.b)};
            }
            if (W.nclamp == MOST_CLAMP) { fits = false; break; }
            W.clamp[W.nclamp++] = {short(k),W.slot[k],uint8_t(i),uint8_t(j)};
        }
        int nentry = 0;
        constexpr int WORDS = (WHOLE_MAX_MOVER+63)/64;
        u64 meets[WHOLE_MAX_MOVER][WORDS]; bool in[WHOLE_MAX_MOVER]; uint8_t list[WHOLE_MAX_MOVER];
        auto degree = [](const u64 *z) { int n = 0; for (int j = 0; j < WORDS; j++) n += __popcll(z[j]); return n; };
        for (int b = 0; b < end; b++) { for (auto &word : meets[b]) word = 0; in[b] = b >= MAX_BODY; }
        // Drives and stops act even without contacts. The two jaws share
        // one gap coordinate, represented by the first moving finger.
        for (int b = 1; b < nb; b++) {
            const Body &m = body[b];
            if (m.kind == HINGE || m.kind == SLIDE) in[b] = true;
            if (m.kind == GRIPPER) {
                Part p[2]; const int n = chain(body, P, nb, b, p);
                for (int i = 0; i < n; i++) in[p[i].mover] = true;
            }
        }
        for (int g = 0; g < P.nlink/LINKS; g++) {
            const int a = P.hand[g], b = P.link[g*LINKS];
            in[a] = in[b] = true;
            meets[a][b>>6] |= 1ull<<(b&63);
            meets[b][a>>6] |= 1ull<<(a&63);
        }
        fits &= ext.nextra <= WHOLE_MAX_EXTRA && ext.nedge <= EXT_MAX_EDGES;
        for (int k = 0; k < ext.nedge && fits; k++) {
            const int a = ext.edge[k].a, b = ext.edge[k].b;
            if (!a || !b || a >= end || b >= end || (a >= nb && a < MAX_BODY) || (b >= nb && b < MAX_BODY)) { fits = false; break; }
            in[a] = in[b] = true;
            if (a == b) continue;
            meets[a][b>>6] |= 1ull<<(b&63);
            meets[b][a>>6] |= 1ull<<(a&63);
        }
        auto elem = [&](int k, int a, int b) {           // its things, and that they all meet
            W.at_body[a] = true;
            if (b >= 0) W.at_body[b] = true;
            Part p[2*DEEP_CHAIN]; int n = chain(body, P, nb, a, p, 1); if (n < 0) return false;
            const int m = b < 0 ? 0 : chain(body, P, nb, b, p+n, -1); if (m < 0) return false;
            n += m;
            if (nentry+n > MOST_PART) return false;
            W.of[k] = short(nentry);
            for (int i = 0; i < n; i++) {
                W.part[nentry++] = p[i]; in[p[i].mover] = true;
                for (int j = 0; j < n; j++) if (p[j].mover != p[i].mover) meets[p[i].mover][p[j].mover>>6] |= 1ull<<(p[j].mover&63);
            }
            W.of[k+1] = short(nentry);
            return true;
        };
        for (int k = 0; k < W.nspan && fits; k++) fits = elem(k, W.span[k].a, W.span[k].b);
        W.nelem = W.nspan;
        if (tied) for (int b = 1; b < nb && fits; b++) if (body[b].on) {   // what hangs on a thing weighs on it
            if (W.nelem == MOST_ELEM) { fits = false; break; }
            W.span[W.nelem] = {0, 0, uint8_t(b), 0}; fits = elem(W.nelem, b, -1); W.nelem++;
        }
        int left = 0;
        for (int b = 1; b < end; b++) if (in[b]) list[left++] = uint8_t(b);
        // Those that meet few others go first, and of these all at once that do not meet each other: few blocks fill up, and a tower is done in few levels.
        int nlevel = 0;
        while (left && fits) {
            W.level[nlevel++] = uint8_t(W.n);
            int few = 1<<20; uint8_t deg[WHOLE_MAX_MOVER];
            for (int i = 0; i < left; i++) { const u64 *z = meets[list[i]]; deg[i] = uint8_t(degree(z)); few = min(few, int(deg[i])); }
            u64 near[WORDS] = {}; const int first = W.n;
            for (int want = few; want <= few+2; want++) for (int i = 0; i < left; i++) if (deg[i] == want && !(near[list[i]>>6]>>(list[i]&63) & 1)) {
                const int m = list[i]; W.who[W.n++] = uint8_t(m); deg[i] = 255;
                for (int h = 0; h < WORDS; h++) near[h] |= meets[m][h];
            }
            int kept = 0; for (int i = 0; i < left; i++) if (deg[i] != 255) list[kept++] = list[i];
            left = kept;
            for (int k = first; k < W.n; k++) {
                const int m = W.who[k];
                if (W.nblock+degree(meets[m])+1 > MOST_BLOCK) { fits = false; break; }
                W.col[k] = short(W.nblock); W.where[m][m] = short(W.nblock); W.at[W.nblock++] = {uint8_t(m), uint8_t(m)};
                for (int h = 0; h < WORDS; h++) for (u64 z = meets[m][h]; z; z &= z-1) {
                    const int i = 64*h+__ffsll(z)-1;
                    W.where[i][m] = short(W.nblock); W.at[W.nblock++] = {uint8_t(i), uint8_t(m)};
                    for (int q = 0; q < WORDS; q++) meets[i][q] |= meets[m][q];
                    meets[i][i>>6] &= ~(1ull<<(i&63)); meets[i][m>>6] &= ~(1ull<<(m&63));
                }
            }
        }
        W.nlevel = nlevel; W.level[nlevel] = uint8_t(W.n); W.col[W.n] = short(W.nblock);
        if (fits) {                                      // what each block loses to the columns before it
            for (int i = 0; i <= W.nblock; i++) W.takes[i] = 0;
            for (int turn = 0; turn < 2 && fits; turn++) {
                for (int k = 0; k < W.n; k++) for (int x = W.col[k]+1; x < W.col[k+1]; x++) for (int y = W.col[k]+1; y < W.col[k+1]; y++) {
                    const int b = W.where[W.at[x].i][W.at[y].i];
                    if (b < 0) continue;
                    if (turn) W.take[W.takes[b]++] = {short(x), short(y)}; else W.takes[b+1]++;
                }
                if (!turn) { int n = 0; for (int i = 0; i < W.nblock; i++) { n += W.takes[i+1]; if (n > MOST_TAKE) { fits = false; break; } W.takes[i+1] = short(n); } }
            }
            if (fits) { for (int i = W.nblock; i > 0; i--) W.takes[i] = W.takes[i-1]; W.takes[0] = 0; }
        }
        // What each element adds to which block, block by block.
        if (fits) {
            for (int i = 0; i <= W.nblock; i++) W.adds[i] = 0;
            for (int turn = 0; turn < 2 && fits; turn++) {
                for (int k = 0; k < W.nelem; k++) for (int i = W.of[k]; i < W.of[k+1]; i++) for (int j = W.of[k]; j < W.of[k+1]; j++) {
                    const int b = W.where[W.part[i].mover][W.part[j].mover];
                    if (b < 0) continue;
                    if (turn) W.add[W.adds[b]++] = {short(k), short(i), short(j)}; else W.adds[b+1]++;
                }
                if (!turn) { for (int i = 0; i < W.nblock; i++) W.adds[i+1] = short(W.adds[i+1]+W.adds[i]); W.nadd = W.adds[W.nblock]; fits = W.nadd <= MOST_ADD; }
            }
            if (fits) { for (int i = W.nblock; i > 0; i--) W.adds[i] = W.adds[i-1]; W.adds[0] = 0; }
        }
        if (!fits) { s.overflow |= OWNER_BAD_BIT; W.nspan = W.nelem = W.n = W.nblock = W.nlevel = 0; W.ext_nedge = -1; }
        else { W.ext_nedge = ext.nedge; for (int k = 0; k < ext.nedge; k++) W.ext_edge[k] = ext.edge[k]; }
        pack_once(fits);
        if (!fits) { W.nclamp = 0; s.overflow |= 1<<10; }
        for (int b = 1; b < nb; b++) if (!(fits && in[b])) {     // what touches nothing any more gets at once what it is owed
            float *o = s.owe[b]; const Body &m = body[b]; const V f = v3(o[0], o[1], o[2]), t = v3(o[3], o[4], o[5]);
            if (m.kind == FREE && !m.on) { s.kin[b].v += f*s.kin[b].invm; s.kin[b].w += s.kin[b].I*t; }
            else if (m.kind == GRIPPER && b == P.hand[m.hand]) { s.hv[m.hand] += f*s.kin[b].invm; s.hw[m.hand] += s.kin[b].I*t; }
            for (int i = 0; i < 6; i++) o[i] = 0;
        }
    }
    sync128();
    fill_sum_of();
    sync128();
}

// Negative friction derivative in (spin, t, s) coordinates: diag(dw,dt,dt) - z z^T.
// Freeze the load during Newton and the line search. Reproject at the actual
// normal impulse on acceptance, including when the contact opens.
struct Answer { V j, z; float spin, dn, dt, dw; };
D float patch_rad(float patch, float load) { return load > 0 ? .58904862f*fminf(.005f, cbrtf(patch*load)) : 0.f; }
template<bool deriv = true>
D Answer law(const Touching &q, V u, float w, float share, bool accept = false) {
    share = fmaxf(share, CONTACT_MISS);
    const float Rn = q.Rn*share, Rt = q.Rt*share, Rw = q.Rw*share;
    Answer p = {};
    const float inv_n = 1/(q.c+Rn);
    const float n = (q.lam.x*Rn-u.x-q.b)*inv_n;
    p.j.x = fmaxf(0, n); if constexpr (deriv) p.dn = n > 0 ? inv_n : 0;
    const float load = accept ? p.j.x : q.n, cap = q.mu*load;
    if (cap == 0) return p;
    // Hertz pressure: mean traction radius b = 3 pi a / 16. In coordinates
    // (spin impulse / b, traction) the limit is a ball, but the inverse
    // masses differ. Using Rt for both would barely arrest a slow spin.
    // q.rad caches b for the frozen load q.n (refreshed whenever q.n changes); recompute only on accept when p.j.x != q.n.
    const float b = accept ? (p.j.x == q.n ? q.rad : patch_rad(q.patch, load)) : q.rad;
    float R = b > 0 ? Rw*b*b : Rt, T = Rt;
    V v = v3(b*(Rw*q.spin-w), Rt*q.lam.y-u.y, Rt*q.lam.z-u.z);
    // Sticking shortcut: when the unconstrained impulse lies inside the cap ball, k = 0 is exact without sqrt or Newton.
    if (cap >= 1e-10f) {
        const float g0 = 1/R, d0 = 1/T;
        const V j0 = v3(v.x*g0, v.y*d0, v.z*d0);
        if (len2(j0) <= cap*cap) {
            p.spin = b*j0.x; p.j.y = j0.y; p.j.z = j0.z;
            if constexpr (deriv) { p.dt = d0; p.dw = b*b*g0; }
            return p;
        }
    }
    // At separation dot(j,z) can be as small as cap cubed divided by
    // slip speed. Change units before it underflows, including in the
    // derivative. The physical limit and the Newton tolerances stay put.
    float unit = 1, slope = 1, limit = cap;
    if (cap < 1e-10f) {
        const float speed = fmaxf(cap, fmaxf(fabsf(v.x), fmaxf(fabsf(v.y), fabsf(v.z))));
        unit = cap; slope = cap/speed; limit = 1;
        const float inv_s = 1/speed;
        v = v3(v.x*inv_s, v.y*inv_s, v.z*inv_s);
        R *= slope; T *= slope;
    }
    const float inv_lim = 1/limit;
    const float t = sqrtf(sq(v.y)+sq(v.z));
    float k = fmaxf(0.f, fmaxf(t*inv_lim-T, fabsf(v.x)*inv_lim-R));
    // Scalar KKT multiplier. Newton on 1/|j(k)| (increasing and concave)
    // starts at a lower bound from each axis and approaches from below.
    for (int i = 0; ; ++i) {
        const float g = 1/(R+k), d = 1/(T+k);
        V j = v3(v.x*g, v.y*d, v.z*d);
        const float l2 = len2(j), l = sqrtf(l2);
        const V z = v3(g*j.x, d*j.y, d*j.z);
        if (l <= limit*1.000001f || i == 16) {
            if (k > 0 || l > limit) {
                if constexpr (deriv) p.z = v3(b*z.x,z.y,z.z)*(sqrtf(slope)*rsqrtf(dot(j,z)));
                j *= limit/l;
            }
            j *= unit;
            p.spin = b*j.x; p.j.y = j.y; p.j.z = j.z;
            if constexpr (deriv) { p.dt = slope*d; p.dw = slope*b*b*g; }
            return p;
        }
        k += l2*(l*inv_lim-1)/dot(j,z);
    }
}
D V turned(const Rolling &q, V w, float push, V n, float share, float &d, V &z) {
    const float R = q.Rw*fmaxf(share, CONTACT_MISS);   // the same for the resistance to rolling, about axes across n, or about `only`
    V j = q.lam-w/R;
    for (int i = 0; i < 2; i++) j = len2(q.only) > 0 ? q.only*dot(j, q.only) : j-n*dot(j, n);   // twice: of a screw that spins about n next to nothing is left, and what is left must stand across n, or the function has no lowest point
    const float l = len(j), cap = q.rr*push;
    z = v3(0); d = 1/R;
    if (cap == 0) { d = 0; return v3(0); }
    if (l > cap) { z = j/l; j = j*(cap/l); d *= cap/l; }
    return j;
}

D float wind(const Clamp &c, float v, float share, float &K) {     // the turning push of a screw at a speed, and how it falls with it. share 0: what rubs as it stands
    const float s = c.d-c.sink*v; float f = c.lam; K = 0;
    if (share > 0) { f -= v/(c.R*share); if (f >= c.lo && f <= c.hi && c.lo < c.hi) K = 1/(c.R*share); else f = clamp(f,c.lo,c.hi); }
    if (s > 0) K += c.pull*c.sink;
    return f+c.pull*fmaxf(s, 0);
}

// Gauge the impulse left on each mover by the velocity it could impart
// before the next solve. Keep rotations in rad/s and each cable node
// separate. A large load elsewhere must never mask a light body's error.
constexpr float LINEAR_ERROR = .01f, ANGULAR_ERROR = 1.f;
D float2 residual(const Shared &s, const Body *body, int m) {
    const Whole &W = *s.whole;
    if (W.still[m]) return {};
    const float *r = W.r[m];
    for (int i = 0; i < W.free[m]; ++i)
        if (!isfinite(W.x[m][i]) || !isfinite(r[i])) return {INFINITY, INFINITY};
    if (W.free[m] == 1) {
        const Body &b = body[m];
        const bool slide = b.on ? b.slides : b.kind == SLIDE || b.kind == GRIPPER;
        const float v = b.tie ? fabsf(W.d[m][0]) : fabsf(r[0])/W.least[m][0];
        return slide ? make_float2(v, 0) : make_float2(0, v);
    }
    const V f = v3(r[0], r[1], r[2]), t = v3(r[3], r[4], r[5]);
    const float v = len(f)/W.mass[m][0];
    if (is_extra_mover(m)) return {fmaxf(v, len(t)/W.mass[m][1]), 0};
    if (body[m].tie) return {W.d[m][0], W.d[m][1]};
    return {v, len(s.kin[m].I*t)};
}

// Cholesky, level by level: every block takes what the columns before it leave of it, then the things of the level are solved for. The right side goes along; what stands on the diagonal is stored as 1/x.
__device__ __noinline__ void whole_factor(Whole &W) {
    const int tid = threadIdx.x;
    for (int l = 0; l < W.nlevel; l++) {
        const int k0 = W.level[l], k1 = W.level[l+1], b0 = W.col[k0], b1 = W.col[k1];
        const bool last_lvl = l == W.nlevel-1;
        if (l) {
            for (int q = tid; q < 6*(b1-b0); q += THREADS) {
                const int b = b0+q/6, i = q%6, u0 = W.takes[b], u1 = W.takes[b+1];
                if (u0 == u1) continue;
                float *Z = W.block[b]+6*i, z[6], y = 0; const int I = W.at[b].i; const bool own = I == W.at[b].j;
                for (int c = 0; c < 6; c++) z[c] = Z[c];
                for (int u = u0; u < u1; u++) {
                    const Take a = W.take[u]; const float *X = W.block[a.x]+6*i, *Y = W.block[a.y]; float x[6];
                    for (int o = 0; o < 6; o++) x[o] = X[o];
                    for (int c = 0; c < 6; c++) for (int o = 0; o < 6; o++) z[c] -= x[o]*Y[6*c+o];
                    if (own) { const float *g = W.d[W.at[a.x].j]; for (int o = 0; o < 6; o++) y += x[o]*g[o]; }
                }
                for (int c = 0; c < 6; c++) Z[c] = z[c];
                if (own) W.d[I][i] -= y;
            }
            sync128();
        }
        for (int k = k0+tid; k < k1; k += THREADS) {
            float *A = W.block[W.col[k]], *g = W.d[W.who[k]], L[6][6], y[6]; const float *least = W.least[W.who[k]];   // contacts only add to what a thing weighs: less than that left is lost digits, and may even be below 0
            for (int i = 0; i < 6; i++) { y[i] = g[i]; for (int c = 0; c <= i; c++) L[i][c] = A[6*i+c]; }
            for (int c = 0; c < 6; c++) {
                float x = L[c][c]; for (int q = 0; q < c; q++) x -= sq(L[c][q]);
                const float v = rsqrtf(fmaxf(x, fmaxf(least[c], 1e-6f*L[c][c]))); L[c][c] = v;
                for (int i = c+1; i < 6; i++) { float z = L[i][c]; for (int q = 0; q < c; q++) z -= L[i][q]*L[c][q]; L[i][c] = z*v; }
                float z = y[c]; for (int q = 0; q < c; q++) z -= L[c][q]*y[q]; y[c] = z*v;
            }
            // Always write L back even on the last level: coupled PCG applies W.block as a preconditioner.
            for (int i = 0; i < 6; i++) for (int c = 0; c <= i; c++) A[6*i+c] = L[i][c];
            if (last_lvl) {
                for (int c = 6; c--;) { float x = y[c]; for (int q = c+1; q < 6; q++) x -= L[q][c]*y[q]; y[c] = x*L[c][c]; }
            }
            for (int i = 0; i < 6; i++) g[i] = y[i];
        }
        sync128();
        if (last_lvl) break;
        for (int q = tid; q < 6*(b1-b0); q += THREADS) {
            const int b = b0+q/6;
            if (W.at[b].i == W.at[b].j) continue;
            float *R = W.block[b]+6*(q%6), y[6]; const float *A = W.block[W.where[W.at[b].j][W.at[b].j]];
            for (int c = 0; c < 6; c++) { float x = R[c]; for (int o = 0; o < c; o++) x -= A[6*c+o]*y[o]; y[c] = x*A[7*c]; }
            for (int c = 0; c < 6; c++) R[c] = y[c];
        }
        sync128();
    }
    for (int l = W.nlevel-1; l--;) {                   // and back (last level solved in registers above)
        const int k0 = W.level[l], k1 = W.level[l+1];
        for (int q = tid; q < 6*(k1-k0); q += THREADS) {
            const int k = k0+q/6, i = q%6; float x = 0;
            if (W.col[k+1] == W.col[k]+1) continue;
            for (int b = W.col[k]+1; b < W.col[k+1]; b++) { const float *R = W.block[b], *y = W.d[W.at[b].i]; for (int o = 0; o < 6; o++) x += R[6*o+i]*y[o]; }
            W.d[W.who[k]][i] -= x;
        }
        sync128();
        for (int k = k0+tid; k < k1; k += THREADS) {
            const float *L = W.block[W.col[k]]; float *g = W.d[W.who[k]], y[6];
            for (int c = 6; c--;) { float x = g[c]; for (int q = c+1; q < 6; q++) x -= L[6*q+c]*y[q]; y[c] = x*L[7*c]; }
            for (int c = 0; c < 6; c++) g[c] = y[c];
        }
        sync128();
    }
}

// One solution of all contacts, with everything else as it is. `again`: only if something has changed since the last one.
__device__ __noinline__ bool whole_solve(Shared &s, const Body *body, EnvView &e, const Params &P, int nb, float h, bool biased, bool again, bool roll, bool tied, int attempt) {
    const bool retry = attempt > 0, gradual = attempt == 2;
    Whole &W = *s.whole;
    const int tid = threadIdx.x, lane = tid&(WARP-1), warp = tid>>WARP_SHIFT, nc = W.nmine;
    // Reuse gather(true)'s law(t, u, w, share) in the error check instead of calling law() twice at the same state.
    Answer *ocache = (Answer *)W.ocache; static_assert(sizeof(Answer) <= sizeof(W.ocache[0]));
    WholeCtx &ctx = s.ctx;
    WholeExtTable &ext = *s.ext;
    const bool large = biased && ctx.soft && ext.use_pcg;
    const bool small = biased && ctx.soft && !ext.use_pcg;
    const bool coupled = small || large || ctx.cord || s.mechanisms;
    if (!nc && !W.nclamp && !W.n && !coupled) return true;
    ONCE ctx.retry = retry;
    sync128();
    if (large) { large_restart(ctx, retry); sync128(); }
    if (small) { small_restart(ctx, retry); sync128(); }
    bool turn = false;                                   // two places to write, so that nobody waits for those still reading the last one
    auto over_all = [&](auto &x, auto join) {            // over all threads, always in the same order
        constexpr int n = sizeof(x)/sizeof(*x);
        auto &said = s.said[turn];
        for (int o = WARP>>1; o; o >>= 1) for (int i = 0; i < n; i++) x[i] = join(x[i], __shfl_down_sync(~0u, x[i], o));
        if (!lane) for (int i = 0; i < n; i++) said[warp][i] = x[i];
        sync128();
        for (int i = 0; i < n; i++) { x[i] = said[0][i]; for (int w = 1; w < WARPS; w++) x[i] = join(x[i], said[w][i]); }
        turn = !turn;
    };
    auto total = [&](auto &x) { over_all(x, [](float a, float b) { return a+b; }); };
    auto peak = [&](auto &x) { over_all(x, [](float a, float b) { return fmaxf(a, b); }); };
    auto peak_total = [&](float (&p)[4], float (&t)[2]) {
        auto &said = s.said[turn];
        for (int o = WARP>>1; o; o >>= 1) {
            for (int i = 0; i < 4; i++) p[i] = fmaxf(p[i], __shfl_down_sync(~0u, p[i], o));
            for (int i = 0; i < 2; i++) t[i] += __shfl_down_sync(~0u, t[i], o);
        }
        if (!lane) { for (int i = 0; i < 4; i++) said[warp][i] = p[i]; for (int i = 0; i < 2; i++) said[warp][4+i] = t[i]; }
        sync128();
        for (int i = 0; i < 4; i++) { p[i] = said[0][i]; for (int w = 1; w < WARPS; w++) p[i] = fmaxf(p[i], said[w][i]); }
        for (int i = 0; i < 2; i++) { t[i] = said[0][4+i]; for (int w = 1; w < WARPS; w++) t[i] += said[w][4+i]; }
        turn = !turn;
    };
    // Per contact: how it gives way, and its velocity now.
    // Start soft when rigid contacts are present: step 0 at MISS otherwise hits
    // a contact bend and drops to SOFT_MISS on nearly every substep.
    float share = gradual || (!retry && !again && !large && !small && !ctx.cord && nc) ? SOFT_MISS : MISS, first[1] = {}, &most = first[0];
    for (int c = tid; c < nc; c += THREADS) {
        const int i = W.mine[c]; const Row &r = s.row[i]; Touching &t = W.touch[c];
        if (biased && !again && !retry) contact_owner_claim(s.owner, CDOM_RIGID, i);
        const V sv = cross(r.n, r.t), u = at_v(s, e, r.a, r.ra)-at_v(s, e, r.b, r.rb);
        t.u = v3(dot(u, r.n), dot(u, r.t), dot(u, sv)); t.lam = t.j0 = v3(r.jn, r.jt, r.js); t.n = r.jn; t.mu = r.mu;
        if (retry) t.prior_load = -1;
        // Pad compression is a physical spring. Removing it during relaxation
        // transfers the load to a single edge and loses the friction couple.
        const bool spring = biased || r.pad;
        t.b = spring ? r.bias : fmaxf(r.bias, 0.f);
        t.c = spring ? (1-r.ms)/(r.ms*r.kn) : 0.f;
        // mass() returns zero for a direction blocked by joints. A point
        // on a hinge axis can still spin even if neither tangent moves.
        t.Rn = 1/r.kn;
        t.Rt = fmaxf(r.kt > 0 ? 1/r.kt : 0, r.ks > 0 ? 1/r.ks : 0);
        if (!t.Rt) t.Rt = t.Rn;
        // a^3 = 3 N R / (4 E*). Effective moduli for rubber and hard
        // solids. Each point receives only its own share of the load.
        t.patch = .75f*e.meta[i].radius/((r.pad ? 5e6f : 1e9f)*h);
        t.rad = patch_rad(t.patch, t.n);
        auto angular = [&](int b) {
            if (s.bkind[b] == GRIPPER) return s.hw[s.bhand[b]];
            if (s.bkind[b] == LINK && s.bhand[b]) {
                const int g = s.bhand[b] >> 3;
                const Ride &z = e.arm[g].ride[(s.bhand[b]&7)-1];
                return z.wv*s.hv[g]+z.ww*s.hw[g]+z.sw*s.swing[g];
            }
            return s.kin[b].w;
        };
        const V w = angular(r.a)-angular(r.b);
        const M3 *IA = &s.kin[r.a].I, *IB = &s.kin[r.b].I;
        if (tied) { if (body[r.a].tie) IA = &e.tie[body[r.a].tie-1].ww; if (body[r.b].tie) IB = &e.tie[body[r.b].tie-1].ww; }
        auto spin_mass = [&](int b, const M3 &I) {
            return dot(r.n,I*r.n)+yields_v(s,e,P,b,v3(0),v3(0),r.n);
        };
        t.Rw = fmaxf(spin_mass(r.a,*IA)+spin_mass(r.b,*IB), 1e-9f);
        t.w = dot(w,r.n);
        t.spin = t.initial = r.spin;
        if (again && !retry) {
            const Answer p = law<false>(t, t.u, t.w, share);
            most = fmaxf(most, fabsf(p.spin-t.spin)*t.Rw*share*(LINEAR_ERROR/ANGULAR_ERROR));
            most = fmaxf(most, fmaxf(fabsf(p.j.x-r.jn)*t.Rn, sqrtf(sq(p.j.y-r.jt)+sq(p.j.z-r.js))*t.Rt)*share);
        }
        if (roll) {
            const float rr = PAIR(e.meta[i].pair).roll; const unsigned short keen = e.meta[i].keen; Rolling &q = W.roll[c];
            q.Rw = 0;
            if (rr > 0 && keen != 1) {
                q.rr = rr; q.lam = q.j0 = e.turn[i]; q.only = v3(0);
                if (keen) { V x = cross(r.n, rot(s.pose[r.a].q, unpack(keen))); const float l = len(x); if (l > .5f) q.only = x/l; }
                q.Rw = fmaxf(dot(r.t, *IA*r.t)+dot(r.t, *IB*r.t), 1e-9f);
                q.w = w;
            }
        }
    }
    // Each drive and clamp contributes a pair moment to the same Newton
    // matrix as the physical tool, flank, and under-head contacts.
    for (int k = tid; k < W.nclamp; k += THREADS) {
        Clamp &c = W.clamp[k];
        prepare_clamp(s,body,e,P,c,h,biased && !again);
        if (again && !retry && c.R > 0) { float K; most = fmaxf(most, fabsf(wind(c,c.v,share,K)-c.old)*c.R*share); }
    }
    if (again && !retry) { peak(first); if (most < SETTLED) return true; }
    const int kind = biased ? 0 : 1; const bool like = !again && W.like[kind];
    for (int k = tid; k < W.nelem; k += THREADS) {
        const Span &z = W.span[k];
        W.centre[k] = z.n ? s.kin[z.a].x+s.row[W.mine[z.from]].ra : s.kin[z.a].x;
    }
    if (!like) for (int b = tid; b < nb; b += THREADS) W.gone[b] = {v3(0), v3(0)};
    float light[1] = {};
    for (int k = tid; k < W.n; k += THREADS) {
        const int m = W.who[k]; float *M = W.mass[m];
        const uint8_t fm = uint8_t(coordinates(body, P, m)); const bool sm = stuck(body, e, m);
        W.free[m] = fm; W.still[m] = sm;
        for (int i = 0; i < 6; i++) W.x[m][i] = W.d[m][i] = like && i < fm && !sm ? W.dx[kind][m][i] : 0;
        for (int i = 0; i < 7; i++) M[i] = 0;
        float *least = W.least[m]; for (int i = 0; i < 6; i++) least[i] = 0;
        if (is_extra_mover(m)) {
            const float *mass = s.ext->extra_mass[m-MAX_BODY];
            M[0] = mass[0]; M[1] = M[2] = M[3] = mass[1];
            for (int i = 0; i < 6; i++) least[i] = mass[i/3];
            if (fm == 6) light[0] = fmaxf(light[0], 1/M[0]);
            continue;
        }
        const Body &z = body[m];
        if (z.kind == LINK) { M[0] = least[0] = ELBOW; continue; }
        if (z.on) { if (!sm) least[0] = 1/e.tie[z.tie-1].free; continue; }
        if (fm == 1) { M[0] = least[0] = z.kind == GRIPPER ? 1/P.invm_gap : 1/z.invI.a.x; continue; }
        const M3 J = z.kind == FREE ? rotated(z.I, e.dyn[m].q) : inverse(s.kin[m].I);
        M[0] = 1/s.kin[m].invm; M[1] = J.a.x; M[2] = J.b.y; M[3] = J.c.z; M[4] = J.a.y; M[5] = J.a.z; M[6] = J.b.z;
        least[0] = least[1] = least[2] = M[0]; least[3] = M[1]; least[4] = M[2]-M[4]*M[4]/M[1]; const float y = M[6]-M[4]*M[5]/M[1]; least[5] = M[3]-M[5]*M[5]/M[1]-y*y/least[4];
        light[0] = fmaxf(light[0], s.kin[m].invm);
    }
    peak(light);
    const float little = sq(EVEN)/fmaxf(light[0], 1e-3f);     // so much energy is a speed of EVEN of the lightest
    for (int k = tid; k < W.nelem; k += THREADS) for (int i = W.of[k]; i < W.of[k+1]; i++) if (W.free[W.part[i].mover] == 1) { V w; const V v = column(s, body, e, P, W.part[i], 0, W.centre[k], w); W.way[i] = {v, w}; }
    auto heavy = [&](int m, const float *x, float *y) {  // the thing's own mass times a velocity
        const float *M = W.mass[m];
        for (int i = 0; i < 3; i++) y[i] = M[0]*x[i];
        y[3] = M[1]*x[3]+M[4]*x[4]+M[5]*x[5]; y[4] = M[4]*x[3]+M[2]*x[4]+M[6]*x[5]; y[5] = M[5]*x[3]+M[6]*x[4]+M[3]*x[5];
    };
    auto weigh = [&](int k, V v, V w, V &f, V &t) {      // the same for what hangs on another
        const int b = W.span[k].a; f = v*(1/body[b].invm); t = rotated(body[b].I, e.dyn[b].q)*w;
    };
    // The servos of a hand push with it: springs towards where it should go, up to their limit (the same law as in solve_joints, once it has come to rest).
    struct Pull { V v, w; float Kv, Kw; V along; };
    auto pull = [&](int g, V v, V w) {
        const Servo &z = s.u.turn.servo[g]; Pull p;
        p.Kv = z.m*s.ms/s.is; p.v = (z.goalv+z.ex*s.bs-v)*p.Kv; p.along = v3(0);
        float l = len(p.v), cap = P.max_force*h; if (l > cap) { p.along = p.v/l; p.v = p.along*cap; p.Kv *= cap/l; }
        p.Kw = s.mw/s.iw; p.w = z.I*(z.goalw+z.ew*s.bw-w)*p.Kw; l = len(p.w); cap = P.max_torque*h; if (l > cap) { p.w = p.w*(cap/l); p.Kw *= cap/l; }
        return p;
    };
    ONCE if (biased) for (int g = 0; g < P.nhand; g++) {
        const int hand = P.hand[g]; W.drive[g] = {s.hv[g], s.hw[g], e.grip[g].js, e.grip[g].jw, W.where[hand][hand] < 0 ? 0 : hand};
    }
    // What rubs in a joint, the ends of its way, and the servo of the jaws, by the laws of solve_joints.
    for (int k = tid; k < W.n; k += THREADS) {
        const int m = W.who[k]; Joint &q = W.joint[m];
        q.stop = 0; q.hand = -1; q.back = q.rub = q.drag = q.want = q.turn = q.less = q.most = 0; q.R = 0;
        if (W.free[m] != 1 || W.still[m]) continue;
        const Body &z = body[m];
        if (z.kind == LINK) {
            int g = 0;
            while (P.link[LINKS*g] != m) g++;
            const ArmEnv &arm = e.arm[g];
            q.v = s.swing[g]; q.R = 1/ELBOW; q.j = q.lf = q.ll = 0; q.dir = 1;
            if (biased) {
                q.less = ELBOW*s.ms/s.is;
                q.turn = q.less*(s.aim[g]-arm.turned)*s.bs;
                q.most = ELBOW_TORQUE*h; q.j = arm.push;
            }
        } else if (z.kind == GRIPPER) {
            const Grip &c = e.grip[z.hand];
            q.R = P.invm_gap; q.lf = 0; q.v = s.gapv[z.hand]; q.stop = 1; q.dir = 1; q.bias = c.gap > 0 ? c.gap/h : biased ? fmaxf(c.gap*s.bc, -2.f) : 0; q.ll = s.u.turn.met[z.hand]; q.j = q.ll;
            if (biased) { q.hand = int8_t(z.hand); q.j += c.jg; }
        } else {
            const Dyn &d = e.dyn[m]; const bool tie = tied && z.tie;
            q.R = tie ? e.tie[z.tie-1].free : z.invI.a.x; q.v = z.on ? joint_speed(s, e.tie[z.tie-1], e.tie+z.root-1) : dot(z.kind == SLIDE ? s.kin[m].v : s.kin[m].w, z.axis);
            q.rub = (z.friction+(tied ? shut(body, e, m) : 0.f))*h; q.drag = z.damping*h;
            if (z.drive != 0 && !z.on) { q.want = z.period > 0 ? z.drive*cosf(6.2831853f*(*e.time)/z.period) : z.drive; q.rub += q.drag*fabsf(q.v); q.drag = 0; }
            // The pressure switch ramps to full voltage over 20% extra load.
            // The motor's speed slope and current limit enter bend() with the hinge friction.
            if (z.on && z.stall) {
                const float on = clamp(5*(e.motor[z.tie-1]-1), 0, 1);
                if (on > 0) {
                    q.most = z.stall*h;
                    q.turn = copysignf(q.most*on, z.drive);
                    q.less = q.most/fabsf(z.drive);
                }
            }
            q.back = q.rub + (z.key < 0 && d.angle <= z.at ? h*z.hold : 0.f);
            q.lf = clamp(d.jf+q.drag*q.v-clamp(q.turn-q.less*q.v, -q.most, q.most), -q.rub, q.back);
            float lo = d.angle-z.lo, hi = upper_stop(z,e)-d.angle;
            if (z.tooth) {
                float &click = e.click[z.tie-1];
                click = fminf(click,ceilf((d.angle-z.rest)/z.tooth));
                const float stop = z.rest+click*z.tooth;
                if (z.tooth > 0) hi = fminf(hi,stop-d.angle);
                else lo = fminf(lo,d.angle-stop);
            }
            const float c = fminf(lo,hi);
            q.stop = !(z.on && z.stall); q.dir = lo < hi ? 1 : -1; q.bias = c > 0 ? c/h : biased ? fmaxf(c*s.bc, -2.f) : 0; q.ll = d.jl; q.j = d.jf+q.dir*q.ll;
        }
        if (like && q.R > 0) { q.lf = clamp(W.ends[kind][m][0], -q.rub, q.back); q.ll = fmaxf(W.ends[kind][m][1], 0); q.v += W.x[m][0]; }
    }
    struct Bend { float j, K, f, l; };                   // the push on a joint beyond what there was, how it falls with the speed, and its two hard parts
    auto bend = [&](int m, float x, float share) {      // share 0: the pushes as they stand
        const Joint &q = W.joint[m]; const float R = q.R*share, v = q.v+x; Bend p = {0, 0, 0, 0};
        if (!(q.R > 0)) return p;
        p.j = -q.j;
        if (share <= 0) { p.f = q.lf; p.l = q.ll; p.j += q.dir*p.l; }
        else if (q.back > 0) { p.f = q.lf-(v-q.want)/R; if (p.f >= -q.rub && p.f <= q.back) p.K += 1/R; else p.f = clamp(p.f,-q.rub,q.back); }
        p.j += p.f-q.drag*v; p.K += q.drag;
        if (q.most > 0) { const float t = q.turn-q.less*v; p.j += clamp(t, -q.most, q.most); if (fabsf(t) <= q.most) p.K += q.less; }
        if (share > 0 && q.stop) { p.l = q.ll-(q.dir*v+q.bias)/R; if (p.l > 0) { p.K += 1/R; p.j += q.dir*p.l; } else p.l = 0; }
        if (q.hand >= 0) {
            const Servo &z = s.u.turn.servo[q.hand]; const float K = s.mg/(s.ig*P.invm_gap), cap = P.max_pinch*h, t = (z.gapspeed+s.bg*(z.gapgoal-e.grip[q.hand].gap)-v)*K;
            p.j += clamp(t, -cap, cap); if (fabsf(t) <= cap) p.K += K;
        }
        return p;
    };
    const int arms = P.nlink/LINKS;
    for (int u = tid; u < 7*arms; u += THREADS) {
        const int g = u/7, i = u%7;
        const ArmEnv &z = e.arm[g];
        const float pos = z.q[i]+z.gone[i];
        W.limit[g][i] = {fmaxf((in_range(i, -9, P.high)-pos)/h, -TURN/P.dt),
                         fminf((in_range(i,  9, P.high)-pos)/h,  TURN/P.dt),
                         dot(z.by[i], s.hv[g])+dot(z.turn[i], s.hw[g])+z.null[i]*s.swing[g],
                         s.u.turn.arm_iv[g][i], z.end[i], z.end[i]};
    }
    auto rate = [&](int g, int i, const float (*v)[6]) {
        const ArmEnv &z = e.arm[g]; const float *x = v[P.hand[g]];
        return dot(z.by[i],v3(x[0],x[1],x[2])) + dot(z.turn[i],v3(x[3],x[4],x[5])) + z.null[i]*v[P.link[g*LINKS]][0];
    };
    auto limit = [](const ArmStop &l, float v, float share, float &K) {
        K = 0;
        if (share == 0 || !(l.inv > 0)) return l.lam;
        const float R = share*l.inv, free = l.rate+v-R*l.lam;
        if (free >= l.lo && free <= l.hi) return 0.f;
        K = 1/R;
        return (clamp(free, l.lo, l.hi)-free)*K;
    };
    auto where_to = [&](int b) {                     // the change of a body's velocity
        const Body &m = body[b];
        if (m.kind == STATIC || m.kind == CABLE) return Twist{};
        if (m.on) {
            // Walk tied chains inline in registers to avoid per-body chain() stalls on every Newton step.
            Twist t = {v3(0), v3(0)};
            const V at = s.kin[b].x;
            int c = b;
            for (; body[c].on; c = body[c].on) if (W.where[c][c] >= 0) {
                const Tie &z = e.tie[body[c].tie-1]; const float x = W.d[c][0];
                t.v += (z.sv+cross(z.sw, at-s.kin[c].x))*x; t.w += z.sw*x;
            }
            const Body &r = body[c];
            if (r.kind != STATIC && W.where[c][c] >= 0) {
                if (r.kind == FREE) {
                    const float *x = W.d[c]; const V w = v3(x[3], x[4], x[5]);
                    t.v += v3(x[0], x[1], x[2])+cross(w, at-s.kin[c].x); t.w += w;
                } else if (r.kind == HINGE) {
                    const V w = r.axis*W.d[c][0];
                    t.v += cross(w, at-s.kin[c].x); t.w += w;
                } else if (r.kind == SLIDE) t.v += r.axis*W.d[c][0];
            }
            return t;
        }
        if (m.kind == FREE) {
            if (W.where[b][b] < 0) return Twist{};
            const float *x = W.d[b]; return Twist{v3(x[0], x[1], x[2]), v3(x[3], x[4], x[5])};
        }
        if (m.kind == HINGE) return W.where[b][b] < 0 ? Twist{} : Twist{v3(0), m.axis*W.d[b][0]};
        if (m.kind == SLIDE) return W.where[b][b] < 0 ? Twist{} : Twist{m.axis*W.d[b][0], v3(0)};
        if (m.kind == GRIPPER) {
            const int hand = P.hand[m.hand];
            if (b == hand) {
                if (W.where[b][b] < 0) return Twist{};
                const float *x = W.d[b]; return Twist{v3(x[0], x[1], x[2]), v3(x[3], x[4], x[5])};
            }
            // Link and finger poses follow the hand, elbow and gap coordinates.
            // Only a contact or another element on the body needs its local twist.
            if (!coupled && !W.at_body[b]) return Twist{};
            Twist t = {v3(0), v3(0)};
            if (W.where[hand][hand] >= 0) {
                const float *x = W.d[hand];
                t.w = v3(x[3], x[4], x[5]);
                t.v = v3(x[0], x[1], x[2])+cross(t.w, s.kin[b].x-s.kin[hand].x);
            }
            // The mover that opens this hand. Looked up here: as a local array outside, it came back as garbage on the card.
            int fm = 1; while (fm < nb && (body[fm].kind != GRIPPER || body[fm].hand != m.hand || fm == hand)) fm++;
            if (fm < nb && W.where[fm][fm] >= 0) t.v += s.kin[b].axis*W.d[fm][0];
            return t;
        }
        if (m.kind != LINK || !m.hand || (!coupled && !W.at_body[b])) return Twist{};
        const int g = m.hand >> 3, hand = P.hand[g];
        const Ride &z = e.arm[g].ride[(m.hand & 7) - 1];
        Twist t = {v3(0), v3(0)};
        if (W.where[hand][hand] >= 0) {
            const float *x = W.d[hand]; const V dv = v3(x[0], x[1], x[2]), dw = v3(x[3], x[4], x[5]);
            t.v += z.vv*dv+z.vw*dw; t.w += z.wv*dv+z.ww*dw;
        }
        if (P.nlink > g*LINKS && P.link[g*LINKS] > 0 && W.where[P.link[g*LINKS]][P.link[g*LINKS]] >= 0) {
            const float sw = W.d[P.link[g*LINKS]][0]; t.v += z.sv*sw; t.w += z.sw*sw;
        }
        return t;
    };
    // The pushes of all contacts, and how they fall with the speeds, summed for every pair of things about one place between them.
    const bool one_seg = !tied && !W.nclamp && W.nelem == W.nspan && W.nseg == W.nspan;
    auto gather = [&](auto slopes_tag) {
        constexpr bool slopes = decltype(slopes_tag)::value;
        constexpr int nv = slopes ? 27 : 6;
        const bool copy_d = slopes && !coupled;
        for (int g = warp*WARP; g < nc; g += THREADS) {
            float v[nv]; for (int i = 0; i < nv; i++) v[i] = 0;
            const int c = g+lane; const bool on = c < nc; int first = WARP, sg = -1;
            if (on) {
                const Row &r = s.row[W.mine[c]]; const Touching &t = W.touch[c];
                sg = W.sum_of[c]; first = W.seg[sg]-g;
                Answer p = {};
                if constexpr (slopes) { p = law(t, t.u, t.w, share); ocache[c] = p; }
                else { p.j = t.lam; p.spin = t.spin; }       // at the end: the pushes as they stand
                const V sv = cross(r.n, r.t), at = s.kin[r.a].x+r.ra-W.centre[W.home[c]], j = p.j-t.j0;
                V f = r.n*j.x+r.t*j.y+sv*j.z, m = cross(at, f)+r.n*(p.spin-t.initial);
                M3 L = {};
                if (roll && W.roll[c].Rw > 0) {
                    const Rolling &q = W.roll[c]; float d; V z;
                    m += (slopes ? turned(q, q.w, t.n, r.n, share, d, z) : q.lam)-q.j0;
                    if constexpr (slopes) { if (len2(q.only) > 0) L = outer(q.only, len2(z) > 0 ? 0 : d); else { const V nz = z; L = M3{v3(d, 0, 0), v3(0, d, 0), v3(0, 0, d)}-outer(r.n, d)-outer(nz, d); } }
                }
                v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = m.x; v[4] = m.y; v[5] = m.z;
                if constexpr (slopes) {
                    const V z = r.t*p.z.y+sv*p.z.z, moment = cross(at,z)+r.n*p.z.x;
                    const M3 F = M3{v3(p.dt,0,0),v3(0,p.dt,0),v3(0,0,p.dt)}+outer(r.n,p.dn-p.dt), C = before(at,F);
                    const M3 K = F-outer(z,z), B = C-outer(moment,z), D_ = L-behind(C,at)+outer(r.n,p.dw)-outer(moment,moment);
                    v[6] = K.a.x; v[7] = K.a.y; v[8] = K.a.z; v[9] = K.b.y; v[10] = K.b.z; v[11] = K.c.z;
                    v[12] = B.a.x; v[13] = B.a.y; v[14] = B.a.z; v[15] = B.b.x; v[16] = B.b.y; v[17] = B.b.z; v[18] = B.c.x; v[19] = B.c.y; v[20] = B.c.z;
                    v[21] = D_.a.x; v[22] = D_.a.y; v[23] = D_.a.z; v[24] = D_.b.y; v[25] = D_.b.z; v[26] = D_.c.z;
                }
            }
            for (int o = 1; o < WARP; o <<= 1) {
                const bool take = on && lane-o >= first;
                for (int i = 0; i < nv; i++) { const float y = __shfl_up_sync(~0u, v[i], o); if (take) v[i] += y; }
            }
            if (on && c+1 == min(int(W.seg[sg+1]), g+WARP)) {
                float *dst = one_seg ? W.pair[W.home[c]] : W.sums[sg];
                if (first < 0) for (int i = 0; i < nv; i++) dst[i] += v[i];
                else for (int i = 0; i < nv; i++) dst[i] = v[i];
            }
        }
        sync128();
        if (!one_seg) {
            for (int k = tid; k < W.nelem; k += THREADS) {
                float v[nv]; for (int i = 0; i < nv; i++) v[i] = 0;
                if (k < W.nspan) for (int q = W.span[k].seg; q < W.span[k+1].seg; q++) for (int i = 0; i < nv; i++) v[i] += W.sums[q][i];
                else {
                    const Twist &x = W.gone[W.span[k].a]; V f, t; weigh(k, x.v, x.w, f, t);
                    v[0] = -f.x; v[1] = -f.y; v[2] = -f.z; v[3] = -t.x; v[4] = -t.y; v[5] = -t.z;
                    if constexpr (slopes) { const Body &b = body[W.span[k].a]; const M3 J = rotated(b.I, e.dyn[W.span[k].a].q); v[6] = v[9] = v[11] = 1/b.invm; v[21] = J.a.x; v[22] = J.a.y; v[23] = J.a.z; v[24] = J.b.y; v[25] = J.b.z; v[26] = J.c.z; }
                }
                for (int i = 0; i < W.nclamp; i++) if (const Clamp &c = W.clamp[i]; c.elem == k && c.R > 0) {
                    float K; const V x = c.axis, m = x*(wind(c, c.v, slopes ? share : 0, K)-c.old);
                    v[3] += m.x; v[4] += m.y; v[5] += m.z;
                    if constexpr (slopes) { v[21] += K*x.x*x.x; v[22] += K*x.x*x.y; v[23] += K*x.x*x.z; v[24] += K*x.y*x.y; v[25] += K*x.y*x.z; v[26] += K*x.z*x.z; }
                }
                for (int i = 0; i < nv; i++) W.pair[k][i] = v[i];
            }
            sync128();
        }
        // Every block by one thread; that of a thing with itself also gets what still pushes it.
        for (int b = tid; b < W.nblock; b += THREADS) {
            const int I = W.at[b].i, J = W.at[b].j; const bool own = I == J, still = W.still[I] || W.still[J];
            if (!own && !slopes) continue;
            float H[6][6], r[6]; for (int i = 0; i < 6; i++) { r[i] = 0; if constexpr (slopes) for (int j = 0; j < 6; j++) H[i][j] = 0; }
            const int ni = W.free[I], nj = W.free[J];
            if (own) {
                float y[6]; heavy(I, W.x[I], y); for (int i = 0; i < ni; i++) r[i] = s.owe[I][i]-y[i];
                const float *M = W.mass[I];
                if (biased) for (int g = 0; g < P.nhand; g++) {
                    const Drive &q = W.drive[g];
                    if (q.hand == I) {
                        const Pull p = pull(g, q.v+v3(W.x[I][0], W.x[I][1], W.x[I][2]), q.w+v3(W.x[I][3], W.x[I][4], W.x[I][5])); const V f = p.v-q.jv, t = p.w-q.jw;
                        r[0] += f.x; r[1] += f.y; r[2] += f.z; r[3] += t.x; r[4] += t.y; r[5] += t.z;
                        if constexpr (slopes) {
                            const M3 &K = s.u.turn.servo[g].I; const V n = p.along;
                            const float a[3] = {n.x, n.y, n.z}; const V *k = &K.a;
                            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { H[i][j] = p.Kv*((i == j)-a[i]*a[j]); H[i+3][j+3] = p.Kw*(j == 0 ? k[i].x : j == 1 ? k[i].y : k[i].z); }
                        }
                    }
                }
                if (ni == 1) { const Bend p = bend(I, 0, slopes ? share : 0); r[0] += p.j; if constexpr (slopes) H[0][0] = p.K; }
                if constexpr (slopes) {
                    if (ni == 1) { H[0][0] += M[0]; for (int i = 1; i < 6; i++) H[i][i] = 1; }
                    else { H[0][0] += M[0]; H[1][1] += M[0]; H[2][2] += M[0]; H[3][3] += M[1]; H[4][4] += M[2]; H[5][5] += M[3]; H[3][4] += M[4]; H[4][3] += M[4]; H[3][5] += M[5]; H[5][3] += M[5]; H[4][5] += M[6]; H[5][4] += M[6]; }
                }
            }
            for (int q = W.adds[b]; q < W.adds[b+1]; q++) {
                const Add &z = W.add[q]; const Part &A = W.part[z.i], &B = W.part[z.j]; const float *v = W.pair[z.elem]; const V at = W.centre[z.elem];
                const V f = v3(v[0], v[1], v[2]), m = v3(v[3], v[4], v[5]);
                // A link moves through the arm Jacobian, including when
                // both sides of a contact belong to the same arm.
                if (s.bkind[A.of] == LINK || s.bkind[B.of] == LINK) {
                    for (int i = 0; i < ni; i++) {
                        V aw; V av = column(s,body,e,P,A,i,at,aw);
                        av = av*float(A.sign); aw = aw*float(A.sign);
                        if (own && z.i == z.j) r[i] += dot(av,f)+dot(aw,m);
                        if constexpr (slopes) {
                            if (still) continue;
                            const M3 K = {v3(v[6],v[7],v[8]),v3(v[7],v[9],v[10]),v3(v[8],v[10],v[11])};
                            const M3 C = {v3(v[12],v[13],v[14]),v3(v[15],v[16],v[17]),v3(v[18],v[19],v[20])};
                            const M3 Dk = {v3(v[21],v[22],v[23]),v3(v[22],v[24],v[25]),v3(v[23],v[25],v[26])};
                            const V fv = K*av+times(C,aw), fw = C*av+Dk*aw;
                            for (int j = 0; j < nj; j++) {
                                V bw; const V bv = column(s,body,e,P,B,j,at,bw);
                                H[i][j] += float(B.sign)*(dot(fv,bv)+dot(fw,bw));
                            }
                        }
                    }
                    continue;
                }
                V da, db, av, aw, bv, bw;                // six coordinates: from the thing to the place between them; one: how it moves that place
                if (ni == 6) da = at-s.kin[I].x; else { av = W.way[z.i].v*float(A.sign); aw = W.way[z.i].w*float(A.sign); }
                if constexpr (slopes) { if (nj == 6) db = at-s.kin[J].x; else { bv = W.way[z.j].v*float(B.sign); bw = W.way[z.j].w*float(B.sign); } }
                if (own && z.i == z.j) {
                    if (ni == 1) r[0] += dot(av, f)+dot(aw, m);
                    else { const V t = m+cross(da, f); const float g = float(A.sign); r[0] += g*f.x; r[1] += g*f.y; r[2] += g*f.z; r[3] += g*t.x; r[4] += g*t.y; r[5] += g*t.z; }
                }
                if constexpr (slopes) {
                    if (still) continue;
                    const M3 K = {v3(v[6], v[7], v[8]), v3(v[7], v[9], v[10]), v3(v[8], v[10], v[11])}, C = {v3(v[12], v[13], v[14]), v3(v[15], v[16], v[17]), v3(v[18], v[19], v[20])},
                             D_ = {v3(v[21], v[22], v[23]), v3(v[22], v[24], v[25]), v3(v[23], v[25], v[26])};
                    if (nj == 6) {
                        // push and turn at the place, per unit of each coordinate of J
                        const M3 fw = flip(C)-behind(K, db), tw = D_-behind(C, db); const float g = float(B.sign);
                        if (ni == 6) {
                            const M3 wv = C+before(da, K), ww = tw+before(da, fw); const float h_ = g*float(A.sign);
                            const V *q[4] = {&K.a, &fw.a, &wv.a, &ww.a};
                            for (int i = 0; i < 3; i++) {
                                H[i][0] += h_*q[0][i].x; H[i][1] += h_*q[0][i].y; H[i][2] += h_*q[0][i].z; H[i][3] += h_*q[1][i].x; H[i][4] += h_*q[1][i].y; H[i][5] += h_*q[1][i].z;
                                H[i+3][0] += h_*q[2][i].x; H[i+3][1] += h_*q[2][i].y; H[i+3][2] += h_*q[2][i].z; H[i+3][3] += h_*q[3][i].x; H[i+3][4] += h_*q[3][i].y; H[i+3][5] += h_*q[3][i].z;
                            }
                        } else {
                            const V x = times(K, av)+times(C, aw), y = times(fw, av)+times(tw, aw);
                            H[0][0] += g*x.x; H[0][1] += g*x.y; H[0][2] += g*x.z; H[0][3] += g*y.x; H[0][4] += g*y.y; H[0][5] += g*y.z;
                        }
                    } else {
                        const V x = K*bv+times(C, bw), y = C*bv+D_*bw;
                        if (ni == 1) H[0][0] += dot(av, x)+dot(aw, y);
                        else { const V u = y+cross(da, x); const float g = float(A.sign); H[0][0] += g*x.x; H[1][0] += g*x.y; H[2][0] += g*x.z; H[3][0] += g*u.x; H[4][0] += g*u.y; H[5][0] += g*u.z; }
                    }
                }
            }
            if (own) {
                if (still) { if constexpr (slopes) H[0][0] = 1; W.held[I] = r[0]; r[0] = 0; }
                for (int i = 0; i < 6; i++) { W.r[I][i] = r[i]; if (copy_d) W.d[I][i] = r[i]; }
            }
            if constexpr (slopes) for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) W.block[b][6*i+j] = H[i][j];
        }
        sync128();
        // Screen the seven stops of each arm in parallel, then accumulate
        // the active ones in joint order to preserve the rounding order.
        static_assert(7*MAX_HAND <= 32);
        if (arms) {
            unsigned stops = 0;
            for (int base = 0; base < 7*arms; base += WARP) {
                const int u = base+lane;
                bool active = false;
                if (u < 7*arms) {
                    const int g = u/7, i = u%7;
                    const ArmStop &l = W.limit[g][i]; float K;
                    const float j = limit(l,rate(g,i,W.x),slopes ? share : 0,K)-l.old;
                    active = j != 0 || K != 0;
                }
                stops |= __ballot_sync(~0u, active) << base;
            }
            if (stops) {
                for (int g = tid; g < arms; g += THREADS) {
                    const int hand = P.hand[g], elbow = P.link[g*LINKS];
                    const int cross_block = max(int(W.where[hand][elbow]),int(W.where[elbow][hand]));
                    for (unsigned bits = (stops>>(7*g))&127; bits; bits &= bits-1) {
                        const int i = __ffs(bits)-1;
                        const ArmStop &l = W.limit[g][i]; float K;
                        const float j = limit(l,rate(g,i,W.x),slopes ? share : 0,K)-l.old;
                        const ArmEnv &arm = e.arm[g];
                        const V a = arm.by[i], b = arm.turn[i]; const float n = arm.null[i];
                        const float J[6] = {a.x,a.y,a.z,b.x,b.y,b.z};
                        W.r[elbow][0] += n*j; if (copy_d) W.d[elbow][0] += n*j;
                        if constexpr (slopes) W.block[W.where[elbow][elbow]][0] += K*n*n;
                        for (int u = 0; u < 6; u++) {
                            W.r[hand][u] += J[u]*j; if (copy_d) W.d[hand][u] += J[u]*j;
                            if constexpr (slopes) {
                                W.block[cross_block][W.at[cross_block].i == hand ? 6*u : u] += K*J[u]*n;
                                for (int v = 0; v < 6; v++) W.block[W.where[hand][hand]][6*u+v] += K*J[u]*J[v];
                            }
                        }
                    }
                }
                sync128();
            }
        }
    };
    // Nearly the same happens in every step: it begins with what the last solution of this kind has changed.
    if (like) {
        for (int b = tid; b < nb; b += THREADS) W.gone[b] = where_to(b);
        sync128();
        for (int c = tid; c < nc; c += THREADS) {
            const int i = W.mine[c]; const Row &r = s.row[i]; Touching &t = W.touch[c]; const Twist &A = W.gone[r.a], &B = W.gone[r.b];
            const V u = A.v+cross(A.w, r.ra)-B.v-cross(B.w, r.rb), sv = cross(r.n, r.t), j = W.dj[kind][i];
            t.u += v3(dot(u, r.n), dot(u, r.t), dot(u, sv)); t.lam += v3(dot(j, r.n), dot(j, r.t), dot(j, sv)); t.n = t.lam.x = fmaxf(t.lam.x, 0);
            t.rad = patch_rad(t.patch, t.n);
            t.w += dot(r.n,A.w-B.w);
            const float spin = dot(r.n,W.dt[kind][i]);
            t.spin += spin;
            if (roll && W.roll[c].Rw > 0) { W.roll[c].w += A.w-B.w; W.roll[c].lam += W.dt[kind][i]-r.n*spin; }
        }
        for (int k = tid; k < W.nclamp; k += THREADS) { Clamp &c = W.clamp[k]; const Span &z = W.span[c.elem]; c.v += dot(c.axis, W.gone[z.a].w-W.gone[z.b].w); c.lam = clamp(W.wind[kind][c.pair], c.lo, c.hi); }
    }
    sync128();
    bool good = false, even_out = false; float before = 1e9f, accepted_share = 0;
    // Multipliers only change at the end of a completed inner solve. If
    // Newton runs out of steps in the next solve, restore the matching
    // velocities too. Otherwise the mismatch becomes a spurious impulse
    // in s.owe, especially large when static friction changes direction.
    auto checkpoint = [&](bool restore) {
        for (int k = tid; k < W.n; k += THREADS) {
            const int m = W.who[k];
            for (int i = 0; i < 6; i++) {
                if (restore) W.x[m][i] = W.accepted[m][i];
                else W.accepted[m][i] = W.x[m][i];
            }
        }
        for (int b = tid; b < nb; b += THREADS) {
            if (restore) W.gone[b] = W.accepted_twist[b];
            else W.accepted_twist[b] = W.gone[b];
        }
        for (int k = tid; k < W.nclamp; k += THREADS) {
            if (restore) W.clamp[k].v = W.spin[k];
            else W.spin[k] = W.clamp[k].v;
        }
        for (int k = tid; k < W.n; k += THREADS) if (const int m = W.who[k]; W.free[m] == 1 && W.joint[m].R > 0) {
            Joint &q = W.joint[m];
            if (restore) q.v = q.saved;
            else q.saved = q.v;
        }
        if (small || large) soft_checkpoint_dev(ctx, restore);
        sync128();
    };
    auto linearize = [&](auto slopes_tag, bool start) {
        constexpr bool slopes = decltype(slopes_tag)::value;
        gather(slopes_tag);
        if (!coupled) return;
        ext_iter_reset(&ext);
        if (s.mechanisms) { mech_linearize(ctx, slopes, share, start); sync128(); }
        if (ctx.cord) { cord_linearize(ctx, slopes, share, start); sync128(); }
        if (small) { small_linearize(ctx, slopes, share, start); sync128(); }
        if (large) { large_linearize(ctx, slopes, share, start); sync128(); }
    };
    float accepted_disk_error = 1e10f;
    float previous_error = 1e10f, relax = 1.f;
    // Only a rejected solution gets the longer line and friction searches.
    // Stopping at the far side of an unresolved bend can repeat the same
    // Newton step indefinitely when an axis switches from rolling to stuck.
    // A change of contact on a coupled net can leave the last accepted
    // state well behind the current trial. Allow it to rebalance before
    // the terminal friction-disk pass, keeping the same stopping tests.
    const int newton = large && retry ? 3*NEWTON : NEWTON;
    const int budget = newton+(retry ? 5*DISK_STEPS : DISK_STEPS);
    float plateau = 0, last_share = 0;
    int stagnant = 0;
    for (int step = 0; step < budget && !good; step++) {
        linearize(std::true_type{}, step == 0);
        if (large) {
            for (int q = tid; q < 36*W.nblock; q += THREADS) W.pcgA[q/36][q%36] = W.block[q/36][q%36];
            sync128();
            large_precond_rigid(ctx);
        }
        float sums[3] = {}, &dd = sums[0], &dx = sums[1], &fall = sums[2];
        if (coupled) {
            for (int k = tid; k < W.n; k += THREADS) { const int m = W.who[k]; for (int i = 0; i < 6; i++) W.d[m][i] = W.r[m][i]; }
            sync128();
        }
        whole_factor(W);
        if (large) { large_coupled_step(ctx); sync128(); }
        if (small) { small_coupled_step(ctx); sync128(); }
        if (ctx.cord) { cord_coupled_step(ctx); sync128(); }
        // How that moves every body, and every contact.
        for (int k = tid; k < W.n; k += THREADS) {
            const int m = W.who[k]; float y[6]; heavy(m, W.d[m], y);
            for (int i = 0; i < 6; i++) { dd += y[i]*W.d[m][i]; dx += y[i]*W.x[m][i]-s.owe[m][i]*W.d[m][i]; fall += W.d[m][i]*W.r[m][i]; }
        }
        for (int b = tid; b < nb; b += THREADS) W.goes[b] = where_to(b);
        sync128();
        if (tied) for (int k = W.nspan+tid; k < W.nelem; k += THREADS) { const int b = W.span[k].a; V f, t; weigh(k, W.goes[b].v, W.goes[b].w, f, t); dd += dot(f, W.goes[b].v)+dot(t, W.goes[b].w); dx += dot(f, W.gone[b].v)+dot(t, W.gone[b].w); }
        for (int c = tid; c < nc; c += THREADS) {
            const Row &r = s.row[W.mine[c]]; Touching &t = W.touch[c]; const Twist &A = W.goes[r.a], &B = W.goes[r.b];
            const V u = A.v+cross(A.w, r.ra)-B.v-cross(B.w, r.rb);
            t.du = v3(dot(u, r.n), dot(u, r.t), dot(u, cross(r.n, r.t)));
            t.dw = dot(r.n,A.w-B.w);
            if (roll) W.roll[c].dw = A.w-B.w;
        }
        for (int k = tid; k < W.nclamp; k += THREADS) { Clamp &c = W.clamp[k]; const Span &z = W.span[c.elem]; c.dv = dot(c.axis, W.goes[z.a].w-W.goes[z.b].w); }
        total(sums);
        if (coupled) fall += ext.fall;
        V pj = v3(0), upd_j = v3(0); float pspin = 0, upd_spin = 0;
        for (int u = tid; u < 7*arms; u += THREADS) { const int g = u/7, i = u%7; W.limit[g][i].x = rate(g,i,W.x); W.limit[g][i].d = rate(g,i,W.d); }
        float4 *pcache = (float4 *)W.other;
        // How steep the function still is at a share a of the step: 0 at its lowest place along it.
        auto steep = [&](float a) {
            float q_[1] = {}, &x = q_[0];
            for (int c = tid; c < nc; c += THREADS) {
                const Touching &t = W.touch[c];
                const Answer p = law<false>(t, t.u+t.du*a, t.w+t.dw*a, share);
                if (c == tid) { pj = p.j; pspin = p.spin; }
                const Answer &o = ocache[c];
                x -= retry ? dot(t.du, p.j-o.j)+t.dw*(p.spin-o.spin)
                           : dot(t.du, p.j-t.j0)+t.dw*(p.spin-t.initial);
                if (roll && W.roll[c].Rw > 0) { const Rolling &q = W.roll[c]; const Row &r = s.row[W.mine[c]]; float d; V k; x -= dot(q.dw, turned(q, q.w+q.dw*a, t.n, r.n, share, d, k)-q.j0); }
            }
            for (int k = tid; k < W.nclamp; k += THREADS) if (const Clamp &c = W.clamp[k]; c.R > 0) { float K; x -= c.dv*(wind(c, c.v+a*c.dv, share, K)-c.old); }
            ONCE if (biased) for (int g = 0; g < P.nhand; g++) {
                const Drive &q = W.drive[g]; const float *o = W.x[q.hand], *d = W.d[q.hand];
                if (!q.hand) continue;
                const V dv = v3(d[0], d[1], d[2]), dw = v3(d[3], d[4], d[5]);
                const Pull p = pull(g, q.v+v3(o[0], o[1], o[2])+dv*a, q.w+v3(o[3], o[4], o[5])+dw*a);
                x -= dot(dv, p.v-q.jv)+dot(dw, p.w-q.jw);
            }
            for (int k = tid; k < W.n; k += THREADS) if (const int m = W.who[k]; W.free[m] == 1) x -= W.d[m][0]*bend(m, a*W.d[m][0], share).j;
            for (int u = tid; u < 7*arms; u += THREADS) {
                const ArmStop &l = W.limit[u/7][u%7]; float K;
                x -= l.d*(limit(l,l.x+a*l.d,share,K)-l.old);
            }
            total(q_);
            const float slope = retry ? x+a*dd : x+dx+a*dd;
            if (!coupled) return slope;
            ONCE ext.line_dir_deriv = 0;
            sync128();
            if (s.mechanisms) { mech_steep(ctx, a, share); sync128(); }
            if (large) { large_steep(ctx, a, share); sync128(); }
            if (small) { small_steep(ctx, a, share); sync128(); }
            if (ctx.cord) { cord_steep(ctx, a, share); sync128(); }
            return slope+ext.line_dir_deriv;
        };
        float a = 1, last_a = 1;
        const float near = .1f*fabsf(fall);
        // On retry, remove any constant float32 cancellation offset between
        // steep(0) and -fall so tiny descent steps are not driven to zero.
        const float offset = retry ? steep(0)+fall : 0;
        float p = steep(1)-offset;
        if (p > near) {
            float lo = 0, hi = 1, pl = -fall, ph = p;
            for (int k = 0; k < (retry ? 28 : 12); k++) {
                a = k%3 == 2 ? .5f*(lo+hi) : lo+(hi-lo)*clamp(pl/(pl-ph), .05f, .95f);
                last_a = a;
                p = steep(a)-offset;
                if (fabsf(p) <= near) break;
                if (p > 0) { hi = a; ph = p; } else { lo = a; pl = p; }
            }
            if (fabsf(p) > near) { a = hi; p = ph; }                 // the lowest place is at a bend, where a contact begins to push: just beyond it, so that the next step knows of that contact
        }
        for (int k = tid; k < W.n; k += THREADS) { const int m = W.who[k]; for (int i = 0; i < 6; i++) W.x[m][i] += a*W.d[m][i]; }
        for (int b = tid; b < nb; b += THREADS) { W.gone[b].v += W.goes[b].v*a; W.gone[b].w += W.goes[b].w*a; }
        // How far the pushes are from what the step took them for (off), and the speeds from what the law asks (miss).
        float rough[2] = {}, worst[4] = {}, &off = worst[0], &miss = worst[1], &left = worst[2], &fast = worst[3];
        const bool have_p = a == last_a;
        for (int c = tid; c < nc; c += THREADS) {
            Touching &t = W.touch[c];
            const Answer o = ocache[c];
            t.u += t.du*a; t.w += t.dw*a;
            V p_j; float p_spin;
            if (have_p && c == tid) { p_j = pj; p_spin = pspin; }
            else { const Answer pa = law<false>(t, t.u, t.w, share); p_j = pa.j; p_spin = pa.spin; }
            left = fmaxf(left, len2(t.du)); fast = fmaxf(fast, len2(t.u));
            const float contact_share = fmaxf(share, CONTACT_MISS);
            const float along = o.z.x*t.dw+o.z.y*t.du.y+o.z.z*t.du.z;
            const V guess = o.j-v3(o.dn*t.du.x, o.dt*t.du.y-o.z.y*along, o.dt*t.du.z-o.z.z*along)*a;
            const float err = p_spin-o.spin+a*(o.dw*t.dw-o.z.x*along);
            auto size = [&](V j, float m) {
                return fmaxf(fabsf(m)*t.Rw*(LINEAR_ERROR/ANGULAR_ERROR), fmaxf(fabsf(j.x)*t.Rn,sqrtf(sq(j.y)+sq(j.z))*t.Rt));
            };
            off = fmaxf(off, size(p_j-guess,err)*contact_share);
            rough[0] += (sq(p_j.x-guess.x)*t.Rn+(sq(p_j.y-guess.y)+sq(p_j.z-guess.z))*t.Rt+sq(err)*t.Rw)*contact_share;
            miss = fmaxf(miss, size(p_j-t.lam,p_spin-t.spin)*contact_share);
            V u_j = p_j; float u_spin = p_spin;
            if (p_j.x != t.n) {
                const Answer updated = law<false>(t, t.u, t.w, share, true);
                u_j = updated.j; u_spin = updated.spin;
                const float slip = size(u_j-p_j,u_spin-p_spin);
                miss = fmaxf(miss, slip*contact_share);
                rough[1] += slip;
            }
            if (c == tid) { upd_j = u_j; upd_spin = u_spin; }
            else pcache[c] = {u_j.x, u_j.y, u_j.z, u_spin};
            if (roll && W.roll[c].Rw > 0) {
                Rolling &q = W.roll[c];
                const Row &r = s.row[W.mine[c]];
                if (retry) {
                    // Test the rolling tangent at the frozen load, then the
                    // torque change from projection onto the new load.
                    float d; V z;
                    const V j = turned(q, q.w, t.n, r.n, share, d, z);
                    const V dw = q.dw*a;
                    const V tangent = len2(q.only) > 0 ? q.only*dot(q.only,dw) : dw-r.n*dot(r.n,dw);
                    const V predicted = j-(tangent-z*dot(tangent,z))*d;
                    const V trial = turned(q, q.w+dw, t.n, r.n, share, d, z);
                    const float err = len(predicted-trial), R = q.Rw*fmaxf(share,CONTACT_MISS);
                    off = fmaxf(off,err*R*(LINEAR_ERROR/ANGULAR_ERROR));
                    rough[0] += sq(err)*R;
                    const V updated = turned(q, q.w+dw, p_j.x, r.n, share, d, z);
                    const float revision = len(updated-trial)*q.Rw*(LINEAR_ERROR/ANGULAR_ERROR);
                    rough[1] += revision;
                    miss = fmaxf(miss,revision);
                }
                q.w += q.dw*a;
            }
        }
        for (int k = tid; k < W.n; k += THREADS) if (const int m = W.who[k]; W.free[m] == 1 && W.joint[m].R > 0) {
            Joint &q = W.joint[m]; const float d = a*W.d[m][0], R = q.R*share; const Bend o = bend(m, 0, share);
            // Keep the joint speed like the contact speed. Reconstructing it
            // from a large starting speed plus its opposite loses the small
            // correction at a stop, amplified by 1/share on the next step.
            q.v += d;
            const Bend p = bend(m, 0, share);
            const float by = p.j-o.j+o.K*d, wide = fmaxf(fabsf(p.f-q.lf), fabsf(p.l-q.ll))*R;
            off = fmaxf(off, fabsf(by)*R); miss = fmaxf(miss, wide); rough[0] += sq(by)*R;
        }
        for (int k = tid; k < W.nclamp; k += THREADS) if (Clamp &c = W.clamp[k]; c.R > 0) {
            float K, K1; const float was = wind(c, c.v, share, K), R = c.R*share; c.v += a*c.dv;
            float revision;
            const float by = wind(c, c.v, share, K1)-was+K*a*c.dv, f = clamp_update(c,share,false,&revision);
            off = fmaxf(off, fabsf(by)*R); miss = fmaxf(miss, f); rough[0] += sq(by)*R;
            // Compare the angular speed from moving the friction bound to
            // contact slip at the same fraction of the velocity tolerance.
            rough[1] += revision*(LINEAR_ERROR/ANGULAR_ERROR);
        }
        for (int u = tid; u < 7*arms; u += THREADS) {
            ArmStop &l = W.limit[u/7][u%7];
            const float d = a*l.d, R = l.inv*share;
            float K, K1; const float j = limit(l,l.x+d,share,K1), old = limit(l,l.x,share,K);
            const float err = j-old+K*d; l.j = j;
            off = fmaxf(off, fabsf(err)*R); miss = fmaxf(miss, fabsf(j-l.lam)*R); rough[0] += sq(err)*R;
        }
        if (ctx.cord) { cord_error(ctx, a, share, worst, rough); sync128(); }
        if (small) { small_error(ctx, a, share, worst, rough); sync128(); }
        peak_total(worst, rough);
        const float gap = rough[0]+(a < 1 ? (1-a)*fabsf(fall) : 0);     // no farther is the lowest point, in energy
        if (a < 1) off = fmaxf(off, (1-a)*sqrtf(left));
        // A push is off by 1/share as much, in speed: only so near do all pushes on a thing balance. No nearer than numbers of 24 bits tell speeds apart.
        const float even = SETTLED*share+2e-7f*sqrtf(fmaxf(fast, left));
        bool terminal = step+1 >= newton, refreshed = false;
        const bool last = share <= 1.01f*MISS, exact = off < even;
        // A large mismatch anywhere must never license an unfinished
        // Newton step elsewhere as the next multiplier checkpoint.
        const bool solved = exact || gap < little;
        bool take = solved || (terminal && !accepted_share);
        // A final projection onto the new normal load can unbalance a
        // previously balanced step. Refine that disk at fixed multipliers
        // before committing, retaining the last complete checkpoint.
        if (terminal && step+1 < budget &&
            (solved ? rough[1] : accepted_disk_error) > (retry ? .1f*DISK_ERROR : DISK_ERROR)) {
            if (solved) {
                refreshed = true;
                if ((large || gradual) && rough[1] > .9f*previous_error) relax = fmaxf(.1f,.5f*relax);
                previous_error = rough[1];
                for (int c = tid; c < nc; c += THREADS) {
                    Touching &t = W.touch[c];
                    const float load = c == tid ? upd_j.x : pcache[c].x;
                    if (large || gradual) t.n += relax*(load-t.n);
                    else t.n = retry ? retry_load(t, t.n, load) : load;
                    t.rad = patch_rad(t.patch, t.n);
                }
                for (int k = tid; k < W.nclamp; k += THREADS) {
                    Clamp &c = W.clamp[k];
                    if (c.load > 0) { c.hi = clamp_bound(c); c.lo = -c.hi; }
                }
                if (ctx.cord) cord_refresh(ctx);
                if (small) small_refresh(ctx, share, gradual, relax);
            }
            terminal = take = false;
        }
        if (take) accepted_disk_error = rough[1];
        if (terminal && !take) {
            checkpoint(true);
            share = accepted_share;
            break;
        }
        if (take) for (int c = tid; c < nc; c += THREADS) {
            Touching &t = W.touch[c];
            V uj; float us;
            if (c == tid) { uj = upd_j; us = upd_spin; }
            else { const float4 pc = pcache[c]; uj = v3(pc.x, pc.y, pc.z); us = pc.w; }
            if (uj.x != t.n) { t.n = uj.x; t.rad = patch_rad(t.patch, t.n); }
            if (roll && W.roll[c].Rw > 0) { const Row &r = s.row[W.mine[c]]; Rolling &q = W.roll[c]; float d; V k; q.lam = turned(q, q.w, t.n, r.n, share, d, k); }
            t.lam = uj; t.spin = us;
        }
        if (take) for (int u = tid; u < 7*arms; u += THREADS) W.limit[u/7][u%7].lam = W.limit[u/7][u%7].j;
        if (take) for (int k = tid; k < W.n; k += THREADS) if (const int m = W.who[k]; W.free[m] == 1) { const Bend p = bend(m, 0, share); W.joint[m].lf = p.f; W.joint[m].ll = p.l; }
        if (take) for (int k = tid; k < W.nclamp; k += THREADS) if (Clamp &c = W.clamp[k]; c.R > 0) clamp_update(c,share,true);
        if (coupled) {
            ONCE ext.max_res = 0;
            sync128();
            if (s.mechanisms) { mech_advance(ctx, a, share, take); sync128(); }
            if (large) { large_advance(ctx, a, share, take); sync128(); }
            if (small) { small_advance(ctx, a, share, take); sync128(); }
            if (ctx.cord) { cord_advance(ctx, a, share, take); sync128(); }
            miss = fmaxf(miss, ext.max_res);
        }
        good = take && miss < (biased ? HOLDS : SETTLED) && rough[1] <= (retry ? .1f*DISK_ERROR : DISK_ERROR) && (exact || gap < little);          // (the speeds of the second kind of solution carry nothing on)
        // A small step need not balance a stiff sheet. Before accepting
        // convergence, re-evaluate the actual contact and material forces.
        const bool tiny = large && !good && take && solved && last &&
                          rough[1] <= DISK_ERROR && a < .02f && a*miss < .1f*HOLDS;
        if (large && (good || tiny)) {
            linearize(std::false_type{}, false);
            good = good && ext.max_res < HOLDS;
        }
        // Four rounds at one penalty, too short to change kinetic energy
        // by one float epsilon, with no appreciable residual decrease.
        // Keep the completed velocity/multiplier pair and report SOLVE_LIMIT.
        // Final force and rigid checks below can still reject the state.
        if (tiny && ext.max_res < HOLDS && a*fmaxf(fabsf(fall),fabsf(p)) <= ext.mesh_roundoff) {
            if (!stagnant || share != last_share || ext.max_res < .98f*plateau) {
                stagnant = 0;
                plateau = ext.max_res;
                last_share = share;
            }
            if (++stagnant == 4) { sync128(); break; }
        } else stagnant = 0;
        if (good && exact && rough[1] == 0) even_out = true;
        if (terminal) { sync128(); break; }
        if (!good) {
            if (!step && !take) share = SOFT_MISS;
            else if (take) {
                checkpoint(false);
                accepted_share = share;
                share = last && miss > .5f*before ? fmaxf(LEAST_MISS, share*.1f) : last ? share : fmaxf(MISS, share*.1f);
                // Tightening a penalty while the friction bound is still
                // moving can amplify a load reversal. Let the disk settle
                // before tightening, also on the first coupled net solve.
                if ((large || gradual) && rough[1] > DISK_ERROR) share = fmaxf(share,.03f);
                before = last ? miss : 1e9f;
            }
        }
        if (take || coupled || refreshed) sync128();
    }
    // Check the actual accepted impulses before writing to the environment.
    // Restart before post_substep commits any extension state.
    if (!large || !good) linearize(std::false_type{}, false);
    if (tied) {
        for (int k = tid; k < W.n; k += THREADS) {
            const int m = W.who[k];
            if (is_extra_mover(m)) continue;
            const Body &b = body[m];
            if (b.tie && b.tie == b.root) tie_residual(W, e.tie+b.root-1, b.many);
        }
        sync128();
    }
    float failed[3] = {}, ids[2] = {};
    for (int k = tid; k < W.n; k += THREADS) {
        const int m = W.who[k];
        const float2 d = residual(s, body, m);
        const float v = isfinite(d.x) ? d.x : INFINITY, w = isfinite(d.y) ? d.y : INFINITY;
        if (v > failed[1]) { failed[1] = v; ids[0] = m; }
        if (w > failed[2]) { failed[2] = w; ids[1] = m; }
        if (v > LINEAR_ERROR || w > ANGULAR_ERROR) failed[0] = 1;
    }
    const float v = failed[1], w = failed[2];
    peak(failed);
    // Give a net left out of balance the same retry and refinement
    // machinery as the rigid part. Preserve the rigid peak's units and ID.
    if (large && !(ext.max_res < HOLDS)) {
        if (!gradual) return false;
        if (!(ext.max_res <= LINEAR_ERROR)) failed[0] = 1;
    }
    if (failed[0] && !gradual) return false;
    // Only committed solves count. Recover the winning mover indices
    // deterministically, and only when a run maximum actually changes.
    Diag &diag = *e.diag;
    if (failed[1] > diag.peak[0][0] || failed[2] > diag.peak[1][0]) {
        if (v != failed[1]) ids[0] = 0;
        if (w != failed[2]) ids[1] = 0;
        peak(ids);
        ONCE for (int i = 0; i < 2; ++i) if (failed[i+1] > diag.peak[i][0]) {
            diag.peak[i][0] = failed[i+1];
            diag.peak[i][1] = ids[i];
            diag.peak[i][2] = float(diag.tick);
        }
    }
    ONCE {
        if (failed[0]) atomicOr(&s.overflow, SOLVE_FAILED);
        else if (!(s.overflow & SOLVE_FAILED)) {
            if (!good) atomicOr(&s.overflow, SOLVE_LIMIT);
            if (retry) atomicOr(&s.overflow, SOLVE_RECOVERED);
        }
    }
    ONCE if (biased) for (int g = 0; g < P.nhand; g++) {
        const Drive &q = W.drive[g]; const float *o = W.x[q.hand]; Grip &z = e.grip[g];
        if (!q.hand) continue;
        const Pull p = pull(g, q.v+v3(o[0], o[1], o[2]), q.w+v3(o[3], o[4], o[5]));
        z.js = p.v; z.jw = p.w;
    }
    for (int u = tid; u < 7*arms; u += THREADS) e.arm[u/7].end[u%7] = W.limit[u/7][u%7].lam;
    sync128();
    if (small) { small_post_substep(ctx); sync128(); }
    if (ctx.cord) { cord_post_substep(ctx); sync128(); }
    if (s.mechanisms) { mech_post_substep(ctx); sync128(); }
    for (int c = tid; c < nc; c += THREADS) {
        const Touching &t = W.touch[c]; const int i = W.mine[c]; Row &r = s.row[i];
        r.jn = t.lam.x; r.jt = t.lam.y; r.js = t.lam.z;
        r.spin = t.spin;
        if (roll && W.roll[c].Rw > 0) e.turn[i] = W.roll[c].lam;
        if (!again) {
            const V j = t.lam-t.j0;
            W.dj[kind][i] = r.n*j.x+r.t*j.y+cross(r.n, r.t)*j.z;
            W.dt[kind][i] = r.n*(t.spin-t.initial)+(roll && W.roll[c].Rw > 0 ? W.roll[c].lam-W.roll[c].j0 : v3(0));
        }
    }
    for (int k = tid; k < W.nclamp; k += THREADS) if (const Clamp &c = W.clamp[k]; c.R > 0) { float K; e.twist[c.pair] = wind(c, c.v, 0, K); if (!again) W.wind[kind][c.pair] = c.lam; }
    if (!again) {
        for (int b = tid; b < nb; b += THREADS) if (W.where[b][b] < 0) { for (int i = 0; i < 6; i++) W.dx[kind][b][i] = 0; W.ends[kind][b][0] = W.ends[kind][b][1] = 0; }
        ONCE W.like[kind] = true;
    }
    for (int k = tid; k < W.n; k += THREADS) {
        const int m = W.who[k];
        for (int i = 0; i < 6; i++) { s.owe[m][i] = even_out ? 0 : W.r[m][i]; if (!again) W.dx[kind][m][i] = W.x[m][i]; }
        if (is_extra_mover(m)) continue;
        const Body &z = body[m];
        if (const Joint &q = W.joint[m]; W.free[m] == 1 && q.R > 0) {
            const float v = q.v; if (!again) { W.ends[kind][m][0] = q.lf; W.ends[kind][m][1] = q.ll; }
            if (z.kind == LINK) {
                int g = 0;
                while (P.link[LINKS*g] != m) g++;
                s.swing[g] = v;
                if (biased) e.arm[g].push = clamp(q.turn-q.less*v, -q.most, q.most);
                continue;
            }
            if (z.kind != GRIPPER) { e.dyn[m].jf = q.lf-q.drag*v+clamp(q.turn-q.less*v, -q.most, q.most); e.dyn[m].jl = q.ll; }
            else { s.u.turn.met[z.hand] = q.ll; if (biased) { const float K = s.mg/(s.ig*P.invm_gap), cap = P.max_pinch*h; const Servo &y = s.u.turn.servo[z.hand]; e.grip[z.hand].jg = clamp((y.gapspeed+s.bg*(y.gapgoal-e.grip[z.hand].gap)-v)*K, -cap, cap); } }
        } else if (!again) { W.ends[kind][m][0] = W.ends[kind][m][1] = 0; }
        if (z.kind == GRIPPER) { if (m == P.hand[z.hand]) { s.hv[z.hand] += W.gone[m].v; s.hw[z.hand] += W.gone[m].w; } else s.gapv[z.hand] += W.x[m][0]; continue; }
        s.kin[m].v += W.gone[m].v; s.kin[m].w += W.gone[m].w;
        if (tied && stuck(body, e, m)) e.dyn[m].jf -= W.held[m];
    }
    sync128();
    return true;
}
