#include "tick_state.h"
#include "geom_helpers.h"
#include "soft.h"
#include "thread_axis.h"
#include "rigid_bvh.h"

// How many loose things carry the one that is farthest from everything that is held or stands fast.
__device__ __noinline__ int stacked(const Shared &s, const EnvView &e, int nb) {
    auto near_c = [&](int i) {
        const Row &r = s.row[i];
        if (s.bkind[r.a] != FREE || s.bkind[r.b] != FREE) return false;
        return r.jn > 0 || dot(r.n, s.pose[r.a]*e.meta[i].la-s.pose[r.b]*e.meta[i].lb) < 1e-5f;
    };
    int n = 0;
    for (int i = 0; i < s.nrow && !n; i++) n += near_c(i);
    if (!n) return 0;
    uint8_t far[MAX_BODY];
    for (int b = 0; b < nb; b++) far[b] = s.bkind[b] == FREE ? 0 : 1;
    for (int i = 0; i < s.nrow; i++) {
        const Row &r = s.row[i]; const bool a = s.bkind[r.a] == FREE, b = s.bkind[r.b] == FREE;
        if (a != b && (r.jn > 0 || dot(r.n, s.pose[r.a]*e.meta[i].la-s.pose[r.b]*e.meta[i].lb) < 1e-5f)) far[a ? r.a : r.b] = 2;
    }
    int most = 0;
    for (bool more = true; more;) {
        more = false;
        for (int i = 0; i < s.nrow; i++) if (near_c(i)) {
            uint8_t &a = far[s.row[i].a], &b = far[s.row[i].b];
            if (a && (!b || b > a+1)) { b = a+1; more = true; } else if (b && (!a || a > b+1)) { a = b+1; more = true; }
        }
    }
    for (int b = 0; b < nb; b++) most = max(most, far[b]-1);
    if (most >= STACK_OF) return most;
    float load[MAX_BODY];
    for (int b = 0; b < nb; b++) load[b] = s.bkind[b] == FREE ? 1/s.kin[b].invm : 0;
    for (int k = most+1; k > 2; k--) for (int i = 0; i < s.nrow; i++) if (near_c(i)) {
        const Row &r = s.row[i]; const int up = far[r.a] > far[r.b] ? r.a : r.b, low = r.a+r.b-up; const float own = 1/s.kin[low].invm;
        if (far[up] != k || far[low] != k-1) continue;
        if (load[up] > LOAD*own) return STACK_OF;
        load[low] = max(load[low], own+load[up]);
    }
    return most;
}

namespace {
#include "contact_selection.h"
#include "rigid_narrow.h"
}

__device__ __noinline__ void rigid_search_phase(Shared &s, const World &w, const Body *body, const Pass *pass, int npass, EnvView &e, const Pose *last_poses,
                                                Raw *raw, Job *work, Item *items, const Params &P, const uint8_t *tri_cmask, const uint8_t *node_cmask,
                                                const Soft *soft_all, int sub, int searches, bool roll) {
    const int tid = threadIdx.x, nb = w.nb;
    auto margin = [&](const Pass &q) {
        if (soft_all && soft_all->bank.clear && q.room == MAX_ITEM) return .00125f;
        return SKIN;
    };
    ONCE {
        s.next = s.nwork = s.nedge = s.nraw = 0; s.any = false; s.nlive = 0;
        Mask sm{};
        const float dt_s = P.dt/searches;
        if (*e.prev_valid) {
            for (int b = 0; b < nb; b++) {
                const uint8_t bk = s.bkind[b];
                if (bk == STATIC) { sm.add(b); continue; }
                if (bk == CABLE || bk == GRIPPER || bk == LINK) continue;
                const Pose &cur = s.pose[b], &old = e.prev_pose[b];
                const Q dq = cur.q*conj(old.q);
                const float ang = 2.f*len(v3(dq.x, dq.y, dq.z));
                const float dm = len(cur*w.body[b].c-old*w.body[b].c)+ang*(w.body[b].r+SKIN);
                const float vm = s.quick[b]*dt_s;
                if (dm < 5e-6f && vm < 2e-6f) sm.add(b);
                else e.prev_pose[b] = cur;
            }
        } else {
            for (int b = 0; b < nb; b++) { e.prev_pose[b] = s.pose[b]; e.tick_pose[b] = s.pose[b]; }
            *e.prev_valid = 1;
        }
        s.still_mask = sm;
    }
    sync128();
    for (int p = tid; p < npass; p += THREADS) {
        const Pose &a = s.pose[pass[p].a], &b = s.pose[pass[p].b];
        const BodyMesh &A = w.body[pass[p].a], &B = w.body[pass[p].b];
        Pose rel = {inv(b, a.p), conj(b.q)*a.q};
        const Pose old = e.list[p].rel;
        float m;
        Q turned = rel.q*conj(old.q);
        float angle = 2*len(v3(turned.x, turned.y, turned.z));
        if (A.r < B.r) m = len(rel*A.c-old*A.c)+angle*(A.r+SKIN);
        else m = len(inv(rel, B.c)-inv(old, B.c))+angle*(B.r+SKIN);
        s.moved_p[p] = m; s.count[p] = e.list[p].n;
        const int a0 = pass[p].a, b0 = pass[p].b;
        const float pad = !a0 || !b0 || robot_b(body, a0) || robot_b(body, b0) || s.bkind[a0] == CABLE || s.bkind[b0] == CABLE
                        ? .0005f : P.rigid_margin;
        s.reach_p[p] = fminf(pad+1.2f*P.dt/searches*(s.quick[a0]+s.quick[b0]), .95f*SKIN);
        const Pass qp = pass[p];
        if (body[qp.a].pitch != 0 && body[qp.a].pitch == -body[qp.b].pitch) {
            const bool threaded = screw_contacts_dev(s,raw,qp,body,e.groove[qp.pair]);
            const int nut_i = body[qp.a].pitch < 0 ? qp.a : qp.b;
            const Body &nut = body[nut_i], &stud = body[nut_i == qp.a ? qp.b : qp.a];
            // Explicit bearings supply their own elastic contact ring. Only metric
            // recessed inserts (nut.face_z < 0) need the mesh pass outside the thread
            // band and bearing seat for counterbore and smooth-bore guidance.
            if (threaded && stud.bearing > 0 && (stud.depth > 0 || nut.face_z >= 0)) {
                s.moved_p[p] = 1e10f; s.count[p] = 0; continue;
            }
            if (threaded != e.list[p].shoulder) e.list[p].n = -1;
            e.list[p].shoulder = threaded;
        }
        const float keep_m = e.list[p].n == 0 && e.list[p].clear > 0 ? e.list[p].clear : fminf(margin(qp), .3f*SKIN);
        const bool stale = e.list[p].n < 0 || m+s.reach_p[p] > keep_m;
        if (stale) { s.any = true; s.moved_p[p] = -1; s.count[p] = 0; e.list[p].rel = rel; e.list[p].clear = 0; }
        if (!(len2(rel.p) < 1e12f && fabsf(rel.q.x+rel.q.y+rel.q.z+rel.q.w) < 1e3f)) { s.moved_p[p] = 0; s.count[p] = 0; e.list[p].n = -1; e.list[p].clear = 0; }
    }
    sync128();
    if (s.any) {
        for (int p = tid; p < npass; p += THREADS) {
            if (s.moved_p[p] >= 0) continue;
            const Pass qp = pass[p];
            const BodyMesh &A = w.body[qp.a], &B = w.body[qp.b];
            const float skin = SKIN+(deepest_p(body, P, qp)-DEPTH);
            if (qp.a && qp.b) {
                const float sep = len(inv(s.pose[qp.b], s.pose[qp.a]*A.c)-B.c)-(A.r+B.r);
                if (sep > skin) { e.list[p].clear = sep; continue; }
            } else {
                const int dyn = qp.a ? qp.a : qp.b;
                const BodyMesh &M = w.body[dyn];
                const V at = qp.a ? e.list[p].rel*M.c : inv(e.list[p].rel, M.c);
                const float d = bvh_dist(w, w.body[0].root, at, M.r+skin+.15f)-M.r;
                if (d > skin) { e.list[p].clear = d; continue; }
            }
            s.live[atomicAdd(&s.nlive, 1)] = p;
        }
        sync128();
        const int nloop = s.nlive;
        for (int l = 0; l < nloop; l++) if (const int p = s.live[l]; s.moved_p[p] < 0) {
            const Pass qp = pass[p];
            const BodyMesh &A = w.body[qp.a], &B = w.body[qp.b];
            const Pose &a = s.pose[qp.a], &b = s.pose[qp.b];
            const float skin = SKIN+(deepest_p(body, P, qp)-DEPTH);
            V back = inv(a, b*B.c);
            for (int i = tid; i < A.nclusters; i += THREADS) {
                const Cluster &c = w.cluster[A.cluster0+i];
                if (qp.b && len(c.c-back) > c.r+B.r+skin) continue;
                int k = atomicAdd(&s.nwork, 1);
                if (k < s.max_work) work[k] = Job(p)<<SHIFT | (A.cluster0+i); else s.overflow |= 1;
            }
        }
        sync128();
        const int n = min(s.nwork, s.max_work);
        for (int i; (i = atomicAdd(&s.next, 1)) < n;) {
            const int p = int(work[i]>>SHIFT);
            const Pass q = pass[p];
            const Cluster &c = w.cluster[work[i]&WHICH];
            const int root = w.body[q.b].root;
            const Pose rel = e.list[p].rel;
            const float down = deepest_p(body, P, q), skin = SKIN+(down-DEPTH);
            const float ahead = fmaxf(margin(q), s.reach_p[p]+1e-7f);
            if (!near_surface(w, root, rel*c.c, c.r+skin)) continue;
            auto keep_it = [&](int id, float bound) {
                int k = atomicAdd(&s.count[p], 1);
                if (k < q.room) items[q.item0+k] = {id, bound}; else s.overflow |= 8;
            };
            const BodyMesh &B = w.body[q.b];
            const float b_lim2 = sq(B.r+skin);
            for (int j = c.v0; j < c.v0+c.nv; j++) {
                const Vert &x = w.vert[w.vlist[j]];
                if (e.list[p].shoulder && in_thread(s,body,q.a,q.b,x.p,-.35f*SKIN)) continue;
                V y, nn, at = rel*x.p; float sep = 1e9f;
                if (q.b && len2(at-B.c) >= b_lim2) continue;
                find_facing_surface(w, root, at, rot(rel.q, x.n), skin, y, nn, sep, .3f);
                if (sep > -skin && sep < ahead) keep_it(w.vlist[j], fmaxf(0, sep));
            }
            if (q.edges && node_cmask[root]) for (int j = c.e0; j < c.e0+c.ne; j++) {
                const Edge &x = w.edge[w.elist[j]];
                if (e.list[p].shoulder && in_thread(s,body,q.a,q.b,x.a,-.35f*SKIN) && in_thread(s,body,q.a,q.b,x.b,-.35f*SKIN)) continue;
                V p0 = rel*x.a, p1 = rel*x.b, lo = vmin(p0, p1), hi = vmax(p0, p1);
                float best = SKIN*SKIN;
                int stack[STACK], top = 0;
                stack[top++] = root;
                while (top) {
                    const int nid = stack[--top];
                    const Node &k = w.node[nid];
                    const uint8_t nm = node_cmask[nid];
                    for (int g = 0; g < 4; g++) if (nm & (1u << g)) {
                        V d = v3(fmaxf(0, fmaxf(k.lo[0][g]-hi.x, lo.x-k.hi[0][g])), fmaxf(0, fmaxf(k.lo[1][g]-hi.y, lo.y-k.hi[1][g])),
                                 fmaxf(0, fmaxf(k.lo[2][g]-hi.z, lo.z-k.hi[2][g])));
                        float z = len2(d);
                        if (z >= best) continue;
                        if (!k.count[g]) { if (top < STACK) stack[top++] = k.child[g]; continue; }
                        for (int f = k.child[g], ef = f+k.count[g]; f < ef; f++) {
                            if (!tri_cmask[f]) continue;
                            const Tri &t = w.tri[f];
                            const V up = cross(t.e1, t.e2);
                            const float u0 = dot(up, p0-t.a), u1 = dot(up, p1-t.a);
                            if (u0*u1 <= 0.f) { best = z; break; }
                            const float far = fminf(fabsf(u0), fabsf(u1))*rsqrtf(len2(up))-(DEPTH+1e-4f);
                            if (far <= 0.f) { best = z; break; }
                            best = fminf(best, fmaxf(z, far*far));
                            if (best <= z) break;
                        }
                    }
                }
                if (best < SKIN*SKIN) keep_it(~w.elist[j], sqrtf(best));
            }
        }
        sync128();
        for (int p = tid; p < npass; p += THREADS) { s.count[p] = min(s.count[p], pass[p].room); e.list[p].n = s.count[p]; }
        sync128();
        ONCE { s.next = s.nwork = 0; }
        sync128();
    }
    ONCE s.nlive = 0;
    sync128();
    for (int p = tid; p < npass; p += THREADS)
        if ((s.count[p] > 0 || s.moved_p[p] == 1e10f) && !s.still_mask.both(pass[p].a, pass[p].b))
            s.live[atomicAdd(&s.nlive, 1)] = p;
    sync128();
    const int nloop = s.nlive;
    for (int l = 0; l < nloop; l++) {
        const int p = s.live[l];
        const Pass qp = pass[p];
        if (s.still_mask.both(qp.a, qp.b)) continue;
        if (s.moved_p[p] == 1e10f) { if (!tid) e.list[p].n = -1; continue; }
        const float limit = s.reach_p[p]+fmaxf(s.moved_p[p], 0.f);
        const int n = s.count[p];
        for (int i = tid; i < n; i += THREADS) {
            const Item it = items[qp.item0+i];
            if (it.bound > limit) continue;
            if (it.id >= 0) { int k = atomicAdd(&s.nwork, 1); if (k < s.max_work/2) work[k] = Job(p)<<SHIFT | it.id; else s.overflow |= 1; }
            else { int k = atomicAdd(&s.nedge, 1); if (k < s.max_work/2) work[s.max_work-1-k] = Job(p)<<SHIFT | ~it.id; else s.overflow |= 1; }
        }
    }
    sync128();
    const int nv = min(s.nwork, s.max_work/2), ne = min(s.nedge, s.max_work/2);
    if (nv) narrow_vertices(s, w, body, pass, e, last_poses, work, raw, P, nv, sub, searches);
    sync128();
    ONCE s.next = 0;
    sync128();
    if (ne) narrow_edges(s, w, body, pass, e, last_poses, work, raw, P, tri_cmask, node_cmask, ne, sub, searches);
    sync128();
    ONCE {
        if (s.nraw > s.max_raw) s.nraw = s.max_raw;
        if (soft_all && soft_all->npin) shaft_contacts_dev(s, *soft_all, raw, P);
        e.diag->v[RAWS] = fmaxf(e.diag->v[RAWS], s.nraw);
        const int old_n = s.nrow;
        const Mask sm = s.still_mask;
        int kept = 0, nw = 0;
        if (sub == 0) {
            for (int i = 0; i < old_n; i++) {
                const Warm &wi = e.warm[i];
                const RowMeta &mi = e.meta[i];
                const int a = PAIR(mi.pair).a, b = PAIR(mi.pair).b;
                if (sm.both(a, b)) {
                    Row &x = s.row[kept];
                    x = {};
                    x.a = uint8_t(a); x.b = uint8_t(b); x.n = wi.n; x.mu = PAIR(mi.pair).mu;
                    V sv; basis(x.n, x.t, sv);
                    x.spin = wi.spin; x.jn = wi.jn; x.jt = dot(wi.t, x.t); x.js = dot(wi.t, sv);
                    if (kept != i) {
                        e.meta[kept] = mi;
                        if (roll) e.turn[kept] = e.turn[i];
                    }
                    e.warm[i].key = ~0u;
                    kept++;
                }
            }
            s.nold = old_n;
        } else {
            for (int i = 0; i < old_n; i++) {
                const Row &q = s.row[i]; const RowMeta &m = e.meta[i];
                if (sm.both(q.a, q.b)) {
                    if (s.whole) s.whole->was[kept] = short(i);
                    if (kept != i) {
                        s.row[kept] = q;
                        e.meta[kept] = m;
                        if (roll) e.turn[kept] = e.turn[i];
                    }
                    kept++;
                } else {
                    if (s.whole) s.whole->came[nw] = short(i);
                    e.warm[nw++] = {m.la, q.n, q.t*q.jt+cross(q.n, q.t)*q.js, q.jn, m.pair, m.key, m.sep, q.spin};
                }
            }
            s.nold = nw;
        }
        s.nkept = kept;
        s.nrow = kept;
    }
    sync128();
    choose_contacts(s, e, raw, work, P, s.nraw);
    for (int i = tid; i < s.nrow; i += THREADS) {
        Row &x = s.row[i]; const RowMeta &m = e.meta[i];
        if ((m.key>>24) == 0xe5 && e.list[2*m.pair].shoulder)
            x.mu = sqrtf(body[x.a].mu*body[x.b].mu);
        if (i < s.nkept) continue;
        if (roll) e.turn[i] = v3(0);
        V sv; basis(x.n, x.t, sv);
        int best = -1; float d = 9e-6f;
        for (int j = 0; j < s.nold; j++) if (e.warm[j].pair == m.pair && e.warm[j].key != ~0u) {
            float z = e.warm[j].key == m.key ? 0.f : len2(e.warm[j].la-m.la);
            if (dot(e.warm[j].n, x.n) > .8f && z < d) { d = z; best = j; }
        }
        s.same[i] = best;
    }
    sync128();
    ONCE {
        Mask gmask{};
        for (int i = 0; i < s.nrow; i++) {
            Row &x = s.row[i];
            if (s.bkind[x.a] == GRIPPER && s.bkind[x.b] == FREE) gmask.add(x.b);
            else if (s.bkind[x.b] == GRIPPER && s.bkind[x.a] == FREE) gmask.add(x.a);
            if (i < s.nkept) continue;
            const RowMeta &m = e.meta[i];
            int best = s.same[i];
            if (best >= 0 && e.warm[best].key == ~0u) {
                best = -1; float d = 9e-6f;
                for (int j = 0; j < s.nold; j++) if (e.warm[j].pair == m.pair && e.warm[j].key != ~0u) {
                    float z = e.warm[j].key == m.key ? 0.f : len2(e.warm[j].la-m.la);
                    if (dot(e.warm[j].n, x.n) > .8f && z < d) { d = z; best = j; }
                }
            }
            if (best >= 0) {
                Warm &o = e.warm[best];
                V sv = cross(x.n, x.t);
                x.spin = m.radius > 0 ? o.spin : 0; x.jn = o.jn;
                x.jt = dot(o.t, x.t); x.js = dot(o.t, sv);
                o.key = ~0u;
                if (s.whole) s.whole->was[i] = sub ? s.whole->came[best] : short(-1);
            } else if (s.whole) s.whole->was[i] = short(-1);
        }
        s.grip_mask = gmask;
        if (!sub) {
            *e.deep = stacked(s, e, nb) >= STACK_OF ? LINGER : max(0, *e.deep-1);
            if (*e.deep < LINGER) for (int i = 0; i < s.nrow; i++) if (const Body &a = body[s.row[i].a]; a.tie && a.root == body[s.row[i].b].root) *e.deep = LINGER;
            s.deep = *e.deep > 0;
        }
    }
}
