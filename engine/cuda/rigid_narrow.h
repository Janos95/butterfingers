constexpr float LIP = 1e-5f;
D bool over_lip(const World &w, int root, V in, V na, V n, V v) {
    // Since |n - m| <= 2, dot(v, n) < dot(v, m) - 1e-5f is impossible when |v| <= 5e-6.
    if (len2(v) <= 2.5e-11f) return false;
    V q[2], m[2]; float d[2];
    for (int j = beside(w, root, in, na, LIP, n, q, m, d); j-- > 0;) if (d[j] < 1e-6f && dot(m[j], n) < .5f && dot(v, n) < dot(v, m[j])-1e-5f) return !inside_mesh(w, root, in+n*3e-6f);
    return false;
}
// Bundle all 6 probe points into one BVH traversal per ray direction (1-2 traversals instead of 12).
D bool not_deepest(const World &w, int own, V p, V n) {
    constexpr float C6[6] = {1.f, .5f, -.5f, -1.f, -.5f, .5f}, S6[6] = {0.f, .8660254f, .8660254f, 0.f, -.8660254f, -.8660254f};
    const V t = unit(fabsf(n.x) < .6f ? cross(n, v3(1, 0, 0)) : cross(n, v3(0, 1, 0))), u = cross(n, t), base = p-n*(2e-5f/3.f);
    V o[6], olo = base+t*2e-5f, ohi = olo;
    for (int k = 0; k < 6; k++) { o[k] = base+(t*C6[k]+u*S6[k])*2e-5f; olo = vmin(olo, o[k]); ohi = vmax(ohi, o[k]); }
    const V dirs[2] = {v3(.2672612f, .5345225f, .8017837f), v3(.7715167f, .1543033f, .6172134f)};
    int active = 0x3f;
    for (int r = 0; r < 2; r++) {
        const V d = dirs[r], id = v3(1.f/d.x, 1.f/d.y, 1.f/d.z);
        int sum[6] = {}, stack[STACK], top = 0;
        stack[top++] = own;
        while (top) {
            const Node &k = w.node[stack[--top]];
            for (int i = 0; i < 4; i++) {
                if (k.count[i] < 0) continue;
                const float a = fmaxf(fmaxf((k.lo[0][i]-ohi.x)*id.x, (k.lo[1][i]-ohi.y)*id.y), fmaxf((k.lo[2][i]-ohi.z)*id.z, 0.f)),
                            b = fminf(fminf((k.hi[0][i]-olo.x)*id.x, (k.hi[1][i]-olo.y)*id.y), (k.hi[2][i]-olo.z)*id.z);
                if (a > b*1.000001f) continue;
                if (!k.count[i]) { if (top < STACK) stack[top++] = k.child[i]; continue; }
                for (int f = k.child[i], e = f+k.count[i]; f < e; f++) {
                    const Tri &tr = w.tri[f];
                    const V px = cross(d, tr.e2);
                    const float det = dot(tr.e1, px), adet = fabsf(det);
                    if (adet < 1e-20f) continue;
                    const float sgn = copysignf(1.f, det), du = (ohi.x-olo.x)*fabsf(px.x)+(ohi.y-olo.y)*fabsf(px.y)+(ohi.z-olo.z)*fabsf(px.z);
                    const float u0 = dot(o[0]-tr.a, px)*sgn;
                    if (u0 < -du || u0 > adet+du) continue;
                    const int delta = det < 0.f ? 1 : -1;
                    for (int m = active; m;) {
                        const int k6 = __ffs(m)-1; m &= m-1;
                        const V sv = o[k6]-tr.a;
                        const float uu = dot(sv, px)*sgn;
                        if (uu < 0.f || uu > adet) continue;
                        const V qv = cross(sv, tr.e1);
                        const float vv = dot(d, qv)*sgn;
                        if (vv >= 0.f && uu+vv <= adet && dot(tr.e2, qv)*sgn > 0.f) sum[k6] += delta;
                    }
                }
            }
        }
        int next = 0;
        for (int m = active; m;) { const int k6 = __ffs(m)-1; m &= m-1; if (sum[k6] > 0) next |= 1<<k6; }
        if (!next) return false;
        active = next;
    }
    return true;
}
D V slip(const Shared &s, const Pass &q, V at) { const Kin &A = s.kin[q.a], &B = s.kin[q.b]; return irot(s.pose[q.b].q, A.v+cross(A.w, at-A.x)-B.v-cross(B.w, at-B.x)); }

// Shoulder contacts have a separate key range so the thread friction
// override applies to the helix only, including when reusing a warm row.
D unsigned surface_key(const Shared &s, int p, unsigned key) {
    return s.ev.list[p].shoulder ? 0xe5000000u | (key & 0x00ffffffu) : key;
}

D int previous_face_match(const Shared &s, const EnvView &e, int sub, const Pass &q, V n_w, V pa_w, V pb_w, float sep, unsigned key) {
    const int pa = q.a < q.b ? q.a : q.b;
    const V cn = q.a < q.b ? n_w : -n_w;
    const V ref_w = q.a < q.b ? pa_w : pb_w;
    const Pose pose_a = s.pose[pa];
    const int nold = s.nrow;
    int hit = 0;
    if (sub == 0) {
        for (int i = 0; i < nold; i++) {
            const Warm &wi = e.warm[i];
            if (wi.pair != q.pair || dot(wi.n, cn) <= .8f) continue;
            if (wi.key == key) return 2;
            if (fabsf(dot(ref_w-pose_a*wi.la, cn)) < 5e-4f && fabsf(sep-wi.sep) < 5e-4f) hit = 1;
        }
    } else {
        for (int i = 0; i < nold; i++) {
            const RowMeta &mi = e.meta[i];
            if (mi.pair != q.pair || dot(s.row[i].n, cn) <= .8f) continue;
            if (mi.key == key) return 2;
            if (fabsf(dot(ref_w-pose_a*mi.la, cn)) < 5e-4f && fabsf(sep-mi.sep) < 5e-4f) hit = 1;
        }
    }
    return hit;
}

// Entry-face law for deep vertex-face contacts: the face must not be buried inside an
// overlapping neighbour box, and if a strictly shallower exterior exit exists it must be
// the face through which the vertex entered (since the last tick or carried in warm state).
D bool valid_entry(const Shared &s, const World &w, const EnvView &e, const Pose *last_poses, int sub,
                   const Pass &q, int root_p, const Vert &x, V p, V y, V n, float sep, unsigned key, int &p_in_b) {
    const Pose a = s.pose[q.a], b = s.pose[q.b];
    if (p_in_b < 0) p_in_b = inside_mesh(w, root_p, p) ? 1 : 0;
    if (p_in_b) {
        if (inside_mesh(w, root_p, y+n*3e-5f)) return false;
        V y0, n0; float near0;
        if (nearest_exit(w, root_p, p, -sep-1e-4f, y0, n0, near0) && dot(n0, n) < .9f) {
            const bool has_prev = sub ? (*e.prev_valid >= 1) : (*e.prev_valid >= 2);
            if (!has_prev) return false;
            const Pose a_old = sub == 0 ? e.tick_pose[q.a] : last_poses[q.a];
            const Pose b_old = sub == 0 ? e.tick_pose[q.b] : last_poses[q.b];
            const V p_prev = inv(b_old, a_old*x.p);
            const float sep_prev = dot(p_prev-y, n), near0_prev = dot(p_prev-y0, n0);
            const bool crossed = sep_prev >= -5e-5f && (near0_prev <= 0.f || sep_prev*(-near0) >= near0_prev*(-sep)-1e-10f);
            const int hf = previous_face_match(s, e, sub, q, rot(b.q, n), b*p, b*y, sep, key);
            const bool kept = hf == 2 || (hf == 1 && near0_prev < 0.f);
            if (!crossed && !kept) return false;
        }
        return true;
    }
    const int own = w.body[q.a].root;
    // When p is outside B, reject y outside A before casting rays in B.
    const V y_a = inv(a, b*y);
    if (len2(y_a-w.body[q.a].c) > sq(w.body[q.a].r+1e-4f) || !inside_mesh(w, own, y_a)) return false;
    if (!inside_mesh(w, root_p, y-n*1e-5f)) return false;
    V y0, n0; float back = 1e9f;
    find_facing_surface(w, own, x.p, x.n, -2*sep, y0, n0, back, -.5f);
    if (back < 1e8f) return false;
    const bool has_prev = sub ? (*e.prev_valid >= 1) : (*e.prev_valid >= 2);
    if (has_prev) {
        const Pose a_old = sub == 0 ? e.tick_pose[q.a] : last_poses[q.a];
        const Pose b_old = sub == 0 ? e.tick_pose[q.b] : last_poses[q.b];
        if (dot(inv(b_old, a_old*x.p)-y, n) < -5e-5f && !previous_face_match(s, e, sub, q, rot(b.q, n), b*p, b*y, sep, key)) return false;
    }
    return true;
}

__device__ __noinline__ void narrow_vertices(Shared &s, const World &w, const Body *body, const Pass *pass, const EnvView &e, const Pose *last_poses, const Job *work, Raw *raw, const Params &P, int nv, int sub, int searches) {
    int last_p = -1, root_p = 0;
    Pass q{}; Q rq{}; V shift{}; float reach_p = 0, down_p = 0;
    const float soon = 1.5f*P.dt/searches;
    for (int i; (i = atomicAdd(&s.next, 1)) < nv;) {
        const Job item = work[i]; const int p_idx = int(item>>SHIFT), id = int(item&WHICH);
        if (p_idx != last_p) {
            last_p = p_idx;
            q = pass[p_idx];
            reach_p = s.reach_p[p_idx];
            root_p = w.body[q.b].root;
            const Pose a = s.pose[q.a], b = s.pose[q.b];
            rq = conj(b.q)*a.q;
            shift = inv(b, a.p);
            down_p = deepest_p(body, P, q);
        }
        const Vert &x = w.vert[id];
        const V p = shift+rot(rq, x.p);
        const int rims = x.rims&7;
        V found[10]; float deep[10]; int nfound = 0, p_in_b = -1;
        for (int u = -1; u < rims; u++) {
            const V own_n = u < 0 ? x.n : w.way[(x.rims>>3)+2*u], na = rot(rq, own_n);
            V y, n; float sep; bool rim;
            // Search within reach_p first; only widen to down_p when nothing facing lies within reach_p (sep == 1e9f).
            const float lean_u = u < 0 ? -.05f : -.3f;
            bool hit = find_facing_surface(w, root_p, p, na, reach_p, y, n, sep, lean_u, down_p, &rim);
            if (!hit && sep == 1e9f && down_p > reach_p)
                hit = find_facing_surface(w, root_p, p, na, down_p, y, n, sep, lean_u, down_p, &rim);
            if (!hit || sep > reach_p) { if (u < 0) break; continue; }
            const Pose b = s.pose[q.b];
            const float tpad = s.ev.list[p_idx].shoulder ? .25f*fabsf(body[q.a].pitch) : 0.f;
            if (s.ev.list[p_idx].shoulder && (in_thread(s,body,q.a,q.b,x.p,tpad) || in_thread(s,body,q.b,q.a,y,tpad))) continue;
            if (rim && sep > 0) {
                const Kin &A = s.kin[q.a], &B = s.kin[q.b];
                const V at = b*p, v = irot(b.q, A.v+cross(A.w, at-A.x)-B.v-cross(B.w, at-B.x));
                V n0; float sep0;
                if (sep+dot(v, n)*soon < 0 && find_entry_face(w, root_p, p, y, v, n0, sep0)) {
                    if (dot(n0, na) < -.05f) { n = n0; sep = sep0; }
                    else if (u >= 0) continue;
                }
            }
            bool twice = false;
            for (int j = 0; j < nfound; j++) twice |= dot(found[j], n) > .9f;
            if (u >= 0 && sep < 0) {
                const V on = p+rot(rq, w.way[(x.rims>>3)+2*u+1])-na*2e-6f;
                for (int j = 0; j < nfound; j++) twice |= deep[j] < 0 && !inside_mesh(w, root_p, on-found[j]*(deep[j]-2e-6f));
            }
            if (twice) continue;
            const unsigned key = surface_key(s, p_idx, unsigned(id)+((u+1)<<20));
            if (sep < -2e-4f && !valid_entry(s, w, e, last_poses, sub, q, root_p, x, p, y, n, sep, key, p_in_b)) continue;
            if (over_lip(w, root_p, y-n*1e-6f, na, n, slip(s, q, b*p))) continue;
            if (sep < -LIP && !rims && not_deepest(w, w.body[q.a].root, x.p, irot(rq, n))) continue;
            deep[nfound] = sep; found[nfound++] = n;
            const V n1 = n; const float sep1 = sep;
            if (x.way >= 0) {
                const V way = rot(rq, w.way[x.way]);
                const float on = dot(way, n), off = sqrtf(fmaxf(0, 1-on*on));
                if (fabsf(on) > .2f) { if (off < .5f) continue; n = (n-way*on)/off; sep *= off; }
            }
            const V keen = len2(x.keen) > 0 && len2(x.keen) < 2 ? rot(b.q, rot(rq, x.keen)) : x.keen;
            if (!(s.ev.list[p_idx].shoulder && on_bearing_seat(s,body,q,b*p,b*y,rot(b.q,n))))
                add_raw(s, raw, q, b*p, b*y, rot(b.q, n), sep, key, keen, x.curvature);
            if (u >= 0) continue;
            V q2[2], n2[2]; float sep2[2];
            const int more = beside(w, root_p, p, na, sep1 < 0 ? fmaxf(reach_p, .0015f) : reach_p, n1, q2, n2, sep2);
            for (int j = 0; j < more; j++) {
                // Behind both faces: only if it would still be inside after leaving by the first. At an outer edge of b it would not, and the shorter way out is enough.
                // And by the other one, if that is nearer: a corner in the corner of two walls lies behind both, but the end of a wall 1.5 mm away has nothing to do with it (it threw a paper ladder).
                const unsigned key2 = surface_key(s, p_idx, unsigned(id)+((8+j)<<20));
                if (sep2[j] < 0) {
                    if (sep1 > 0) continue;
                    V on = p+n1*(2e-6f-sep1);
                    const int o = 1-j;
                    if (o < more && sep2[o] < 0 && sep2[o] > sep2[j]) on += n2[o]*(2e-6f-sep2[o]);
                    if (!inside_mesh(w, root_p, on)) continue;
                    if (inside_mesh(w, root_p, q2[j]+n2[j]*3e-5f)) continue;
                    if (sep2[j] < -2e-4f && !valid_entry(s, w, e, last_poses, sub, q, root_p, x, p, q2[j], n2[j], sep2[j], key2, p_in_b)) continue;
                }
                if (s.ev.list[p_idx].shoulder && (in_thread(s,body,q.a,q.b,x.p,tpad) || in_thread(s,body,q.b,q.a,q2[j],tpad))) continue;
                if (s.ev.list[p_idx].shoulder && on_bearing_seat(s,body,q,b*p,b*q2[j],rot(b.q,n2[j]))) continue;
                deep[nfound] = sep2[j]; found[nfound++] = n2[j];
                add_raw(s, raw, q, b*p, b*q2[j], rot(b.q, n2[j]), sep2[j], key2, keen, x.curvature);
            }
        }
    }
}

// Two-stage leaf-parallel edge-edge narrowphase: stage 1 collects overlapping BVH leaves into
// work[0..limit-1], stage 2 tests all leaves across 128 lanes so deep cutting edges cannot stall the block.
__device__ __noinline__ void narrow_edges(Shared &s, const World &w, const Body *body, const Pass *pass, const EnvView &e, const Pose *last_poses, Job *work, Raw *raw, const Params &P,
                                          const uint8_t *tri_cmask, const uint8_t *node_cmask, int ne, int sub, int searches) {
    const int limit = s.max_work-ne;
    ONCE { s.next = 0; s.nwork = 0; }
    sync128();
    {
        int last_p = -1, root_p = 0;
        Pass q{}; Q rq{}; V shift{}; float r_p = 0, down_p = 0;
        bool is_forced = false, has_cvx = false;
        for (int i; (i = atomicAdd(&s.next, 1)) < ne;) {
            const Job item = work[s.max_work-1-i]; const int p_idx = int(item>>SHIFT), id = int(item&WHICH);
            if (p_idx != last_p) {
                last_p = p_idx; q = pass[p_idx]; root_p = w.body[q.b].root;
                has_cvx = root_p >= 0 && node_cmask[root_p] != 0;
                if (has_cvx) {
                    const Pose a = s.pose[q.a], b = s.pose[q.b];
                    rq = conj(b.q)*a.q; shift = inv(b, a.p);
                    r_p = s.reach_p[p_idx]; down_p = deepest_p(body, P, q);
                    is_forced = down_p > r_p && forced_p(body, q);
                }
            }
            if (!has_cvx) continue;
            const Edge &x = w.edge[id];
            const V p0 = shift+rot(rq, x.a), p1 = shift+rot(rq, x.b), d1 = p1-p0;
            const float far = is_forced && segment_cuts_mesh(w, root_p, p0, p1) ? down_p : r_p;
            const V lo = vmin(p0, p1)-v3(far), hi = vmax(p0, p1)+v3(far), mid = (p0+p1)*.5f, ext = vabs(d1)*.5f, hd = d1*.5f;
            int stack[STACK], top = 0;
            stack[top++] = root_p;
            while (top) {
                const int nid = stack[--top];
                const Node &k = w.node[nid];
                const uint8_t nm = node_cmask[nid];
                for (int g = 0; g < 4; g++) {
                    if (!(nm & (1u << g)) || k.lo[0][g] > hi.x || k.hi[0][g] < lo.x || k.lo[1][g] > hi.y || k.hi[1][g] < lo.y ||
                        k.lo[2][g] > hi.z || k.hi[2][g] < lo.z) continue;
                    {
                        V bc = v3(k.lo[0][g]+k.hi[0][g], k.lo[1][g]+k.hi[1][g], k.lo[2][g]+k.hi[2][g])*.5f-mid,
                          be = v3(k.hi[0][g]-k.lo[0][g], k.hi[1][g]-k.lo[1][g], k.hi[2][g]-k.lo[2][g])*.5f+v3(far), f = ext+v3(1e-7f);
                        V cr = vabs(cross(bc, hd));
                        if (cr.x > be.y*f.z+be.z*f.y || cr.y > be.x*f.z+be.z*f.x || cr.z > be.x*f.y+be.y*f.x) continue;
                    }
                    if (!k.count[g]) { if (top < STACK) stack[top++] = k.child[g]; continue; }
                    const int slot = atomicAdd(&s.nwork, 1);
                    if (slot < limit) work[slot] = (Job(i)<<32) | (Job(k.count[g])<<24) | Job(k.child[g]);
                    else s.overflow |= 1;
                }
            }
        }
    }
    sync128();
    const int nleaf = min(s.nwork, limit);
    ONCE s.next = 0;
    sync128();
    if (!nleaf) return;
    int last_i = -1, last_p = -1, root_p = 0, p_idx = 0, id = 0;
    Pass q{}; Q rq{}; V shift{}, p0{}, p1{}, m0{}, d1{}, turn_p{};
    float r_p = 0, down_p = 0, max_sep2_p = 0, l1 = 0;
    auto slack = [&](V m, float lean) { const float z = .5f*len2(m); return 1e-4f+lean*sqrtf(fmaxf(0, z*(2-z))); };
    auto soon = [&](V d1_, V d2, V m0_, V my, float sgn) {
        V n = cross(d1_+cross(turn_p, d1_), d2); n = n*((sgn < 0 ? -1 : 1)*rsqrtf(fmaxf(len2(n), 1e-30f)));
        return dot(n, my) >= .5f*len2(my)-1e-4f && -dot(n, m0_+cross(turn_p, m0_)) >= .5f*len2(m0_)-1e-4f;
    };
    for (int j; (j = atomicAdd(&s.next, 1)) < nleaf;) {
        const Job leaf = work[j];
        const int edge_i = int(leaf>>32), cnt = int((leaf>>24)&0xff), f0 = int(leaf&0xffffff);
        if (edge_i != last_i) {
            last_i = edge_i;
            const Job item = work[s.max_work-1-edge_i];
            p_idx = int(item>>SHIFT); id = int(item&WHICH);
            if (p_idx != last_p) {
                last_p = p_idx; q = pass[p_idx]; root_p = w.body[q.b].root;
                const Pose a = s.pose[q.a], b = s.pose[q.b];
                rq = conj(b.q)*a.q; shift = inv(b, a.p);
                r_p = s.reach_p[p_idx]; down_p = deepest_p(body, P, q);
                max_sep2_p = sq(fmaxf(r_p, down_p));
                turn_p = irot(b.q, s.kin[q.a].w-s.kin[q.b].w)*(1.5f*P.dt/searches);
                const float l = len(turn_p); if (l > NEARLY) turn_p = turn_p*(NEARLY/l);
            }
            const Edge &x = w.edge[id];
            p0 = shift+rot(rq, x.a); p1 = shift+rot(rq, x.b); m0 = rot(rq, x.n0+x.n1); d1 = p1-p0; l1 = len2(d1);
        }
        const Edge &x = w.edge[id];
        for (int f = f0, z = f0+cnt; f < z; f++) {
            const uint8_t tm = tri_cmask[f];
            if (!tm) continue;
            for (int u = 0; u < 3; u++) if (tm & (1u << u)) {
                int o = w.feat[f].e[u];
                const Edge &y = w.edge[o];
                V d2 = y.b-y.a, n = cross(d1, d2), t0 = y.a-p0;
                float nn = len2(n), l2 = len2(d2);
                if (nn <= 4e-4f*l1*l2) continue;
                float d12 = dot(d1, d2), a1 = dot(d1, t0), a2 = dot(d2, t0);
                float u1 = a1*l2-a2*d12, u2 = a1*d12-a2*l1;
                if (u1 < 0.f || u1 > nn || u2 < 0.f || u2 > nn) continue;
                float tn = -dot(t0, n);
                if (tn*tn > max_sep2_p*nn) continue;
                V my = y.n0+y.n1;
                float inv_n = rsqrtf(nn), side = dot(n, my);
                float sgn = side < 0.f ? -inv_n : inv_n;
                float sep = tn*sgn;
                if (sep > r_p || sep < -down_p) continue;
                n = n*sgn;
                auto faces = [&](float lean) { return fabsf(side)*inv_n >= .5f*len2(my)-slack(my, lean) && -dot(n, m0) >= .5f*len2(m0)-slack(m0, lean); };
                if (!faces(s.deep ? NEARLY : 0) && (s.deep || !faces(len(turn_p)) || !soon(d1, d2, m0, my, sgn))) continue;
                float inv_nn = inv_n*inv_n, v1 = u1*inv_nn, v2 = u2*inv_nn;
                V p = p0+d1*v1, qx = y.a+d2*v2;
                if (s.ev.list[p_idx].shoulder) {
                    const float tpad = .25f*fabsf(body[q.a].pitch);
                    if (in_thread(s,body,q.a,q.b,x.a+(x.b-x.a)*v1,tpad) ||
                        in_thread(s,body,q.b,q.a,qx,tpad)) continue;
                }
                const V e1 = v1 < .5f ? p0 : p1, e2 = v2 < .5f ? y.a : y.b;
                const bool near_p = len2(e1-p) < LIP*LIP, near_q = len2(e2-qx) < LIP*LIP;
                const V v = near_p || near_q ? slip(s, q, s.pose[q.b]*p) : v3(0);
                if (near_p && over_lip(w, root_p, e1-n*(dot(e1-qx, n)+1e-6f), unit(m0)+unit(v1 < .5f ? -d1 : d1), n, v)) continue;
                if (near_q && over_lip(w, w.body[q.a].root, irot(rq, e2+n*(dot(p-e2, n)+1e-6f)-shift), irot(rq, unit(my)+unit(v2 < .5f ? -d2 : d2)), irot(rq, -n), irot(rq, -v))) continue;
                const Pose b = s.pose[q.b];
                const unsigned key = surface_key(s, p_idx, 0x80000000u | (unsigned(id)*2654435761u ^ unsigned(o)*40503u)>>1);
                if (sep < -2e-4f) {
                    const Pose a = s.pose[q.a];
                    const V p_a = x.a+(x.b-x.a)*v1;
                    const V c0 = (p+qx)*.5f, c0_a = inv(a, b*c0);
                    if (!inside_mesh(w, root_p, c0) || !inside_mesh(w, w.body[q.a].root, c0_a)) continue;
                    if (inside_mesh(w, root_p, qx+n*3e-5f) || inside_mesh(w, w.body[q.a].root, p_a-irot(rq, n)*3e-5f)) continue;
                    V y0b, nb0, y0a, na0; float hb = -1e9f, ha = -1e9f;
                    const float r_lim = -.5f*sep-1e-4f;
                    const bool hit_b = nearest_exit(w, root_p, c0, r_lim, y0b, nb0, hb) && dot(nb0, n) < .9f &&
                                       (hb > .2f*sep || (dot(nb0, y.n0) < .95f && dot(nb0, y.n1) < .95f));
                    const bool hit_a = nearest_exit(w, w.body[q.a].root, c0_a, r_lim, y0a, na0, ha) && dot(rot(rq, na0), -n) < .9f &&
                                       (ha > .2f*sep || (dot(na0, x.n0) < .95f && dot(na0, x.n1) < .95f));
                    if (hit_b || hit_a) {
                        const bool has_prev = sub ? (*e.prev_valid >= 1) : (*e.prev_valid >= 2);
                        if (!has_prev) continue;
                        const Pose a_old = sub == 0 ? e.tick_pose[q.a] : last_poses[q.a];
                        const Pose b_old = sub == 0 ? e.tick_pose[q.b] : last_poses[q.b];
                        const V p_prev = inv(b_old, a_old*p_a);
                        const float sep_prev = dot(p_prev-qx, n);
                        const float hb_prev = hit_b ? dot((p_prev+qx)*.5f-y0b, nb0) : -1.f;
                        const float ha_prev = hit_a ? dot((p_a+inv(a_old, b_old*qx))*.5f-y0a, na0) : -1.f;
                        const bool ok_b = !hit_b || hb_prev <= 0.f || sep_prev*(-hb) >= hb_prev*(-sep)-1e-10f;
                        const bool ok_a = !hit_a || ha_prev <= 0.f || sep_prev*(-ha) >= ha_prev*(-sep)-1e-10f;
                        const bool crossed = sep_prev >= -5e-5f && ok_b && ok_a;
                        const int hf = previous_face_match(s, e, sub, q, rot(b.q, n), b*p, b*qx, sep, key);
                        const bool kept = hf == 2 || (hf == 1 && (!hit_b || hb_prev < 0.f) && (!hit_a || ha_prev < 0.f));
                        if (!crossed && !kept) continue;
                    }
                }
                if (s.ev.list[p_idx].shoulder && on_bearing_seat(s,body,q,b*p,b*qx,rot(b.q,n))) continue;
                auto curvature = [&](const Edge &e) { return .5f*(w.vert[e.va].curvature+w.vert[e.vb].curvature); };
                add_raw(s, raw, q, b*p, b*qx, rot(b.q, n), sep, key,
                        x.keen && y.keen && fabsf(d12) < .85f*sqrtf(l1*l2) ? v3(ALL_KEEN) : x.keen ? rot(b.q, d1*(1/sqrtf(l1))) : y.keen ? rot(b.q, d2*(1/sqrtf(l2))) : v3(0), curvature(x)+curvature(y));
            }
        }
    }
}
