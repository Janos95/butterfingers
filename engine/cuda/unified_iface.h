// Device helpers for the coupled solver.
//
// HOOK SIGNATURES (declared in tick_state.h on WholeCtx; prefix X = small | large | cord | mech):
//   __device__ void X_pre_build(WholeCtx &c);                         // register generalized mover edges via ext_add_edge
//   __device__ void X_linearize(WholeCtx &c, bool slopes, float share, bool first); // cord before large
//   __device__ void X_coupled_step(WholeCtx &c);                      // large PCG -> small back-sub -> cord
//   __device__ void X_steep(WholeCtx &c, float alpha, float share);   // adds +d^T grad E (negative at 0) to ext->line_dir_deriv; sees W.d & W.goes
//   __device__ void X_advance(WholeCtx &c, float alpha, float share, bool take); // advance v always, AL mult only on take; set ext->max_res
//   __device__ void X_post_substep(WholeCtx &c);                      // writeback + verify owners
// All called with 128 threads; sync128() barriers between hooks. Biased+unbiased for cable, biased only for soft.
#pragma once
#include "unified_types.h"
#include "tick_state.h"

// ============================================================================
// 1. BodyAdapter — ONE kinematic + wrench adapter (FREE, HINGE, SLIDE, GRIPPER,
//    Tie chains, LINK hand 6-DOF + elbow 1-DOF, and extra 6-DOF movers >= MAX_BODY).
// ============================================================================
D bool is_extra_mover(int m) { return m >= MAX_BODY && m < WHOLE_MAX_MOVER; }
D bool is_arm_elbow(const Body *body, const Params &P, int of) {
    if (is_extra_mover(of) || body[of].kind != LINK) return false;
    for (int g = 0; g < P.nhand; g++) if (P.nlink > g*LINKS && P.link[g*LINKS] == of) return true;
    return false;
}
D int coordinates(const Body *body, const Params &P, int of) {
    if (is_extra_mover(of)) return 6;
    const Body &m = body[of];
    if (m.kind == STATIC || m.kind == CABLE) return 0;
    if (m.kind == LINK) return is_arm_elbow(body, P, of) ? 1 : 0;
    return (m.on || m.kind == HINGE || m.kind == SLIDE || (m.kind == GRIPPER && of != P.hand[m.hand])) ? 1 : 6;
}
D bool stuck(const Body *body, const EnvView &e, int of) {
    return !is_extra_mover(of) && body[of].on && e.tie[body[of].tie-1].held;
}
D int chain(const Body *body, const Params &P, int nb, int b, Part *out, int sign = 1) {
    (void)nb;
    if (is_extra_mover(b)) { out[0] = {uint8_t(b), uint8_t(b), int8_t(sign)}; return 1; }
    const Body *m = body + b;
    int n = 0;
    if (m->kind == STATIC || m->kind == CABLE) return 0;
    if (m->kind == LINK) {
        if (!m->hand) return 0;
        const int g = m->hand >> 3;
        out[n++] = {uint8_t(P.hand[g]), uint8_t(b), int8_t(sign)};
        if (P.nlink > g*LINKS && P.link[g*LINKS] > 0) out[n++] = {uint8_t(P.link[g*LINKS]), uint8_t(b), int8_t(sign)};
        return n;
    }
    if (m->kind == GRIPPER) {
        const int hand = P.hand[m->hand];
        out[n++] = {uint8_t(hand), uint8_t(hand), int8_t(sign)};
        if (b != hand) {
            int first = 1;
            while (body[first].kind != GRIPPER || body[first].hand != m->hand || first == hand) first++;
            out[n++] = {uint8_t(first), uint8_t(b), int8_t(sign)};
        }
        return n;
    }
    for (; m->on; b = m->on, m = body + b) { if (n == DEEP_CHAIN - 1) return -1; out[n++] = {uint8_t(b), uint8_t(b), int8_t(sign)}; }
    if (m->kind != STATIC) out[n++] = {uint8_t(b), uint8_t(b), int8_t(sign)};
    return n;
}
D V column(const Shared &s, const Body *body, const EnvView &e, const Params &P, Part part, int i, V at, V &w) {
    const int of = part.of;
    if (is_extra_mover(of)) { w = v3(0); return v3(i%3 == 0, i%3 == 1, i%3 == 2); }
    const Body &m = body[of]; const Kin &k = s.kin[of];
    if (m.kind == LINK && m.hand) {
        const int g = m.hand >> 3;
        const Ride &z = e.arm[g].ride[(m.hand & 7) - 1];
        const V r = at - k.x;
        if (part.mover != P.hand[g]) { w = z.sw; return z.sv + cross(w, r); }
        const V x = v3(i%3 == 0, i%3 == 1, i%3 == 2);
        if (i < 3) { w = z.wv * x; return z.vv * x + cross(w, r); }
        w = z.ww * x; return z.vw * x + cross(w, r);
    }
    if (m.on) { const Tie &z = e.tie[m.tie-1]; w = z.sw; return z.sv + cross(z.sw, at - k.x); }
    if (m.kind == HINGE) { w = m.axis; return cross(m.axis, at - k.x); }
    if (m.kind == SLIDE) { w = v3(0); return m.axis; }
    if (m.kind == GRIPPER && of != P.hand[m.hand]) { w = v3(0); return k.axis; }
    const V x = v3(i%3 == 0, i%3 == 1, i%3 == 2);
    if (i < 3) { w = v3(0); return x; }
    w = x; return cross(x, at - k.x);
}
D V column(const Shared &s, const Body *body, const EnvView &e, const Params &P, int of, int i, V at, V &w) {
    return column(s, body, e, P, Part{uint8_t(of), uint8_t(of), 1}, i, at, w);
}

// ============================================================================
// 1. BodyAdapter convenience wrappers for joint and arm coordinates
// ============================================================================
D Twist body_twist_delta(const Shared &s, const Body *body, const EnvView &e, const Params &P,
                         int b, const float dx[][6]) {
    Twist t{v3(0), v3(0)};
    if (b >= MAX_BODY && b < WHOLE_MAX_MOVER) {
        t.v = v3(dx[b][0], dx[b][1], dx[b][2]);
        t.w = v3(dx[b][3], dx[b][4], dx[b][5]);              // second node velocity packed in .w
        return t;
    }
    if (body[b].kind == FREE && !body[b].on) {
        t.v = v3(dx[b][0], dx[b][1], dx[b][2]);
        t.w = v3(dx[b][3], dx[b][4], dx[b][5]);
        return t;
    }
    Part p[DEEP_CHAIN];
    const int n = chain(body, P, MAX_BODY, b, p, 1);
    const V at = s.kin[b].x;
    for (int k = 0; k < n; k++) {
        const int dof = coordinates(body, P, p[k].mover);
        for (int q = 0; q < dof; q++) {
            V w;
            const V v = column(s, body, e, P, p[k], q, at, w);
            const float c = dx[p[k].mover][q] * float(p[k].sign);
            t.v += v * c; t.w += w * c;
        }
    }
    return t;
}

D int body_wrench_to_gen(const Shared &s, const Body *body, const EnvView &e, const Params &P,
                         int b, V world_pt, V f, V tau, Part out_p[DEEP_CHAIN], float gen_out[DEEP_CHAIN][6]) {
    const int n = chain(body, P, MAX_BODY, b, out_p, 1);
    for (int k = 0; k < n; k++) {
        const int dof = coordinates(body, P, out_p[k].mover);
        for (int q = 0; q < 6; q++) gen_out[k][q] = 0.f;
        for (int q = 0; q < dof; q++) {
            V w;
            const V v = column(s, body, e, P, out_p[k], q, world_pt, w);
            gen_out[k][q] = float(out_p[k].sign) * (dot(v, f) + dot(w, tau));
        }
    }
    return n;
}

// ============================================================================
// 2. WholeExtTable helpers
// ============================================================================
D int ext_tri_idx(int nb, int p, int q) {
    return p * nb - (p * (p - 1)) / 2 + (q - p);
}

D void ext_table_clear(WholeExtTable *T) {
    if (!T) return;
    if (threadIdx.x == 0) {
        T->nextra = 0; T->nedge = 0; T->nelem = 0; T->nblock = 0;
        T->line_dir_deriv = 0.f; T->fall = 0.f; T->max_res = 0.f; T->use_pcg = false;
    }
    sync128();
}

D void ext_iter_reset(WholeExtTable *T) {
    if (!T) return;
    if (threadIdx.x == 0) { T->nelem = 0; T->nblock = 0; T->line_dir_deriv = 0.f; T->fall = 0.f; }
    sync128();
}

D void ext_add_edge(WholeExtTable *T, uint8_t mover_a, uint8_t mover_b) {
    if (!T) return;
    const int idx = atomicAdd(&T->nedge, 1);
    if (idx < EXT_MAX_EDGES) T->edge[idx] = {mover_a, mover_b};
}

// Convenience: expand bodies (b_a, b_b) via chain() and add all mover-pair edges (incl. self-edges).
D void ext_add_body_edge(WholeExtTable *T, const Body *body, const Params &P, int nb, int b_a, int b_b) {
    Part pa[DEEP_CHAIN], pb[DEEP_CHAIN];
    const int na = chain(body, P, nb, b_a, pa, 1), nb_ = chain(body, P, nb, b_b, pb, 1);
    for (int i = 0; i < na; i++) for (int j = 0; j < nb_; j++) ext_add_edge(T, pa[i].mover, pb[j].mover);
}

D int ext_alloc_elem(WholeExtTable *T, ExtKind kind, short id, uint8_t nb, const uint8_t *bodies) {
    if (!T || nb == 0 || nb > EXT_MAX_BODY) return -1;
    const int ei = atomicAdd(&T->nelem, 1);
    const int nblk = (int(nb) * (int(nb) + 1)) / 2;
    const int b0 = atomicAdd(&T->nblock, nblk);
    if (ei >= EXT_MAX_ELEM || b0 + nblk > EXT_MAX_BLOCKS) return -1;
    WholeExtElem &e = T->elem[ei];
    e.kind = kind; e.nb = nb; e.id = id; e.block0 = b0;
    for (int p = 0; p < nb; p++) {
        e.body[p] = bodies[p];
        for (int c = 0; c < 6; c++) e.r[p][c] = 0.f;
    }
    for (int b = 0; b < nblk; b++)
        for (int c = 0; c < 36; c++) T->K[b0 + b][c] = 0.f;
    return ei;
}

// Deterministic, atomic-free 128-thread projection of WholeExtTable elements into W.r, W.held, W.block.
// Handles repeated movers across bodies of an element and W.still -> W.held (matching whole_tick.h:449).
D void ext_gather_to_whole(WholeCtx &c, bool slopes) {
    const WholeExtTable *T = c.s->ext;
    if (!T || T->nelem <= 0 || !c.s->whole) return;
    Whole &W = *c.s->whole;
    const Shared &s = *c.s; const EnvView &e = *c.e; const Params &P = *c.p;
    const int tid = threadIdx.x, nb = c.nb;

    // 1. Project body-frame residual wrenches el.r[p][0..5] into W.r[I] (or W.held[I] if W.still[I]).
    for (int k = tid; k < W.n; k += THREADS) {
        const int I = W.who[k];
        if (is_extra_mover(I)) continue;
        const int ni = W.free[I];
        const bool still = W.still[I];
        float r_add[6] = {};
        bool any = false;
        for (int ei = 0; ei < T->nelem; ei++) {
            const WholeExtElem &el = T->elem[ei];
            for (int p = 0; p < el.nb; p++) {
                const int bp = el.body[p];
                Part parts[DEEP_CHAIN];
                const int np = chain(c.body, P, nb, bp, parts, 1);
                for (int a = 0; a < np; a++) {
                    if (parts[a].mover != I) continue;
                    any = true;
                    const V at = s.kin[bp].x;
                    const V f = v3(el.r[p][0], el.r[p][1], el.r[p][2]);
                    const V tau = v3(el.r[p][3], el.r[p][4], el.r[p][5]);
                    const float sgn = float(parts[a].sign);
                    for (int ci = 0; ci < ni; ci++) {
                        V w;
                        const V v = column(s, c.body, e, P, parts[a], ci, at, w);
                        r_add[ci] += sgn * (dot(v, f) + dot(w, tau));
                    }
                }
            }
        }
        if (any) {
            if (still) W.held[I] += r_add[0];
            else for (int ci = 0; ci < ni; ci++) W.r[I][ci] += r_add[ci];
        }
    }

    // 2. Project symmetric body-frame stiffness blocks T->K into sparse lower-triangle W.block[blk].
    if (slopes) {
        for (int blk = tid; blk < W.nblock; blk += THREADS) {
            const int I = W.at[blk].i, J = W.at[blk].j;
            if (is_extra_mover(I) || is_extra_mover(J) || W.still[I] || W.still[J]) continue;
            const int ni = W.free[I], nj = W.free[J];
            float H_add[6][6] = {};
            bool any = false;
            for (int ei = 0; ei < T->nelem; ei++) {
                const WholeExtElem &el = T->elem[ei];
                Part pi_list[EXT_MAX_BODY], pj_list[EXT_MAX_BODY];
                int pi_slot[EXT_MAX_BODY], pj_slot[EXT_MAX_BODY];
                int npi = 0, npj = 0;
                for (int p = 0; p < el.nb; p++) {
                    Part parts[DEEP_CHAIN];
                    const int np = chain(c.body, P, nb, el.body[p], parts, 1);
                    for (int a = 0; a < np; a++) {
                        if (parts[a].mover == I && npi < EXT_MAX_BODY) { pi_list[npi] = parts[a]; pi_slot[npi++] = p; }
                        if (parts[a].mover == J && npj < EXT_MAX_BODY) { pj_list[npj] = parts[a]; pj_slot[npj++] = p; }
                    }
                }
                if (!npi || !npj) continue;
                any = true;
                for (int a = 0; a < npi; a++) {
                    const int p = pi_slot[a], bp = el.body[p];
                    const V at_p = s.kin[bp].x;
                    const float sg_i = float(pi_list[a].sign);
                    float Ji[6][6];
                    for (int ci = 0; ci < ni; ci++) {
                        V w; const V v = column(s, c.body, e, P, pi_list[a], ci, at_p, w);
                        Ji[ci][0] = sg_i*v.x; Ji[ci][1] = sg_i*v.y; Ji[ci][2] = sg_i*v.z;
                        Ji[ci][3] = sg_i*w.x; Ji[ci][4] = sg_i*w.y; Ji[ci][5] = sg_i*w.z;
                    }
                    for (int b = 0; b < npj; b++) {
                        const int q = pj_slot[b], bq = el.body[q];
                        const V at_q = s.kin[bq].x;
                        const float sg_j = float(pj_list[b].sign);
                        const bool tr = (p > q);
                        const float *S = T->K[el.block0 + (tr ? ext_tri_idx(el.nb, q, p) : ext_tri_idx(el.nb, p, q))];
                        for (int cj = 0; cj < nj; cj++) {
                            V w; const V v = column(s, c.body, e, P, pj_list[b], cj, at_q, w);
                            const float jq[6] = {sg_j*v.x, sg_j*v.y, sg_j*v.z, sg_j*w.x, sg_j*w.y, sg_j*w.z};
                            float sj[6];
                            for (int r = 0; r < 6; r++) {
                                float sum = 0.f;
                                if (!tr) for (int k = 0; k < 6; k++) sum += S[6*r + k] * jq[k];
                                else     for (int k = 0; k < 6; k++) sum += S[6*k + r] * jq[k];
                                sj[r] = sum;
                            }
                            for (int ci = 0; ci < ni; ci++) {
                                float val = 0.f;
                                for (int r = 0; r < 6; r++) val += Ji[ci][r] * sj[r];
                                H_add[ci][cj] += val;
                            }
                        }
                    }
                }
            }
            if (any) {
                for (int ci = 0; ci < ni; ci++)
                    for (int cj = 0; cj < nj; cj++)
                        W.block[blk][6*ci + cj] += H_add[ci][cj];
            }
        }
    }
    sync128();
}

// ============================================================================
// 3. ContactOwner helpers (owner[cid] == 1 invariant, sets s.overflow |= 1<<10 on fault)
// ============================================================================
D void contact_owner_clear(ContactOwner *co, int nr, int ns, int nc, int nm = 0) {
    if (!co) return;
    const int tid = threadIdx.x;
    for (int i = tid; i < nr && i < MANY; i += THREADS) co->rigid[i] = 0;
    for (int i = tid; i < ns && i < OWNER_MAX_SOFT; i += THREADS) co->soft[i] = 0;
    for (int i = tid; i < nc && i < OWNER_MAX_CABLE; i += THREADS) co->cable[i] = 0;
    for (int i = tid; i < nm && i < OWNER_MAX_MIXED; i += THREADS) co->mixed[i] = 0;
    if (tid == 0) { co->dropped = 0; co->duplicated = 0; }
    sync128();
}

D void contact_owner_claim(ContactOwner *co, ContactDomain dom, int cid) {
    if (!co || cid < 0) return;
    if (dom == CDOM_RIGID && cid < MANY) atomicAdd(&co->rigid[cid], 1u);
    else if (dom == CDOM_SOFT && cid < OWNER_MAX_SOFT) atomicAdd(&co->soft[cid], 1u);
    else if (dom == CDOM_CABLE && cid < OWNER_MAX_CABLE) atomicAdd(&co->cable[cid], 1u);
    else if (dom == CDOM_MIXED && cid < OWNER_MAX_MIXED) atomicAdd(&co->mixed[cid], 1u);
}

D void contact_owner_verify(ContactOwner *co, Shared &s, int nr, int ns, int nc, int nm = 0) {
    if (!co) return;
    const int tid = threadIdx.x;
    int drop = 0, dup = 0;
    for (int i = tid; i < nr && i < MANY; i += THREADS) {
        const unsigned c = co->rigid[i];
        if (c == 0) drop++; else if (c > 1) dup++;
    }
    for (int i = tid; i < ns && i < OWNER_MAX_SOFT; i += THREADS) {
        const unsigned c = co->soft[i];
        if (c == 0) drop++; else if (c > 1) dup++;
    }
    for (int i = tid; i < nc && i < OWNER_MAX_CABLE; i += THREADS) {
        const unsigned c = co->cable[i];
        if (c == 0) drop++; else if (c > 1) dup++;
    }
    for (int i = tid; i < nm && i < OWNER_MAX_MIXED; i += THREADS) {
        const unsigned c = co->mixed[i];
        if (c == 0) drop++; else if (c > 1) dup++;
    }
    if (drop) atomicAdd(&co->dropped, drop);
    if (dup)  atomicAdd(&co->duplicated, dup);
    sync128();
    if (tid == 0 && (co->dropped || co->duplicated)) s.overflow |= OWNER_BAD_BIT;
    sync128();
}
