constexpr int MAX_COMP     = 8;          // max condensed brick components per scene
constexpr int MAX_FDOF     = 3 * SMALL_SOFT_MAX_COMP; // 144 free DOFs max per component
constexpr int PACKED_L_SZ  = (MAX_FDOF * (MAX_FDOF + 1)) / 2; // 10,440 floats (~41.7 KB)
constexpr int MAX_WRHS     = 1 + 6 * EXT_MAX_BODY;    // 49 columns max [inv_Rf, inv_Hfr]
constexpr int MAX_CBLK     = (EXT_MAX_BODY * (EXT_MAX_BODY + 1)) / 2; // 36 upper-tri 6x6 blocks

D int lt_idx(int i, int j) { return (i * (i + 1)) / 2 + j; }

struct BrickComponent {
    int lo, cnt, nfree, nb_c;
    int cached_lin;                      // 1 if step==0 cached exact zero-contact linear condensation
    int fidx[SMALL_SOFT_MAX_COMP];       // local node -> 0..nfree-1, or -1 if pinned/root
    uint8_t free_loc[SMALL_SOFT_MAX_COMP]; // free index 0..nfree-1 -> local node 0..cnt-1
    uint8_t bodies[EXT_MAX_BODY];        // unique coupled non-static body IDs (ascending)
    float vr0[EXT_MAX_BODY * 6];         // W.gone[bodies] at cache time (step==0)
    float r_eff0[EXT_MAX_BODY * 6];      // condensed r_eff at cache time
    float S_cache[MAX_CBLK][36];         // cached condensed Schur blocks S_{pq}
    float W0_col0[MAX_FDOF];             // cached H_ff^-1 Rf_0 at step==0 (where v_trial == v_base)
};

constexpr int ACT_MASK_WORDS = (NEAR_CORNERS + 31) / 32;

// Scratch layout carved inside per-env H.of(o.press, 4*o.rows) (>= 262 KB, idle during small_soft).
// Per-component saved W = H_ff^-1 [Rf, H_fr] lives in H.of(o.face, 5*o.rows) (>= 327 KB; 8*144*49 = 225 KB).
struct BrickWorkspace {
    int ncomp;
    int any_contact;                     // 1 if any component had an active contact in this Newton step
    BrickComponent comp[MAX_COMP];
    float comp_fall[MAX_COMP];           // Rf^T * H_ff^-1 * Rf per component (added to ext->fall!)
    float L[PACKED_L_SZ];                // 10,440 floats
    float Rf[MAX_FDOF];                  // 144
    float Hfr[MAX_FDOF * 6 * EXT_MAX_BODY]; // 6,912
    float Hrr[EXT_MAX_BODY * 6 * EXT_MAX_BODY * 6]; // 2,304
    float Rb[EXT_MAX_BODY * 6];          // 48
    uint32_t act_mask[ACT_MASK_WORDS];   // deterministic bitmask of active SRow contacts
    float red[4];                        // block reduction scratch
};
static_assert(sizeof(BrickWorkspace) <= 4 * NEAR_CORNERS * sizeof(float4), "BrickWorkspace fits in o.press");
static_assert(size_t(MAX_COMP) * MAX_FDOF * MAX_WRHS * sizeof(float) <= 5 * NEAR_CORNERS * sizeof(float4), "saved W fits in o.face");

D BrickWorkspace *brick_workspace(const SoftHere &H) {
    return reinterpret_cast<BrickWorkspace *>(H.of(H.o.press, 4 * H.o.rows));
}
D float *brick_solution(const SoftHere &H, int comp_id) {
    return reinterpret_cast<float *>(H.of(H.o.face, 5 * H.o.rows)) + comp_id * (MAX_FDOF * MAX_WRHS);
}

D int find_body_slot(const BrickComponent &cm, int b) {
    for (int p = 0; p < cm.nb_c; p++) if (cm.bodies[p] == b) return p;
    return -1;
}

D void add_body_unique(BrickComponent &cm, int b, const Body *body) {
    if (b <= 0 || body[b].kind == STATIC) return;
    for (int p = 0; p < cm.nb_c; p++) if (cm.bodies[p] == b) return;
    if (cm.nb_c < EXT_MAX_BODY) {
        int p = cm.nb_c++;
        cm.bodies[p] = uint8_t(b);
        while (p > 0 && cm.bodies[p - 1] > cm.bodies[p]) {
            uint8_t tmp = cm.bodies[p - 1]; cm.bodies[p - 1] = cm.bodies[p]; cm.bodies[p] = tmp;
            p--;
        }
    }
}

// Columns of point-velocity Jacobian J_pt = [I, -[arm]_x]: dv/dw_k = e_k x arm.
D void add_k3_to_hrr(float *Hrr, int stride, int pa, int pb, V arm_a, V arm_b, const float K3[3][3], float scale = 1.f) {
    const V jb[6] = {
        v3(1, 0, 0), v3(0, 1, 0), v3(0, 0, 1),
        v3(0, -arm_b.z, arm_b.y), v3(arm_b.z, 0, -arm_b.x), v3(-arm_b.y, arm_b.x, 0)
    };
    const V ja[6] = {
        v3(1, 0, 0), v3(0, 1, 0), v3(0, 0, 1),
        v3(0, -arm_a.z, arm_a.y), v3(arm_a.z, 0, -arm_a.x), v3(-arm_a.y, arm_a.x, 0)
    };
    for (int col = 0; col < 6; col++) {
        const V u = jb[col] * scale;
        const V ku = v3(K3[0][0]*u.x + K3[0][1]*u.y + K3[0][2]*u.z,
                        K3[1][0]*u.x + K3[1][1]*u.y + K3[1][2]*u.z,
                        K3[2][0]*u.x + K3[2][1]*u.y + K3[2][2]*u.z);
        for (int row = 0; row < 6; row++) {
            const float val = dot(ja[row], ku);
            if (val != 0.f) Hrr[(6*pa + row)*stride + (6*pb + col)] += val;
        }
    }
}

D void add_k3_to_hfr(float *Hfr, int stride, int fi, int pb, V arm_b, const float K3[3][3], float sign = 1.f) {
    const V jb[6] = {
        v3(1, 0, 0), v3(0, 1, 0), v3(0, 0, 1),
        v3(0, -arm_b.z, arm_b.y), v3(arm_b.z, 0, -arm_b.x), v3(-arm_b.y, arm_b.x, 0)
    };
    for (int col = 0; col < 6; col++) {
        const V u = jb[col] * sign;
        for (int r = 0; r < 3; r++) {
            const float val = K3[r][0]*u.x + K3[r][1]*u.y + K3[r][2]*u.z;
            if (val != 0.f) Hfr[(3*fi + r)*stride + (6*pb + col)] += val;
        }
    }
}

D void fill_trial_velocities(const WholeCtx &c, const SoftHere &H, const BrickComponent &cm, float alpha_dv) {
    const Soft &o = H.o;
    const Shared &s = *c.s; const EnvView &e = *c.e; const Whole &W = *s.whole;
    const float4 *v_trial = H.of(o.q, o.n);
    const float4 *dv_f    = H.of(o.r, o.n);
    V *v_now              = c.ss->look;
    V *d_node             = H.of(o.normal, o.n);
    for (int loc = threadIdx.x; loc < cm.cnt; loc += THREADS) {
        const int i = cm.lo + loc;
        if (o.parent && o.parent[i] > 0) {
            const int pb = o.parent[i];
            const V arm = lever(s, H, i, pb);
            v_now[i] = body_vel_now(s, e, W, pb, arm, alpha_dv);
            d_node[i] = W.goes[pb].v + cross(W.goes[pb].w, arm);
        } else if (o.node[i].mass > PINNED) {
            v_now[i] = v3(0);
            d_node[i] = v3(0);
        } else {
            const V dv = v3(dv_f[i]);
            v_now[i] = v3(v_trial[i]) + dv * alpha_dv;
            d_node[i] = dv;
        }
    }
    sync128();
}

// Fast check: does component cm have ANY active SRow contact at current (v_trial, W.gone)?
D bool brick_has_contact(const WholeCtx &c, const SoftHere &H, BrickWorkspace *Wk, const BrickComponent &cm) {
    const Soft &o = H.o;
    const SEnv &E = H.env();
    if (E.nrow <= 0) return false;
    fill_trial_velocities(c, H, cm, 0.f);
    const Shared &s = *c.s; const EnvView &e = *c.e; const Whole &W = *s.whole;
    const SRow *rows = H.rows(E.flip);
    const V *v_now = c.ss->look;
    const int lo = cm.lo, hi = lo + cm.cnt;
    float hit = 0.f;
    for (int cid = threadIdx.x; cid < E.nrow; cid += THREADS) {
        const SRow &r = rows[cid];
        const int n0 = r.a[0];
        if (n0 < lo || n0 >= hi) continue;
        V u = v3(0);
        for (int k = 0; k < 3; k++) if (r.a[k] >= 0) u += v_now[r.a[k]] * r.wa[k];
        for (int k = 0; k < 3; k++) if (r.b[k] >= lo && r.b[k] < hi) u -= v_now[r.b[k]] * r.wb[k];
        if (r.body > 0) u -= body_vel_now(s, e, W, r.body, r.arm, 0.f);
        const Stuff &st = o.stuff[o.node[n0].stuff];
        const Meet mt{r.n, r.side, r.sep + r.give, r.area, r.scale, r.mu};
        float jn = 0.f, kn = 0.f, kt = 0.f;
        meet(st, mt, u, c.h, jn, kn, kt);
        if (kn > 0.f || jn > 0.f || r.mu < 0.f) hit = 1.f;
    }
    return cond_block_max(Wk->red, hit) > 0.5f;
}

D float evaluate_brick_component(WholeCtx &c, const SoftHere &H, BrickWorkspace *Wk, const BrickComponent &cm,
                        float alpha_dv, bool assemble, bool slopes, bool first, bool *has_contact_out = nullptr) {
    const Soft &o = H.o;
    const Shared &s = *c.s; const EnvView &e = *c.e; const Whole &W = *s.whole;
    const int tid = threadIdx.x;
    const float h = c.h;
    const int lo = cm.lo, cnt = cm.cnt, hi = lo + cnt;
    const int ndof = 3 * cm.nfree, nr_dof = 6 * cm.nb_c;

    const float4 *v_base  = H.of(o.d, o.n);
    const float4 *force0  = H.of(o.force, o.n);
    const M3 *frames      = H.of(o.frame, o.nb);
    const V *locals       = H.of(o.local, o.stride() * o.nb);
    V *v_now              = c.ss->look;
    V *d_node             = H.of(o.normal, o.n);

    if (assemble) {
        if (slopes) {
            const int l_sz = (ndof * (ndof + 1)) / 2;
            for (int k = tid; k < l_sz; k += THREADS) Wk->L[k] = 0.f;
            for (int k = tid; k < ndof * nr_dof; k += THREADS) Wk->Hfr[k] = 0.f;
            for (int k = tid; k < nr_dof * nr_dof; k += THREADS) Wk->Hrr[k] = 0.f;
        }
        for (int k = tid; k < ndof; k += THREADS) Wk->Rf[k] = 0.f;
        for (int k = tid; k < nr_dof; k += THREADS) Wk->Rb[k] = 0.f;
    }

    fill_trial_velocities(c, H, cm, alpha_dv);

    // 2. Nodal inertia + gravity + exact soft_begin rest force + dynamic brick_force<false> (incl. slow damping!)
    float dir_deriv = 0.f;
    for (int loc = tid; loc < cnt; loc += THREADS) {
        const int i = lo + loc;
        const float m = o.node[i].mass;
        if (m > PINNED && (!o.parent || o.parent[i] <= 0)) continue;
        const V vn = v_now[i], vb = v3(v_base[i]);
        V grad_i = (vn - vb) * m - c.p->gravity * (h * m)
                 + v3(force0[i])
                 + brick_force<false>(o, frames, i, locals, v_now, h);
        const int fi = cm.fidx[loc];
        if (!assemble) {
            dir_deriv += dot(d_node[i], grad_i);
        } else if (fi >= 0) {
            Wk->Rf[3*fi + 0] += grad_i.x;
            Wk->Rf[3*fi + 1] += grad_i.y;
            Wk->Rf[3*fi + 2] += grad_i.z;
            if (slopes) {
                for (int d = 0; d < 3; d++)
                    Wk->L[lt_idx(3*fi + d, 3*fi + d)] += m;
            }
        } else if (o.parent && o.parent[i] > 0) {
            d_node[i] = grad_i; // stashed for deterministic ascending-loc root reduction below
        }
    }
    sync128();
    if (assemble && tid == 0 && o.parent) {
        for (int loc = 0; loc < cnt; loc++) {
            const int i = lo + loc;
            if (cm.fidx[loc] >= 0 || o.parent[i] <= 0) continue;
            const int pb = o.parent[i], pslot = find_body_slot(cm, pb);
            if (pslot < 0) continue;
            const V arm = lever(s, H, i, pb);
            add_wrench6(&Wk->Rb[6*pslot], d_node[i], arm, +1.f);
            if (slopes) {
                const float m = o.node[i].mass;
                const float M3m[3][3] = {{m,0,0},{0,m,0},{0,0,m}};
                add_k3_to_hrr(Wk->Hrr, nr_dof, pslot, pslot, arm, arm, M3m);
            }
        }
    }
    sync128();

    // 3. Deterministic atomic-free brick elastic Hessian (destination-row parallel in ascending brick order).
    if (assemble && slopes) {
        for (int row_id = tid; row_id < ndof; row_id += THREADS) {
            const int fa = row_id / 3, r = row_id % 3;
            const int va = lo + int(cm.free_loc[fa]);
            for (int bk_idx = 0; bk_idx < o.nb; bk_idx++) {
                const Brick &bk = o.brick[bk_idx];
                if (bk.v[0] < lo || bk.v[0] >= hi) continue;
                int a = -1;
                for (int k = 0; k < 8; k++) if (bk.v[k] == va) { a = k; break; }
                if (a < 0) continue;
                const M3 R = frames[bk_idx];
                const V *saved = locals + o.stride() * bk_idx;
                const float hdt = h * (h + o.stuff[o.node[bk.v[0]].stuff].slow);
                const bool is_rub = bk.rubber_volume > 0;
                const V e0 = v3(R.a.x, R.b.x, R.c.x), e1 = v3(R.a.y, R.b.y, R.c.y), e2 = v3(R.a.z, R.b.z, R.c.z);
                const V ca = is_rub ? times(R, saved[8 + a]) : v3(0);
                const float ca_r = (r == 0) ? ca.x : (r == 1 ? ca.y : ca.z);
                for (int j = 0; j < 8; j++) {
                    const int vj = bk.v[j];
                    const int fj = cm.fidx[vj - lo];
                    const bool pj_root = (fj < 0 && o.parent && o.parent[vj] > 0);
                    if (fj < 0 && !pj_root) continue;
                    if (fj >= 0 && fa < fj) continue;
                    const M3 K = bk.K[a][j];
                    const V c0 = times(R, K * e0), c1 = times(R, K * e1), c2 = times(R, K * e2);
                    const V cj = is_rub ? times(R, saved[8 + j]) : v3(0);
                    const float kr[3] = {
                        (((r == 0) ? c0.x : (r == 1 ? c0.y : c0.z)) + ca_r * cj.x) * hdt,
                        (((r == 0) ? c1.x : (r == 1 ? c1.y : c1.z)) + ca_r * cj.y) * hdt,
                        (((r == 0) ? c2.x : (r == 1 ? c2.y : c2.z)) + ca_r * cj.z) * hdt
                    };
                    if (fj >= 0) {
                        for (int col = 0; col < 3; col++) {
                            if (fa == fj && r < col) continue;
                            Wk->L[lt_idx(row_id, 3*fj + col)] += kr[col];
                        }
                    } else {
                        const int pb = o.parent[vj], pslot = find_body_slot(cm, pb);
                        if (pslot >= 0) {
                            const V arm_b = lever(s, H, vj, pb);
                            const V jb[6] = {
                                v3(1,0,0), v3(0,1,0), v3(0,0,1),
                                v3(0,-arm_b.z,arm_b.y), v3(arm_b.z,0,-arm_b.x), v3(-arm_b.y,arm_b.x,0)
                            };
                            for (int col = 0; col < 6; col++)
                                Wk->Hfr[row_id * nr_dof + 6*pslot + col] += kr[0]*jb[col].x + kr[1]*jb[col].y + kr[2]*jb[col].z;
                        }
                    }
                }
            }
        }
        if (tid == 0 && o.parent) {
            for (int bk_idx = 0; bk_idx < o.nb; bk_idx++) {
                const Brick &bk = o.brick[bk_idx];
                if (bk.v[0] < lo || bk.v[0] >= hi) continue;
                bool any_root = false;
                for (int k = 0; k < 8; k++) if (cm.fidx[bk.v[k] - lo] < 0 && o.parent[bk.v[k]] > 0) { any_root = true; break; }
                if (!any_root) continue;
                const M3 R = frames[bk_idx];
                const V *saved = locals + o.stride() * bk_idx;
                const float hdt = h * (h + o.stuff[o.node[bk.v[0]].stuff].slow);
                const bool is_rub = bk.rubber_volume > 0;
                const V e0 = v3(R.a.x, R.b.x, R.c.x), e1 = v3(R.a.y, R.b.y, R.c.y), e2 = v3(R.a.z, R.b.z, R.c.z);
                for (int a = 0; a < 8; a++) {
                    const int va = bk.v[a];
                    if (cm.fidx[va - lo] >= 0 || o.parent[va] <= 0) continue;
                    const int pa = o.parent[va], sa = find_body_slot(cm, pa);
                    if (sa < 0) continue;
                    const V arm_a = lever(s, H, va, pa);
                    const V ca = is_rub ? times(R, saved[8 + a]) : v3(0);
                    for (int j = 0; j < 8; j++) {
                        const int vj = bk.v[j];
                        if (cm.fidx[vj - lo] >= 0 || o.parent[vj] <= 0) continue;
                        const int pb = o.parent[vj], sb = find_body_slot(cm, pb);
                        if (sb < 0) continue;
                        const M3 K = bk.K[a][j];
                        const V c0 = times(R, K * e0), c1 = times(R, K * e1), c2 = times(R, K * e2);
                        const V cj = is_rub ? times(R, saved[8 + j]) : v3(0);
                        const float K3[3][3] = {
                            {(c0.x + ca.x*cj.x)*hdt, (c1.x + ca.x*cj.y)*hdt, (c2.x + ca.x*cj.z)*hdt},
                            {(c0.y + ca.y*cj.x)*hdt, (c1.y + ca.y*cj.y)*hdt, (c2.y + ca.y*cj.z)*hdt},
                            {(c0.z + ca.z*cj.x)*hdt, (c1.z + ca.z*cj.y)*hdt, (c2.z + ca.z*cj.z)*hdt}
                        };
                        add_k3_to_hrr(Wk->Hrr, nr_dof, sa, sb, arm_a, lever(s, H, vj, pb), K3);
                    }
                }
            }
        }
        sync128();
    }

    // 4. Component SRow contacts via shared meet() law (parallel screen + deterministic ascending-cid assembly).
    SEnv &E = H.env();
    const SRow *rows = H.rows(E.flip);
    const int nwords = min(ACT_MASK_WORDS, (E.nrow + 31) / 32);
    if (assemble) {
        for (int w = tid; w < nwords; w += THREADS) Wk->act_mask[w] = 0u;
        sync128();
    }
    float local_hit = 0.f;
    for (int cid = tid; cid < E.nrow; cid += THREADS) {
        const SRow &r = rows[cid];
        const int n0 = r.a[0];
        if (n0 < lo || n0 >= hi) continue;
        if (assemble && first && !c.retry) contact_owner_claim(s.owner, CDOM_SOFT, cid);

        V u = v3(0), du = v3(0);
        for (int k = 0; k < 3; k++) if (r.a[k] >= 0) {
            u += v_now[r.a[k]] * r.wa[k]; du += d_node[r.a[k]] * r.wa[k];
        }
        for (int k = 0; k < 3; k++) if (r.b[k] >= lo && r.b[k] < hi) {
            u -= v_now[r.b[k]] * r.wb[k]; du -= d_node[r.b[k]] * r.wb[k];
        }
        if (r.body > 0) {
            u  -= body_vel_now(s, e, W, r.body, r.arm, alpha_dv);
            du -= W.goes[r.body].v + cross(W.goes[r.body].w, r.arm);
        }
        const Stuff &st = o.stuff[o.node[n0].stuff];
        const Meet mt{r.n, r.side, r.sep + r.give, r.area, r.scale, r.mu};
        float jn = 0.f, kn = 0.f, kt = 0.f;
        const V j_imp = meet(st, mt, u, h, jn, kn, kt);
        if (!(kn > 0.f) && !(jn > 0.f) && r.mu >= 0.f) continue;
        local_hit = 1.f;
        if (!assemble) {
            dir_deriv -= dot(du, j_imp);
        } else if ((cid >> 5) < ACT_MASK_WORDS) {
            atomicOr(&Wk->act_mask[cid >> 5], 1u << (cid & 31));
        }
    }
    sync128();
    if (assemble && tid == 0) {
        for (int w = 0; w < nwords; w++) {
            uint32_t mask = Wk->act_mask[w];
            while (mask) {
                const int bit = __ffs(mask) - 1;
                mask &= mask - 1;
                const int cid = (w << 5) + bit;
                const SRow &r = rows[cid];
                const int n0 = r.a[0];
                int nds[6]; float ws[6]; int nnd = 0;
                V u = v3(0);
                for (int k = 0; k < 3; k++) if (r.a[k] >= 0) {
                    u += v_now[r.a[k]] * r.wa[k];
                    if (r.a[k] >= lo && r.a[k] < hi) { nds[nnd] = r.a[k]; ws[nnd++] = r.wa[k]; }
                }
                for (int k = 0; k < 3; k++) if (r.b[k] >= lo && r.b[k] < hi) {
                    u -= v_now[r.b[k]] * r.wb[k];
                    nds[nnd] = r.b[k]; ws[nnd++] = -r.wb[k];
                }
                if (r.body > 0) u -= body_vel_now(s, e, W, r.body, r.arm, alpha_dv);
                const Stuff &st = o.stuff[o.node[n0].stuff];
                const Meet mt{r.n, r.side, r.sep + r.give, r.area, r.scale, r.mu};
                float jn = 0.f, kn = 0.f, kt = 0.f;
                const V j_imp = meet(st, mt, u, h, jn, kn, kt);
                for (int k = 0; k < nnd; k++) {
                    const int nd = nds[k]; const float wk = ws[k];
                    const int fi = cm.fidx[nd - lo];
                    if (fi >= 0) {
                        Wk->Rf[3*fi+0] -= j_imp.x * wk;
                        Wk->Rf[3*fi+1] -= j_imp.y * wk;
                        Wk->Rf[3*fi+2] -= j_imp.z * wk;
                    } else if (o.parent && o.parent[nd] > 0) {
                        const int ps = find_body_slot(cm, o.parent[nd]);
                        if (ps >= 0) add_wrench6(&Wk->Rb[6*ps], j_imp, lever(s, H, nd, o.parent[nd]), -wk);
                    }
                }
                const int p_body = (r.body > 0) ? find_body_slot(cm, r.body) : -1;
                if (p_body >= 0) add_wrench6(&Wk->Rb[6*p_body], j_imp, r.arm, +1.f);

                if (!slopes || !(kn > 0.f)) continue;
                const float un = dot(u, r.n);
                const V to = r.side + (u - r.n * un) * h;
                const float l = len(to);
                const float firm = h * r.area * (r.mu < 0 ? GLUED : st.side);
                const bool sliding = (r.mu >= 0 && l > 1e-12f && firm * l > r.mu * jn);
                const V tdir = sliding ? (to / l) : v3(0);
                const float nv[3] = {r.n.x, r.n.y, r.n.z}, tv[3] = {tdir.x, tdir.y, tdir.z};
                float K3[3][3];
                for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) {
                    float v_ = (kn - kt)*nv[a]*nv[b] + (a == b ? kt : 0.f);
                    if (sliding) v_ -= 0.98f * kt * tv[a] * tv[b];
                    K3[a][b] = v_;
                }
                for (int ka = 0; ka < nnd; ka++) {
                    const int na = nds[ka], fa = cm.fidx[na - lo]; const float wa = ws[ka];
                    const bool ra_root = (fa < 0 && o.parent && o.parent[na] > 0);
                    for (int kb = 0; kb < nnd; kb++) {
                        const int nb_ = nds[kb], fb = cm.fidx[nb_ - lo]; const float wb = ws[kb];
                        const bool rb_root = (fb < 0 && o.parent && o.parent[nb_] > 0);
                        if (fa >= 0 && fb >= 0) {
                            if (fa < fb) continue;
                            for (int row = 0; row < 3; row++) for (int col = 0; col < 3; col++) {
                                if (fa == fb && row < col) continue;
                                Wk->L[lt_idx(3*fa + row, 3*fb + col)] += K3[row][col] * wa * wb;
                            }
                        } else if (fa >= 0 && rb_root) {
                            const int ps = find_body_slot(cm, o.parent[nb_]);
                            if (ps >= 0) add_k3_to_hfr(Wk->Hfr, nr_dof, fa, ps, lever(s, H, nb_, o.parent[nb_]), K3, wa * wb);
                        } else if (ra_root && rb_root) {
                            const int sa = find_body_slot(cm, o.parent[na]), sb = find_body_slot(cm, o.parent[nb_]);
                            if (sa >= 0 && sb >= 0)
                                add_k3_to_hrr(Wk->Hrr, nr_dof, sa, sb, lever(s, H, na, o.parent[na]), lever(s, H, nb_, o.parent[nb_]), K3, wa * wb);
                        }
                    }
                    if (p_body >= 0 && fa >= 0)
                        add_k3_to_hfr(Wk->Hfr, nr_dof, fa, p_body, r.arm, K3, -wa);
                    if (p_body >= 0 && ra_root) {
                        const int ps = find_body_slot(cm, o.parent[na]);
                        if (ps >= 0) {
                            add_k3_to_hrr(Wk->Hrr, nr_dof, ps, p_body, lever(s, H, na, o.parent[na]), r.arm, K3, -wa);
                            add_k3_to_hrr(Wk->Hrr, nr_dof, p_body, ps, r.arm, lever(s, H, na, o.parent[na]), K3, -wa);
                        }
                    }
                }
                if (p_body >= 0) add_k3_to_hrr(Wk->Hrr, nr_dof, p_body, p_body, r.arm, r.arm, K3, +1.f);
            }
        }
    }
    sync128();
    if (has_contact_out) *has_contact_out = cond_block_max(Wk->red, local_hit) > 0.5f;
    return assemble ? 0.f : cond_block_sum(Wk->red, dir_deriv);
}

// Parallel 128-thread in-place packed Cholesky L*L^T = H_ff + right-looking 128-thread triangular solve.
D void factor_and_condense(BrickWorkspace *Wk, float *W_out, const BrickComponent &cm, int ci, WholeExtElem *el, WholeExtTable *T) {
    const int tid = threadIdx.x;
    const int ndof = 3 * cm.nfree;
    const int nr_dof = 6 * cm.nb_c;
    const int ncol = 1 + nr_dof;
    float *L = Wk->L;

    // 1. Parallel Cholesky on packed lower triangle L (store inv_lkk on diagonal AFTER sync128 to avoid warp race!)
    for (int k = 0; k < ndof; k++) {
        const float d = L[lt_idx(k, k)];
        const float inv_lkk = (d > 1e-18f) ? rsqrtf(d) : 1e9f;
        for (int i = k + 1 + tid; i < ndof; i += THREADS) L[lt_idx(i, k)] *= inv_lkk;
        sync128();
        if (tid == 0) L[lt_idx(k, k)] = inv_lkk;
        const int rem = ndof - (k + 1);
        const int pairs = (rem * (rem + 1)) / 2;
        for (int p = tid; p < pairs; p += THREADS) {
            int ii = int((__fsqrt_rn(8.f * float(p) + 1.f) - 1.f) * 0.5f);
            while (((ii + 1) * (ii + 2)) / 2 <= p) ii++;
            while ((ii * (ii + 1)) / 2 > p) ii--;
            const int jj = p - (ii * (ii + 1)) / 2;
            const int i = k + 1 + ii, j = k + 1 + jj;
            L[lt_idx(i, j)] -= L[lt_idx(i, k)] * L[lt_idx(j, k)];
        }
        sync128();
    }

    // 2. Copy [Rf, Hfr] into W_out[row * MAX_WRHS + col]
    for (int k = tid; k < ndof * ncol; k += THREADS) {
        const int row = k / ncol, col = k % ncol;
        W_out[row * MAX_WRHS + col] = (col == 0) ? Wk->Rf[row] : Wk->Hfr[row * nr_dof + (col - 1)];
    }
    sync128();

    // 3a. Right-looking 128-thread parallel forward solve L * Y = B (all 128 threads active!)
    for (int j = 0; j < ndof; j++) {
        const float inv_ljj = L[lt_idx(j, j)];
        for (int col = tid; col < ncol; col += THREADS) W_out[j * MAX_WRHS + col] *= inv_ljj;
        sync128();
        const int rem = ndof - 1 - j;
        const int tot = rem * ncol;
        for (int p = tid; p < tot; p += THREADS) {
            const int i = j + 1 + p / ncol, col = p % ncol;
            W_out[i * MAX_WRHS + col] -= L[lt_idx(i, j)] * W_out[j * MAX_WRHS + col];
        }
        sync128();
    }

    // 3b. Right-looking 128-thread parallel backward solve L^T * X = Y (contiguous row reads of L!)
    for (int i = ndof - 1; i >= 0; i--) {
        const float inv_lii = L[lt_idx(i, i)];
        for (int col = tid; col < ncol; col += THREADS) W_out[i * MAX_WRHS + col] *= inv_lii;
        sync128();
        const int row0 = (i * (i + 1)) / 2;
        const int tot = i * ncol;
        for (int p = tid; p < tot; p += THREADS) {
            const int j = p / ncol, col = p % ncol;
            W_out[j * MAX_WRHS + col] -= L[row0 + j] * W_out[i * MAX_WRHS + col];
        }
        sync128();
    }

    // 4. Exact soft contribution to directional derivative at alpha=0: fall_ci = Rf^T * H_ff^-1 * Rf
    float local_fall = 0.f;
    for (int i = tid; i < ndof; i += THREADS) local_fall += Wk->Rf[i] * W_out[i * MAX_WRHS + 0];
    const float tot_fall = cond_block_sum(Wk->red, local_fall);
    if (tid == 0) Wk->comp_fall[ci] = tot_fall;

    if (!el || cm.nb_c == 0) { sync128(); return; }

    // 5. Condense exact r_eff = -(Rb - Hfr^T * inv_Rf) (+impulse sign!) and S_{pq} = Hrr - Hfr^T * inv_Hfr
    for (int c_idx = tid; c_idx < nr_dof; c_idx += THREADS) {
        float val = Wk->Rb[c_idx];
        for (int i = 0; i < ndof; i++) val -= Wk->Hfr[i * nr_dof + c_idx] * W_out[i * MAX_WRHS + 0];
        el->r[c_idx / 6][c_idx % 6] = -val;
    }
    const int nb_c = cm.nb_c;
    const int nblk = (nb_c * (nb_c + 1)) / 2;
    for (int k = tid; k < nblk * 36; k += THREADS) {
        const int b = k / 36, rc = k % 36, r = rc / 6, col = rc % 6;
        int p = 0, rem = b;
        while (rem >= nb_c - p) { rem -= (nb_c - p); p++; }
        const int q = p + rem;
        const int gr = 6 * p + r, gc = 6 * q + col;
        float val = Wk->Hrr[gr * nr_dof + gc];
        for (int i = 0; i < ndof; i++) val -= Wk->Hfr[i * nr_dof + gr] * W_out[i * MAX_WRHS + 1 + gc];
        T->K[el->block0 + b][rc] = val;
    }
    sync128();
}
