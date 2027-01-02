// Exact multi-body Schur condensation of small brick solids (n <= 48/comp: clips, pads, stoppers)
// and modal spring banks (Bank) directly into whole_tick.h's coupled Newton solve.
// Reuse scratch space in o.press and o.face without extra static shared memory.
#include "unified_iface.h"
#include "cable.h"
#include "soft_shared.h"

namespace {
#include "elastic.h"

D bool cond_active(const WholeCtx &c) {
    if (!c.biased || !c.soft || !c.s->ext) return false;
    if (!small_soft(*c.soft)) return false;
    if (c.cable && c.cable->nmixed > 0) return false; // mixed cable-soft routed to the large-system PCG solver
    return true;
}

D float cond_block_sum(float *red4, float val) {
    const int tid = threadIdx.x, lane = tid & (WARP-1), warp = tid >> WARP_SHIFT;
    for (int o = WARP>>1; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffff, val, o);
    if (!lane) red4[warp] = val;
    sync128();
    float out = red4[0]; for (int w = 1; w < WARPS; w++) out += red4[w];
    sync128();
    return out;
}

D float cond_block_max(float *red4, float val) {
    const int tid = threadIdx.x, lane = tid & (WARP-1), warp = tid >> WARP_SHIFT;
    for (int o = WARP>>1; o > 0; o >>= 1) val = fmaxf(val, __shfl_down_sync(0xffffffff, val, o));
    if (!lane) red4[warp] = val;
    sync128();
    float out = red4[0]; for (int w = 1; w < WARPS; w++) out = fmaxf(out, red4[w]);
    sync128();
    return out;
}

// Rigid body velocity at world point (s.kin[b].x + arm) including Whole::gone[b] (+ optional alpha * W.goes[b]).
D V body_vel_now(const Shared &s, const EnvView &e, const Whole &W, int b, V arm, float alpha_goes = 0.f) {
    if (b <= 0) return v3(0);
    V u = at_v(s, e, b, arm);
    const Twist &g = W.gone[b];
    u += g.v + cross(g.w, arm);
    if (alpha_goes != 0.f) {
        const Twist &gs = W.goes[b];
        u += (gs.v + cross(gs.w, arm)) * alpha_goes;
    }
    return u;
}

D void add_wrench6(float *dst6, V f, V arm, float scale = 1.f) {
    const V fs = f * scale, ts = cross(arm, fs);
    dst6[0] += fs.x; dst6[1] += fs.y; dst6[2] += fs.z;
    dst6[3] += ts.x; dst6[4] += ts.y; dst6[5] += ts.z;
}

#include "bank_condense.h"
#include "brick_condense.h"
} // anonymous namespace

__device__ __noinline__ void small_pre_build(WholeCtx &c) {
    if (!cond_active(c)) return;
    const Soft &o = *c.soft;
    if (o.bank.n > 0) { bank_pre_build(c); return; }

    const SoftHere H{o, size_t(c.en)};
    BrickWorkspace *Wk = brick_workspace(H);
    SEnv &E = H.env();
    const SRow *rows = H.rows(E.flip);

    const float4 *v_in = H.v();
    float4 *v_base = H.of(o.d, o.n), *v_trial = H.of(o.q, o.n), *dv_f = H.of(o.r, o.n);
    for (int i = threadIdx.x; i < o.n; i += THREADS) {
        const float4 vi = (o.node[i].mass > PINNED && (!o.parent || o.parent[i] <= 0))
                        ? make_float4(0, 0, 0, 0) : v_in[i];
        v_base[i] = vi;
        v_trial[i] = vi;
        dv_f[i] = make_float4(0, 0, 0, 0);
    }

    if (threadIdx.x == 0) {
        int nc = 0;
        Wk->any_contact = 0;
        for (int lo = 0; lo < o.n && nc < MAX_COMP; ) {
            const int cnt = o.ranges[lo].y;
            if (cnt <= 0) break;
            BrickComponent &cm = Wk->comp[nc];
            cm.lo = lo; cm.cnt = cnt; cm.nfree = 0; cm.nb_c = 0; cm.cached_lin = 0;
            Wk->comp_fall[nc] = 0.f;
            for (int loc = 0; loc < cnt; loc++) {
                const int i = lo + loc;
                if (o.parent && o.parent[i] > 0) {
                    cm.fidx[loc] = -1;
                    add_body_unique(cm, o.parent[i], c.body);
                } else if (o.node[i].mass > PINNED) {
                    cm.fidx[loc] = -1;
                } else {
                    cm.free_loc[cm.nfree] = uint8_t(loc);
                    cm.fidx[loc] = cm.nfree++;
                    if (o.parent && o.parent[i] < 0) add_body_unique(cm, -o.parent[i], c.body);
                }
            }
            for (int cid = 0; cid < E.nrow; cid++) {
                const SRow &r = rows[cid];
                if (r.a[0] >= lo && r.a[0] < lo + cnt && r.body > 0)
                    add_body_unique(cm, r.body, c.body);
            }
            for (int p = 0; p < cm.nb_c; p++)
                for (int q = p; q < cm.nb_c; q++)
                    ext_add_body_edge(c.s->ext, c.body, *c.p, c.nb, cm.bodies[p], cm.bodies[q]);
            nc++;
            lo += cnt;
        }
        Wk->ncomp = nc;
    }
    sync128();
}

__device__ __noinline__ void small_linearize(WholeCtx &c, bool slopes, float share, bool first) {
    if (!cond_active(c)) return;
    const Soft &o = *c.soft;
    if (o.bank.n > 0) { bank_linearize(c, slopes, share, first); return; }

    const SoftHere H{o, size_t(c.en)};
    BrickWorkspace *Wk = brick_workspace(H);
    const Whole &W = *c.s->whole;
    if (slopes && threadIdx.x == 0) Wk->any_contact = 0;
    sync128();

    for (int ci = 0; ci < Wk->ncomp; ci++) {
        BrickComponent &cm = Wk->comp[ci];
        float *W_sol = brick_solution(H, ci);
        const int ndof = 3 * cm.nfree, nr_dof = 6 * cm.nb_c;
        const int nblk = (cm.nb_c * (cm.nb_c + 1)) / 2;

        // Fast exact linear cache path on step >= 1 when component has zero active contacts!
        if (slopes && !first && cm.cached_lin) {
            if (!brick_has_contact(c, H, Wk, cm)) {
                // Compute dvr = W.gone[bodies] - vr0
                for (int p = threadIdx.x; p < cm.nb_c; p += THREADS) {
                    const Twist &g = W.gone[cm.bodies[p]];
                    Wk->Rb[6*p + 0] = g.v.x - cm.vr0[6*p + 0]; Wk->Rb[6*p + 1] = g.v.y - cm.vr0[6*p + 1]; Wk->Rb[6*p + 2] = g.v.z - cm.vr0[6*p + 2];
                    Wk->Rb[6*p + 3] = g.w.x - cm.vr0[6*p + 3]; Wk->Rb[6*p + 4] = g.w.y - cm.vr0[6*p + 4]; Wk->Rb[6*p + 5] = g.w.z - cm.vr0[6*p + 5];
                }
                sync128();
                if (cm.nb_c > 0) {
                    if (threadIdx.x == 0) {
                        const int ei = ext_alloc_elem(c.s->ext, EXT_SOFT_CONDENSED, short(ci), uint8_t(cm.nb_c), cm.bodies);
                        Wk->red[0] = __int_as_float(ei);
                    }
                    sync128();
                    const int ei = __float_as_int(Wk->red[0]);
                    if (ei >= 0) {
                        WholeExtElem &el = c.s->ext->elem[ei];
                        for (int k = threadIdx.x; k < nblk * 36; k += THREADS)
                            c.s->ext->K[el.block0 + k/36][k%36] = cm.S_cache[k/36][k%36];
                        for (int k = threadIdx.x; k < nr_dof; k += THREADS) {
                            const int p = k / 6, r = k % 6;
                            float val = cm.r_eff0[k];
                            for (int q = 0; q < cm.nb_c; q++) {
                                const bool tr = (p > q);
                                const float *S = cm.S_cache[tr ? ext_tri_idx(cm.nb_c, q, p) : ext_tri_idx(cm.nb_c, p, q)];
                                for (int col = 0; col < 6; col++)
                                    val -= (tr ? S[6*col + r] : S[6*r + col]) * Wk->Rb[6*q + col];
                            }
                            el.r[p][r] = val;
                        }
                    }
                }
                // Update W_sol[:, 0] = W0_col0 + (v_trial - v_base) + W_sol[:, 1..nr_dof] * dvr, and exact comp_fall
                const float4 *v_base = H.of(o.d, o.n), *v_trial = H.of(o.q, o.n), *force0 = H.of(o.force, o.n);
                const M3 *frames = H.of(o.frame, o.nb); const V *locals = H.of(o.local, o.stride() * o.nb);
                fill_trial_velocities(c, H, cm, 0.f);
                float local_fall = 0.f;
                for (int loc = threadIdx.x; loc < cm.cnt; loc += THREADS) {
                    const int fi = cm.fidx[loc];
                    if (fi < 0) continue;
                    const int i = cm.lo + loc;
                    const float m = o.node[i].mass;
                    const V dv_tr = v3(v_trial[i]) - v3(v_base[i]);
                    const V grad_i = (c.ss->look[i] - v3(v_base[i])) * m - c.p->gravity * (c.h * m)
                                   + v3(force0[i]) + brick_force<false>(o, frames, i, locals, c.ss->look, c.h);
                    const float dv_a[3] = {dv_tr.x, dv_tr.y, dv_tr.z};
                    const float g_a[3] = {grad_i.x, grad_i.y, grad_i.z};
                    for (int r = 0; r < 3; r++) {
                        const int row = 3 * fi + r;
                        float w0 = cm.W0_col0[row] + dv_a[r];
                        for (int col = 0; col < nr_dof; col++) w0 += W_sol[row * MAX_WRHS + 1 + col] * Wk->Rb[col];
                        W_sol[row * MAX_WRHS + 0] = w0;
                        local_fall += g_a[r] * w0;
                    }
                }
                const float tot_fall = cond_block_sum(Wk->red, local_fall);
                if (threadIdx.x == 0) Wk->comp_fall[ci] = tot_fall;
                sync128();
                continue;
            }
            if (threadIdx.x == 0) cm.cached_lin = 0;
            sync128();
        }

        bool has_c = false;
        evaluate_brick_component(c, H, Wk, cm, 0.f, true, slopes, first, &has_c);
        if (has_c && threadIdx.x == 0) { Wk->any_contact = 1; cm.cached_lin = 0; }
        sync128();

        if (cm.nb_c == 0) {
            if (slopes) {
                factor_and_condense(Wk, W_sol, cm, ci, nullptr, c.s->ext);
                if (first && !has_c) {
                    for (int row = threadIdx.x; row < ndof; row += THREADS) cm.W0_col0[row] = W_sol[row * MAX_WRHS + 0];
                    if (threadIdx.x == 0) cm.cached_lin = 1;
                    sync128();
                }
            }
            continue;
        }
        if (threadIdx.x == 0) {
            const int ei = ext_alloc_elem(c.s->ext, EXT_SOFT_CONDENSED, short(ci), uint8_t(cm.nb_c), cm.bodies);
            Wk->red[0] = __int_as_float(ei);
        }
        sync128();
        const int ei = __float_as_int(Wk->red[0]);
        if (ei < 0) continue;
        WholeExtElem &el = c.s->ext->elem[ei];
        if (slopes) {
            factor_and_condense(Wk, W_sol, cm, ci, &el, c.s->ext);
            if (first && !has_c) {
                for (int p = threadIdx.x; p < cm.nb_c; p += THREADS) {
                    const Twist &g = W.gone[cm.bodies[p]];
                    cm.vr0[6*p + 0] = g.v.x; cm.vr0[6*p + 1] = g.v.y; cm.vr0[6*p + 2] = g.v.z;
                    cm.vr0[6*p + 3] = g.w.x; cm.vr0[6*p + 4] = g.w.y; cm.vr0[6*p + 5] = g.w.z;
                }
                for (int k = threadIdx.x; k < nr_dof; k += THREADS) cm.r_eff0[k] = el.r[k / 6][k % 6];
                for (int k = threadIdx.x; k < nblk * 36; k += THREADS) cm.S_cache[k/36][k%36] = c.s->ext->K[el.block0 + k/36][k%36];
                for (int row = threadIdx.x; row < ndof; row += THREADS) cm.W0_col0[row] = W_sol[row * MAX_WRHS + 0];
                if (threadIdx.x == 0) cm.cached_lin = 1;
                sync128();
            }
        } else {
            for (int k = threadIdx.x; k < nr_dof; k += THREADS)
                el.r[k / 6][k % 6] = -Wk->Rb[k];
            sync128();
        }
    }
    ext_gather_to_whole(c, slopes);
}

__device__ __noinline__ void small_coupled_step(WholeCtx &c) {
    if (!cond_active(c)) return;
    const Soft &o = *c.soft;
    if (o.bank.n > 0) { bank_coupled_step(c); return; }

    const SoftHere H{o, size_t(c.en)};
    BrickWorkspace *Wk = brick_workspace(H);
    const Whole &W = *c.s->whole;
    float4 *dv_f = H.of(o.r, o.n);

    float fall_sum = 0.f;
    for (int ci = 0; ci < Wk->ncomp; ci++) {
        const BrickComponent &cm = Wk->comp[ci];
        fall_sum += Wk->comp_fall[ci];
        const float *W_sol = brick_solution(H, ci);
        for (int p = threadIdx.x; p < cm.nb_c; p += THREADS) {
            const Twist tw = body_twist_delta(*c.s, c.body, *c.e, *c.p, cm.bodies[p], W.d);
            Wk->Rb[6*p + 0] = tw.v.x; Wk->Rb[6*p + 1] = tw.v.y; Wk->Rb[6*p + 2] = tw.v.z;
            Wk->Rb[6*p + 3] = tw.w.x; Wk->Rb[6*p + 4] = tw.w.y; Wk->Rb[6*p + 5] = tw.w.z;
        }
        sync128();
        const int nr_dof = 6 * cm.nb_c;
        for (int loc = threadIdx.x; loc < cm.cnt; loc += THREADS) {
            const int fi = cm.fidx[loc];
            if (fi < 0) continue;
            float dv[3];
            for (int r = 0; r < 3; r++) {
                const int row = 3 * fi + r;
                float s_val = W_sol[row * MAX_WRHS + 0];
                for (int col = 0; col < nr_dof; col++)
                    s_val += W_sol[row * MAX_WRHS + 1 + col] * Wk->Rb[col];
                dv[r] = -s_val;
            }
            dv_f[cm.lo + loc] = make_float4(dv[0], dv[1], dv[2], 0.f);
        }
        sync128();
    }
    if (threadIdx.x == 0) c.s->ext->fall += fall_sum;
    sync128();
}

__device__ __noinline__ void small_steep(WholeCtx &c, float alpha, float share) {
    if (!cond_active(c)) return;
    const Soft &o = *c.soft;
    if (o.bank.n > 0) { bank_steep(c, alpha, share); return; }

    const SoftHere H{o, size_t(c.en)};
    BrickWorkspace *Wk = brick_workspace(H);
    float total = 0.f;
    for (int ci = 0; ci < Wk->ncomp; ci++)
        total += evaluate_brick_component(c, H, Wk, Wk->comp[ci], alpha, false, false, false);
    if (threadIdx.x == 0) c.s->ext->line_dir_deriv += total;
    sync128();
}

__device__ __noinline__ void small_error(WholeCtx &c, float alpha, float share, float *worst, float *rough) {
    if (!cond_active(c)) return;
    if (c.soft->bank.n > 0) bank_error(c, alpha, share, worst, rough);
}

__device__ __noinline__ void small_refresh(WholeCtx &c, float share, bool gradual, float relax) {
    if (!cond_active(c)) return;
    if (c.soft->bank.n > 0) bank_refresh(c, share, gradual, relax);
}

__device__ __noinline__ void small_advance(WholeCtx &c, float alpha, float share, bool take) {
    if (!cond_active(c)) return;
    const Soft &o = *c.soft;
    if (o.bank.n > 0) { bank_advance(c, share, take); return; }

    const SoftHere H{o, size_t(c.en)};
    BrickWorkspace *Wk = brick_workspace(H);
    float4 *v_trial = H.of(o.q, o.n);
    const float4 *dv_f = H.of(o.r, o.n);
    float vmax = 0.f, vscale = 0.f;
    for (int i = threadIdx.x; i < o.n; i += THREADS) {
        if ((!o.parent || o.parent[i] <= 0) && o.node[i].mass <= PINNED) {
            const V dv = v3(dv_f[i]) * alpha;
            const V vn = v3(v_trial[i]) + dv;
            v_trial[i] = f4(vn);
            vmax = fmaxf(vmax, fmaxf(fabsf(dv.x), fmaxf(fabsf(dv.y), fabsf(dv.z))));
            vscale = fmaxf(vscale, fmaxf(fabsf(vn.x), fmaxf(fabsf(vn.y), fabsf(vn.z))));
        }
    }
    const float peak = cond_block_max(Wk->red, vmax);
    const float sc   = cond_block_max(Wk->red, vscale);
    if (threadIdx.x == 0) {
        // Pure linear elastic (no active contacts) is exact after a full step (alpha == 1).
        // With active contacts, discount float32 Cholesky conditioning floor (~1e-4 * |v|) so stiff clips don't spin 40 iters.
        const float res = (!Wk->any_contact)
                        ? (1.f - alpha) * peak
                        : fmaxf(0.f, peak - 1e-4f * sc);
        c.s->ext->max_res = fmaxf(c.s->ext->max_res, res);
    }
    sync128();
}

__device__ __noinline__ void small_restart(WholeCtx &c, bool restore) {
    if (!cond_active(c)) return;
    const Soft &o = *c.soft;
    if (o.bank.n > 0) { bank_restart(c, restore); return; }

    const SoftHere H{o, size_t(c.en)};
    BrickWorkspace *Wk = brick_workspace(H);
    const int tid = threadIdx.x;
    if (restore) {
        const float4 *v_base = H.of(o.d, o.n);
        float4 *v_trial = H.of(o.q, o.n), *dv_f = H.of(o.r, o.n);
        for (int i = tid; i < o.n; i += THREADS) {
            v_trial[i] = v_base[i];
            dv_f[i] = make_float4(0, 0, 0, 0);
        }
        if (tid == 0) {
            Wk->any_contact = 0;
            for (int ci = 0; ci < Wk->ncomp; ci++) Wk->comp[ci].cached_lin = 0;
        }
    }
    sync128();
}

__device__ __noinline__ void small_post_substep(WholeCtx &c) {
    if (!cond_active(c)) return;
    const Soft &o = *c.soft;
    if (o.bank.n > 0) { bank_post_substep(c); return; }

    const SoftHere H{o, size_t(c.en)};
    const Shared &s = *c.s; const EnvView &e = *c.e; const Whole &W = *s.whole;
    float4 *v_out = H.v();
    const float4 *v_trial = H.of(o.q, o.n);
    for (int i = threadIdx.x; i < o.n; i += THREADS) {
        if (o.parent && o.parent[i] > 0) {
            const int pb = o.parent[i];
            v_out[i] = f4(body_vel_now(s, e, W, pb, lever(s, H, i, pb)));
        } else if (o.node[i].mass > PINNED) {
            v_out[i] = make_float4(0, 0, 0, 0);
        } else {
            v_out[i] = v_trial[i];
        }
    }
    sync128();
}
