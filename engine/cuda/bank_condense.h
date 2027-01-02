// Eliminates every unique modal amplitude (1 or 64 shared_mode rows) exactly
// with full oblique (normal-tangent) coupling and CONTACT_MISS conditioning.

constexpr int MAX_BMODE = 36;
constexpr int MAX_BFING = 256;

struct BankDisk { float cap_n, prior_load, prior_error; };

struct BankWork {
    int nmode;
    int ei;
    int nb_c;
    int mode_amp[MAX_BMODE];
    int8_t amp_to_m[MAX_BFING];
    float im[MAX_BMODE];
    float dq[MAX_BMODE];
    float dq_acc[MAX_BMODE];
    float ddq[MAX_BMODE];
    float Haa[MAX_BMODE];
    float inv_Haa[MAX_BMODE];
    float Ra[MAX_BMODE];
    float Har[MAX_BMODE][6 * EXT_MAX_BODY];
    float dx_r[6 * EXT_MAX_BODY];
    V j_init[MAX_BFING];
    BankDisk disk[MAX_BFING];
    float mode_j[MAX_BFING];
    float red[4];
};
static_assert(sizeof(BankWork) <= sizeof(SoftShared::look), "BankWork fits in SoftShared::look");

D BankWork *bank_work(const WholeCtx &c) {
    return reinterpret_cast<BankWork *>(c.ss->look);
}

D int bank_amp(const Finger &f, int i) { return i - max(0, f.sector - 3); }
D float bank_im(const Finger &f, float h) { return 1.f / (f.mass + h*(h + f.slow)*f.stiff); }

D int bank_find_mode(const BankWork *Bw, int amp) {
    if (amp >= 0 && amp < MAX_BFING) return int(Bw->amp_to_m[amp]);
    for (int m = 0; m < Bw->nmode; m++) if (Bw->mode_amp[m] == amp) return m;
    return -1;
}

struct BankEval {
    V jtot;
    float jn, dn, dt;
    V z;
    float R;
};

D float bank_m_inv(const Shared &s, int ba, int bb, V ra, V rb, V n) {
    float m = 0.f;
    if (ba > 0) { const V a = cross(ra, n); m += s.kin[ba].invm + dot(a, s.kin[ba].I * a); }
    if (bb > 0) { const V b = cross(rb, n); m += s.kin[bb].invm + dot(b, s.kin[bb].I * b); }
    return m;
}

D float bank_inv_m_eff(const Shared &s, const Body *body, const EnvView &e,
                       const Finger &f, const Bearing &r, float im) {
    float m = bank_m_inv(s, f.body, r.b, r.r, r.arm, r.n);
    if (f.sector >= 0) {
        m += im * len2(r.mode);
    } else {
        const int eb = -f.sector;
        const Body &end = body[eb];
        const float inv_eb = (end.on && end.tie) ? e.tie[end.tie - 1].free : end.invI.a.x;
        m += inv_eb * len2(r.mode);
    }
    return m;
}

// Freeze the normal cap during line search as in whole_tick.h.
D BankEval bank_law(const Bearing &r, float inv_m_eff, float h, V u, float share, float cap_n) {
    const float sh = fmaxf(share, 0.01f);
    const float R = fmaxf(inv_m_eff, 1e-4f) * sh;
    const float lam_n = dot(r.j, r.n);
    const float un = dot(u, r.n);
    const float jn = fmaxf(0.f, lam_n - (un + r.gap / h) / R);
    const float dn = (jn > 0.f) ? 1.f / R : 0.f;
    const V vt = u - r.n * un;
    const V lam_t = r.j - r.n * lam_n;
    V jt = lam_t - vt / R;
    const float jl = len(jt);
    const float cap = r.mu * fmaxf(0.f, cap_n);
    float dt = 0.f;
    V z = v3(0);
    if (cap == 0.f) {
        jt = v3(0);
    } else if (jl <= cap) {
        dt = 1.f / R;
    } else {
        const float k = cap / jl;
        z = jt / jl;
        jt = z * cap;
        dt = k / R;
    }
    return {r.n * jn + jt, jn, dn, dt, z, R};
}

// Guaranteed-PSD 3x3 contact tangent stiffness.
D void bank_build_k3(const Bearing &r, const BankEval &ev, float K3[3][3]) {
    const float nv[3] = {r.n.x, r.n.y, r.n.z};
    const float zv[3] = {ev.z.x, ev.z.y, ev.z.z};
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++)
        K3[a][b] = (a == b ? ev.dt : 0.f) + (ev.dn - ev.dt) * nv[a] * nv[b] - ev.dt * zv[a] * zv[b];
}

D V bank_rel_vel(const Shared &s, const Body *body, const EnvView &e, const Whole &W,
                 const Bank &bank, const BankWork *Bw, int en, int i, int m, float alpha = 0.f) {
    const size_t k = size_t(en) * bank.n + i;
    const Bearing &r = bank.row[k];
    const Finger &f = bank.finger[i];
    V u = body_vel_now(s, e, W, f.body, r.r, alpha) - body_vel_now(s, e, W, r.b, r.arm, alpha);
    if (f.sector >= 0) {
        const float2 q0 = bank.state[k - i + bank_amp(f, i)];
        const float qy = q0.y + (m >= 0 ? (Bw->dq[m] + alpha * Bw->ddq[m]) : 0.f);
        u += r.mode * qy;
    } else {
        const int eb = -f.sector;
        const Body &end = body[eb];
        const float rate = joint_speed(s, e.tie[end.tie - 1], e.tie + end.root - 1)
                         + W.x[eb][0] + alpha * W.d[eb][0];
        u += r.mode * rate;
    }
    return u;
}

D void bank_pre_build(WholeCtx &c) {
    const Bank &bank = c.soft->bank;
    BankWork *Bw = bank_work(c);
    if (threadIdx.x == 0) {
        Bw->nmode = 0; Bw->ei = -1; Bw->nb_c = 0;
        for (int i = 0; i < MAX_BFING; i++) Bw->amp_to_m[i] = -1;
        uint8_t bodies[EXT_MAX_BODY]; int nb_c = 0;
        auto push_b = [&](int b) {
            if (b <= 0 || c.body[b].kind == STATIC) return;
            for (int p = 0; p < nb_c; p++) if (bodies[p] == b) return;
            if (nb_c < EXT_MAX_BODY) bodies[nb_c++] = uint8_t(b);
        };
        for (int i = 0; i < bank.n; i++) {
            const size_t k = size_t(c.en) * bank.n + i;
            const Bearing &r = bank.row[k];
            if (r.b < 0) continue;
            const Finger &f = bank.finger[i];
            push_b(f.body);
            push_b(r.b);
            if (f.sector >= 0) {
                const int amp = bank_amp(f, i);
                if (bank_find_mode(Bw, amp) < 0 && Bw->nmode < MAX_BMODE) {
                    const int m = Bw->nmode++;
                    Bw->mode_amp[m] = amp;
                    if (amp < MAX_BFING) Bw->amp_to_m[amp] = int8_t(m);
                    Bw->im[m] = bank_im(bank.finger[amp], c.h);
                    Bw->dq[m] = Bw->dq_acc[m] = Bw->ddq[m] = 0.f;
                }
            } else {
                const int eb = -f.sector;
                ext_add_edge(c.s->ext, uint8_t(eb), uint8_t(eb));
                Part parts[DEEP_CHAIN];
                if (f.body > 0) {
                    const int na = chain(c.body, *c.p, c.nb, f.body, parts, 1);
                    for (int a = 0; a < na; a++) ext_add_edge(c.s->ext, uint8_t(eb), parts[a].mover);
                }
                if (r.b > 0) {
                    const int nb_ = chain(c.body, *c.p, c.nb, r.b, parts, 1);
                    for (int a = 0; a < nb_; a++) ext_add_edge(c.s->ext, uint8_t(eb), parts[a].mover);
                }
            }
        }
        // Register all pairwise edges among Bank-coupled bodies (needed for shared-mode Schur fill).
        for (int p = 0; p < nb_c; p++)
            for (int q = p; q < nb_c; q++)
                ext_add_body_edge(c.s->ext, c.body, *c.p, c.nb, bodies[p], bodies[q]);
    }
    sync128();
}

D void bank_linearize(WholeCtx &c, bool slopes, float share, bool first) {
    const Bank &bank = c.soft->bank;
    BankWork *Bw = bank_work(c);
    Shared &s = *c.s; const EnvView &e = *c.e; Whole &W = *s.whole; const Params &P = *c.p;
    const float h = c.h;
    const int tid = threadIdx.x;
    if (tid == 0) {
        uint8_t bodies[EXT_MAX_BODY]; int nb_c = 0;
        auto push_b = [&](int b) {
            if (b <= 0 || c.body[b].kind == STATIC) return;
            for (int p = 0; p < nb_c; p++) if (bodies[p] == b) return;
            if (nb_c < EXT_MAX_BODY) {
                int p = nb_c++; bodies[p] = uint8_t(b);
                while (p > 0 && bodies[p-1] > bodies[p]) { uint8_t t = bodies[p-1]; bodies[p-1] = bodies[p]; bodies[p] = t; p--; }
            }
        };
        for (int i = 0; i < bank.n; i++) {
            const Bearing &r = bank.row[size_t(c.en) * bank.n + i];
            if (r.b < 0) continue;
            push_b(bank.finger[i].body);
            push_b(r.b);
        }
        Bw->ei = (nb_c > 0) ? ext_alloc_elem(s.ext, EXT_FINGER_BANK, 0, uint8_t(nb_c), bodies) : -1;
        Bw->nb_c = nb_c;
    }
    sync128();
    const int ei = Bw->ei, nb_c = Bw->nb_c, nr_dof = 6 * nb_c, nm = Bw->nmode;
    for (int m = tid; m < nm; m += THREADS) {
        const float k_eff = 1.f / Bw->im[m];
        Bw->Haa[m] = k_eff;
        Bw->Ra[m]  = -k_eff * Bw->dq[m];
    }
    for (int idx = tid; idx < nm * nr_dof; idx += THREADS)
        Bw->Har[idx / nr_dof][idx % nr_dof] = 0.f;
    sync128();

    auto slot_of = [&](int b) {
        if (ei < 0) return -1;
        const WholeExtElem &el = s.ext->elem[ei];
        for (int p = 0; p < nb_c; p++) if (el.body[p] == b) return p;
        return -1;
    };

    // Deterministic ascending-finger assembly into WholeExtElem and BankWork (no float atomics).
    if (tid == 0) for (int i = 0; i < bank.n; i++) {
        const size_t k = size_t(c.en) * bank.n + i;
        const Bearing &r = bank.row[k];
        if (r.b < 0) continue;
        if (first) {
            if (!c.retry) contact_owner_claim(s.owner, CDOM_SOFT, i);
            if (i < MAX_BFING) {
                Bw->disk[i].cap_n = fmaxf(0.f, dot(r.j, r.n));
                if (c.retry) Bw->disk[i].prior_load = -1.f;
            }
        }
        const Finger &f = bank.finger[i];
        const int m = (f.sector >= 0) ? bank_find_mode(Bw, bank_amp(f, i)) : -1;
        const float im = (m >= 0) ? Bw->im[m] : 0.f;
        const float inv_m = bank_inv_m_eff(s, c.body, e, f, r, im);
        const V u = bank_rel_vel(s, c.body, e, W, bank, Bw, c.en, i, m, 0.f);
        const float cn = (i < MAX_BFING) ? Bw->disk[i].cap_n : fmaxf(0.f, dot(r.j, r.n));
        const BankEval ev = slopes ? bank_law(r, inv_m, h, u, share, cn)
                                   : BankEval{r.j, dot(r.j, r.n), 0.f, 0.f, v3(0), 0.f};

        const int pa = slot_of(f.body), pb = slot_of(r.b);
        if (ei >= 0) {
            WholeExtElem &el = s.ext->elem[ei];
            if (pa >= 0) add_wrench6(el.r[pa], ev.jtot, r.r, +1.f);
            if (pb >= 0) add_wrench6(el.r[pb], ev.jtot, r.arm, -1.f);
        }
        if (m >= 0) Bw->Ra[m] += dot(r.mode, ev.jtot);

        if (!slopes || !(ev.dn > 0.f || ev.dt > 0.f)) continue;
        float K3[3][3];
        bank_build_k3(r, ev, K3);
        if (ei >= 0) {
            WholeExtElem &el = s.ext->elem[ei];
            auto add_blk = [&](int p, int q, V arm_p, V arm_q, float sgn) {
                if (p < 0 || q < 0) return;
                const int bidx = el.block0 + ext_tri_idx(nb_c, p, q);
                float *dst = s.ext->K[bidx];
                const V jp[6] = {v3(1,0,0), v3(0,1,0), v3(0,0,1), v3(0,-arm_p.z,arm_p.y), v3(arm_p.z,0,-arm_p.x), v3(-arm_p.y,arm_p.x,0)};
                const V jq[6] = {v3(1,0,0), v3(0,1,0), v3(0,0,1), v3(0,-arm_q.z,arm_q.y), v3(arm_q.z,0,-arm_q.x), v3(-arm_q.y,arm_q.x,0)};
                for (int col = 0; col < 6; col++) {
                    const V uq = jq[col] * sgn;
                    const V ku = v3(K3[0][0]*uq.x+K3[0][1]*uq.y+K3[0][2]*uq.z,
                                    K3[1][0]*uq.x+K3[1][1]*uq.y+K3[1][2]*uq.z,
                                    K3[2][0]*uq.x+K3[2][1]*uq.y+K3[2][2]*uq.z);
                    for (int row = 0; row < 6; row++) dst[6*row + col] += dot(jp[row], ku);
                }
            };
            if (pa >= 0) add_blk(pa, pa, r.r, r.r, +1.f);
            if (pb >= 0) add_blk(pb, pb, r.arm, r.arm, +1.f);
            if (pa >= 0 && pb >= 0) {
                if (pa < pb) add_blk(pa, pb, r.r, r.arm, -1.f);
                else         add_blk(pb, pa, r.arm, r.r, -1.f);
            }
        }
        if (m >= 0) {
            const V km = v3(K3[0][0]*r.mode.x + K3[0][1]*r.mode.y + K3[0][2]*r.mode.z,
                            K3[1][0]*r.mode.x + K3[1][1]*r.mode.y + K3[1][2]*r.mode.z,
                            K3[2][0]*r.mode.x + K3[2][1]*r.mode.y + K3[2][2]*r.mode.z);
            Bw->Haa[m] += dot(r.mode, km);
            if (pa >= 0) add_wrench6(&Bw->Har[m][6*pa], km, r.r, +1.f);
            if (pb >= 0) add_wrench6(&Bw->Har[m][6*pb], km, r.arm, -1.f);
        }
    }
    sync128();

    // Exact 1x1 Schur complement condensation of every modal amplitude into WholeExtElem
    if (slopes && nm > 0) {
        for (int m = tid; m < nm; m += THREADS)
            Bw->inv_Haa[m] = 1.f / fmaxf(Bw->Haa[m], 1e-18f);
        sync128();
        if (ei >= 0 && nb_c > 0) {
            WholeExtElem &el = s.ext->elem[ei];
            for (int c_idx = tid; c_idx < nr_dof; c_idx += THREADS) {
                float sub = 0.f;
                for (int m = 0; m < nm; m++)
                    sub += Bw->Har[m][c_idx] * (Bw->inv_Haa[m] * Bw->Ra[m]);
                el.r[c_idx / 6][c_idx % 6] -= sub;
            }
            const int nblk = (nb_c * (nb_c + 1)) / 2;
            for (int k = tid; k < nblk * 36; k += THREADS) {
                const int b = k / 36, rc = k % 36, row = rc / 6, col = rc % 6;
                int p = 0, rem = b;
                while (rem >= nb_c - p) { rem -= (nb_c - p); p++; }
                const int q = p + rem;
                const int gr = 6 * p + row, gc = 6 * q + col;
                float sub = 0.f;
                for (int m = 0; m < nm; m++)
                    sub += Bw->inv_Haa[m] * Bw->Har[m][gr] * Bw->Har[m][gc];
                s.ext->K[el.block0 + b][rc] -= sub;
            }
        }
        sync128();
    }
    ext_gather_to_whole(c, slopes);

    // Direct generalized coupling for f.sector < 0 (Tie span fingers whose DOF lives in Whole)
    if (tid == 0) for (int i = 0; i < bank.n; i++) {
        const size_t k = size_t(c.en) * bank.n + i;
        const Bearing &r = bank.row[k];
        if (r.b < 0) continue;
        const Finger &f = bank.finger[i];
        if (f.sector >= 0) continue;
        const int eb = -f.sector;
        const float inv_m = bank_inv_m_eff(s, c.body, e, f, r, 0.f);
        const V u = bank_rel_vel(s, c.body, e, W, bank, Bw, c.en, i, -1, 0.f);
        const float cn = (i < MAX_BFING) ? Bw->disk[i].cap_n : fmaxf(0.f, dot(r.j, r.n));
        const BankEval ev = slopes ? bank_law(r, inv_m, h, u, share, cn)
                                   : BankEval{r.j, dot(r.j, r.n), 0.f, 0.f, v3(0), 0.f};
        const float r_eb = dot(r.mode, ev.jtot);
        if (W.still[eb]) W.held[eb] += r_eb;
        else             W.r[eb][0] += r_eb;
        if (!slopes || W.still[eb] || !(ev.dn > 0.f || ev.dt > 0.f)) continue;
        float K3[3][3];
        bank_build_k3(r, ev, K3);
        const V km = v3(K3[0][0]*r.mode.x + K3[0][1]*r.mode.y + K3[0][2]*r.mode.z,
                        K3[1][0]*r.mode.x + K3[1][1]*r.mode.y + K3[1][2]*r.mode.z,
                        K3[2][0]*r.mode.x + K3[2][1]*r.mode.y + K3[2][2]*r.mode.z);
        const int b_self = W.where[eb][eb];
        if (b_self >= 0) W.block[b_self][0] += dot(r.mode, km);
        auto couple_body = [&](int b_other, V world_pt, float sgn) {
            if (b_other <= 0 || c.body[b_other].kind == STATIC) return;
            Part parts[DEEP_CHAIN];
            const int np = chain(c.body, P, c.nb, b_other, parts, 1);
            for (int a = 0; a < np; a++) {
                const int M = parts[a].mover;
                if (W.still[M]) continue;
                const int dof = W.free[M];
                const int b_em = W.where[eb][M], b_me = W.where[M][eb];
                for (int col = 0; col < dof; col++) {
                    V w; const V vp = column(s, c.body, e, P, parts[a], col, world_pt, w);
                    const float val = sgn * float(parts[a].sign) * dot(km, vp);
                    if (b_em >= 0) W.block[b_em][col] += val;
                    if (b_me >= 0 && M != eb) W.block[b_me][6*col] += val;
                    else if (M == eb && b_em >= 0) W.block[b_em][col] += val;
                }
            }
        };
        couple_body(f.body, s.kin[f.body].x + r.r, +1.f);
        couple_body(r.b, s.kin[r.b].x + r.arm, -1.f);
    }
    sync128();
}

D void bank_coupled_step(WholeCtx &c) {
    BankWork *Bw = bank_work(c);
    const int nm = Bw->nmode;
    if (nm <= 0) return;
    const Shared &s = *c.s; const Whole &W = *s.whole;
    const int tid = threadIdx.x, ei = Bw->ei, nb_c = Bw->nb_c, nr_dof = 6 * nb_c;
    if (ei >= 0) for (int p = tid; p < nb_c; p += THREADS) {
        const Twist tw = body_twist_delta(s, c.body, *c.e, *c.p, s.ext->elem[ei].body[p], W.d);
        Bw->dx_r[6*p + 0] = tw.v.x; Bw->dx_r[6*p + 1] = tw.v.y; Bw->dx_r[6*p + 2] = tw.v.z;
        Bw->dx_r[6*p + 3] = tw.w.x; Bw->dx_r[6*p + 4] = tw.w.y; Bw->dx_r[6*p + 5] = tw.w.z;
    }
    sync128();
    float local_fall = 0.f;
    for (int m = tid; m < nm; m += THREADS) {
        float h_dx = 0.f;
        for (int col = 0; col < nr_dof; col++) h_dx += Bw->Har[m][col] * Bw->dx_r[col];
        Bw->ddq[m] = Bw->inv_Haa[m] * (Bw->Ra[m] - h_dx);
        local_fall += Bw->inv_Haa[m] * Bw->Ra[m] * Bw->Ra[m];
    }
    const float tot = cond_block_sum(Bw->red, local_fall);
    if (tid == 0) s.ext->fall += tot;
    sync128();
}

D void bank_steep(WholeCtx &c, float alpha, float share) {
    const Bank &bank = c.soft->bank;
    BankWork *Bw = bank_work(c);
    Shared &s = *c.s; const EnvView &e = *c.e; const Whole &W = *s.whole;
    const float h = c.h;
    float local_sum = 0.f;
    for (int m = threadIdx.x; m < Bw->nmode; m += THREADS)
        local_sum += Bw->ddq[m] * ((1.f / Bw->im[m]) * (Bw->dq[m] + alpha * Bw->ddq[m]));
    for (int i = threadIdx.x; i < bank.n; i += THREADS) {
        const size_t k = size_t(c.en) * bank.n + i;
        const Bearing &r = bank.row[k];
        if (r.b < 0) continue;
        const Finger &f = bank.finger[i];
        const int m = (f.sector >= 0) ? bank_find_mode(Bw, bank_amp(f, i)) : -1;
        const float im = (m >= 0) ? Bw->im[m] : 0.f;
        const float inv_m = bank_inv_m_eff(s, c.body, e, f, r, im);
        const V u = bank_rel_vel(s, c.body, e, W, bank, Bw, c.en, i, m, alpha);
        const float cn = (i < MAX_BFING) ? Bw->disk[i].cap_n : fmaxf(0.f, dot(r.j, r.n));
        const BankEval ev = bank_law(r, inv_m, h, u, share, cn);
        V du = (f.body > 0 ? (W.goes[f.body].v + cross(W.goes[f.body].w, r.r)) : v3(0))
             - (r.b > 0    ? (W.goes[r.b].v    + cross(W.goes[r.b].w, r.arm))  : v3(0));
        if (m >= 0) du += r.mode * Bw->ddq[m];
        else if (f.sector < 0) du += r.mode * W.d[-f.sector][0];
        local_sum -= dot(du, ev.jtot);
    }
    const float tot = cond_block_sum(Bw->red, local_sum);
    if (threadIdx.x == 0) s.ext->line_dir_deriv += tot;
    sync128();
}

D void bank_error(WholeCtx &c, float alpha, float share, float *worst, float *rough) {
    const Bank &bank = c.soft->bank;
    BankWork *Bw = bank_work(c);
    Shared &s = *c.s; const EnvView &e = *c.e; const Whole &W = *s.whole;
    const float h = c.h;
    const int tid = threadIdx.x;
    for (int m = tid; m < Bw->nmode; m += THREADS) {
        Bw->dq[m] += alpha * Bw->ddq[m];
        Bw->Ra[m] = -(1.f / Bw->im[m]) * Bw->dq[m];
    }
    for (int i = tid; i < bank.n && i < MAX_BFING; i += THREADS) Bw->mode_j[i] = 0.f;
    sync128();
    for (int i = tid; i < bank.n; i += THREADS) {
        const size_t k = size_t(c.en) * bank.n + i;
        const Bearing &r = bank.row[k];
        if (r.b < 0) continue;
        const Finger &f = bank.finger[i];
        const int m = (f.sector >= 0) ? bank_find_mode(Bw, bank_amp(f, i)) : -1;
        const float im = (m >= 0) ? Bw->im[m] : 0.f;
        const float inv_m = bank_inv_m_eff(s, c.body, e, f, r, im);
        const V u_new = bank_rel_vel(s, c.body, e, W, bank, Bw, c.en, i, m, 0.f);
        V du = (f.body > 0 ? (W.goes[f.body].v + cross(W.goes[f.body].w, r.r)) : v3(0))
             - (r.b > 0    ? (W.goes[r.b].v    + cross(W.goes[r.b].w, r.arm))  : v3(0));
        if (m >= 0) du += r.mode * Bw->ddq[m];
        else if (f.sector < 0) du += r.mode * W.d[-f.sector][0];
        const V u_old = u_new - du * alpha;
        const float cn = (i < MAX_BFING) ? Bw->disk[i].cap_n : fmaxf(0.f, dot(r.j, r.n));
        const BankEval o  = bank_law(r, inv_m, h, u_old, share, cn);
        const BankEval p  = bank_law(r, inv_m, h, u_new, share, cn);
        const BankEval p1 = bank_law(r, inv_m, h, u_new, share, p.jn);
        if (m >= 0 && i < MAX_BFING) Bw->mode_j[i] = dot(r.mode, p1.jtot);

        const float du_n = dot(du, r.n);
        const V du_t = du - r.n * du_n;
        const float along = dot(o.z, du_t);
        const V guess = o.jtot - r.n * (o.dn * du_n * alpha) - (du_t - o.z * along) * (o.dt * alpha);
        const V err = p.jtot - guess;
        const float err_n = dot(err, r.n);
        const V err_t = err - r.n * err_n;
        worst[0] = fmaxf(worst[0], fmaxf(fabsf(err_n), len(err_t)) * p.R);
        rough[0] += len2(err) * p.R;

        const float lam_n = dot(r.j, r.n);
        const V dj_t0 = (p.jtot - r.n * p.jn) - (r.j - r.n * lam_n);
        const float far = fmaxf(fabsf(p.jn - lam_n), len(dj_t0)) * p.R;
        const V dslip = (p1.jtot - r.n * p1.jn) - (p.jtot - r.n * p.jn);
        const float dsl = len(dslip);
        float inv_mt = inv_m;
        if (dsl > 0.f) {
            const V td = dslip / dsl;
            inv_mt = fmaxf(inv_m, bank_m_inv(s, f.body, r.b, r.r, r.arm, td));
        }
        const float slip = dsl * fmaxf(inv_mt, 1e-4f);
        worst[1] = fmaxf(worst[1], fmaxf(far, slip));
        rough[1] += slip;
        worst[2] = fmaxf(worst[2], len2(du));
        worst[3] = fmaxf(worst[3], len2(u_new));
    }
    sync128();
    for (int m = tid; m < Bw->nmode; m += THREADS) {
        float ra = Bw->Ra[m];
        const int amp = Bw->mode_amp[m];
        for (int i = 0; i < bank.n && i < MAX_BFING; i++)
            if (bank.finger[i].sector >= 0 && bank_amp(bank.finger[i], i) == amp)
                ra += Bw->mode_j[i];
        Bw->Ra[m] = ra;
        worst[1] = fmaxf(worst[1], fabsf(ra) * Bw->im[m]);
    }
}

D void bank_refresh(WholeCtx &c, float share, bool gradual, float relax) {
    const Bank &bank = c.soft->bank;
    BankWork *Bw = bank_work(c);
    Shared &s = *c.s; const EnvView &e = *c.e; const Whole &W = *s.whole;
    const float h = c.h;
    for (int i = threadIdx.x; i < bank.n && i < MAX_BFING; i += THREADS) {
        const size_t k = size_t(c.en) * bank.n + i;
        const Bearing &r = bank.row[k];
        if (r.b < 0) continue;
        const Finger &f = bank.finger[i];
        const int m = (f.sector >= 0) ? bank_find_mode(Bw, bank_amp(f, i)) : -1;
        const float im = (m >= 0) ? Bw->im[m] : 0.f;
        const float inv_m = bank_inv_m_eff(s, c.body, e, f, r, im);
        const V u = bank_rel_vel(s, c.body, e, W, bank, Bw, c.en, i, m, 0.f);
        BankDisk &d = Bw->disk[i];
        const float load = bank_law(r, inv_m, h, u, share, d.cap_n).jn;
        if (gradual) d.cap_n += relax * (load - d.cap_n);
        else d.cap_n = c.retry ? retry_load(d, d.cap_n, load) : load;
    }
    sync128();
}

D void bank_advance(WholeCtx &c, float share, bool take) {
    if (!take) return;
    const Bank &bank = c.soft->bank;
    BankWork *Bw = bank_work(c);
    Shared &s = *c.s; const EnvView &e = *c.e; const Whole &W = *s.whole;
    const float h = c.h;
    const int tid = threadIdx.x;
    for (int m = tid; m < Bw->nmode; m += THREADS) Bw->dq_acc[m] = Bw->dq[m];
    for (int i = tid; i < bank.n; i += THREADS) {
        const size_t k = size_t(c.en) * bank.n + i;
        Bearing &r = bank.row[k];
        if (r.b < 0) continue;
        const Finger &f = bank.finger[i];
        const int m = (f.sector >= 0) ? bank_find_mode(Bw, bank_amp(f, i)) : -1;
        const float im = (m >= 0) ? Bw->im[m] : 0.f;
        const float inv_m = bank_inv_m_eff(s, c.body, e, f, r, im);
        const V u = bank_rel_vel(s, c.body, e, W, bank, Bw, c.en, i, m, 0.f);
        const float cn = (i < MAX_BFING) ? Bw->disk[i].cap_n : fmaxf(0.f, dot(r.j, r.n));
        const BankEval ev0 = bank_law(r, inv_m, h, u, share, cn);
        const BankEval ev1 = bank_law(r, inv_m, h, u, share, ev0.jn);
        r.j = ev1.jtot;
        if (i < MAX_BFING) Bw->disk[i].cap_n = ev0.jn;
    }
    sync128();
}

D void bank_restart(WholeCtx &c, bool restore) {
    const Bank &bank = c.soft->bank;
    BankWork *Bw = bank_work(c);
    const int tid = threadIdx.x;
    if (!restore) {
        for (int i = tid; i < bank.n && i < MAX_BFING; i += THREADS)
            Bw->j_init[i] = bank.row[size_t(c.en) * bank.n + i].j;
    } else {
        for (int i = tid; i < bank.n; i += THREADS)
            bank.row[size_t(c.en) * bank.n + i].j = (i < MAX_BFING) ? Bw->j_init[i] : v3(0);
        for (int m = tid; m < Bw->nmode; m += THREADS)
            Bw->dq[m] = Bw->dq_acc[m] = Bw->ddq[m] = 0.f;
    }
    sync128();
}

D void bank_post_substep(WholeCtx &c) {
    const Bank &bank = c.soft->bank;
    const BankWork *Bw = bank_work(c);
    for (int m = threadIdx.x; m < Bw->nmode; m += THREADS) {
        const int amp = Bw->mode_amp[m];
        bank.state[size_t(c.en) * bank.n + amp].y += Bw->dq_acc[m];
    }
    sync128();
}
