// Large soft parts share one Newton search and one PCG residual with Whole.
// The coordinates of a mounted mesh are relative to its carrier. A root
// has only that carrier velocity. A free node has a relative velocity too.
// Thus J maps into world speeds and J^T maps ALL loads back, inertia included.
D bool mixed_mesh(const WholeCtx &ctx) { return ctx.biased && ctx.cable && ctx.cable->nmixed; }

D void register_mesh(WholeCtx &ctx) {
    const SoftHere H{*ctx.soft, size_t(ctx.en)};
    const Soft &o = H.o;
    Shared &s = *ctx.s;
    SoftShared &c = *ctx.ss;
    const int tid = threadIdx.x;
    ONCE s.ext->use_pcg = !o.bank.n && (mixed_mesh(ctx) || !small_soft(o));
    meet();
    if (!s.ext->use_pcg) return;
    const SRow *row = H.rows(H.env().flip);
    for (int b = tid; b < ctx.nb; b += THREADS) {
        c.touched[b] = 0;
        c.speed[b] = {};
    }
    meet();
    for (int i = tid; i < H.env().nrow; i += THREADS) if (row[i].body > 0) atomicExch(c.touched+row[i].body, 1);
    if (o.parent) for (int i = tid; i < o.n; i += THREADS)
        if (o.parent[i]) atomicExch(c.touched+abs(o.parent[i]), 1);
    meet();
    ONCE {
        c.nmove = 0;
        bool listed[MAX_BODY] = {};
        int count = 0;
        for (int b = 1; b < ctx.nb; b++) if (c.touched[b]) {
            Part part[DEEP_CHAIN];
            const int n = chain(ctx.body, *ctx.p, ctx.nb, b, part);
            if (n < 0) { s.overflow |= OWNER_BAD_BIT; continue; }
            if (!n) continue;
            c.body[c.nmove++] = b;
            // Count the two jaws and arm of one hand once, as in the search budget.
            if (!listed[part[0].mover]) { count++; listed[part[0].mover] = true; }
            for (int j = 0; j < n; j++) ext_add_edge(s.ext, part[j].mover, part[j].mover);
        }
        if (count > MOVERS) { s.overflow |= 64; atomicMax(o.full+2, count); }
    }
    meet();
}

// Once the node lists are packed, hard is free until the next linearization.
static_assert(MAX_BODY*sizeof(MeshMap) <= 6*NEAR_CORNERS*sizeof(SHard));
D MeshMap *mesh_columns(const SoftHere &H) {
    return reinterpret_cast<MeshMap *>(H.of(H.o.hard, 6*H.o.rows));
}

// Reduce the reactions on each physical body in fixed row order before
// projection. Two jaws, a wrist and a link can share generalized columns.
D void mesh_reactions(const WholeCtx &ctx, const SoftHere &H, const float4 *nodal, float out[][6], bool residual) {
    SoftShared &c = *ctx.ss;
    if (!c.nmove) return;
    const int tid = threadIdx.x, lane = tid&31, rows = H.o.rows;
    const SRow *row = H.rows(H.env().flip);
    const float4 *press = H.of(H.o.press, 4*rows), *felt = H.of(H.o.felt, rows);
    const int active = H.of(H.o.live, rows+1)[H.env().nrow];
    for (int k = tid/32; k < c.nmove; k += THREADS/32) {
        const int b = c.body[k];
        if (!c.touched[b]) continue;
        V f = v3(0), t = v3(0);
        for (int j = lane; j < active; j += 32) {
            if (short(__float_as_int(press[3*rows+j].w)) != b) continue;
            const V a = v3(felt[j])*(residual ? 1.f : -1.f);
            f += a; t += cross(row[__float_as_int(press[2*rows+j].w)].arm, a);
        }
        if (H.o.parent) for (int i = lane; i < H.o.n; i += 32) if (abs(H.o.parent[i]) == b) {
            const V a = v3(nodal[i]);
            f += a; t += cross(lever(*ctx.s, H, i, b), a);
        }
        for (int j = 16; j; j >>= 1) {
            for (V *v : {&f, &t}) {
                v->x += __shfl_down_sync(~0u, v->x, j);
                v->y += __shfl_down_sync(~0u, v->y, j);
                v->z += __shfl_down_sync(~0u, v->z, j);
            }
        }
        if (!lane) c.load[k] = {f, t};
    }
    meet();
    Whole &W = *ctx.s->whole;
    const MeshMap *map = mesh_columns(H);
    // One writer per coordinate, in fixed body order. Held joints have
    // zero direction but need their residual to determine release.
    for (int t = tid; t < 6*W.n; t += THREADS) {
        const int m = W.who[t/6], j = t%6;
        if (j >= W.free[m] || (W.still[m] && !residual)) continue;
        float &y = W.still[m] ? W.held[m] : out[m][j];
        float f = y;
        for (int k = 0; k < c.nmove; k++)
            if (c.touched[c.body[k]]) f += map[k].reaction(m, j, c.load[k]);
        y = f;
    }
    meet();
}

D V carrier_direction(const WholeCtx &ctx, const SoftHere &H, int i) {
    const int b = H.o.parent ? abs(H.o.parent[i]) : 0;
    return b ? point_delta(ctx.ss->speed[b], lever(*ctx.s, H, i, b)) : v3(0);
}

D void mesh_speeds(const WholeCtx &ctx, const MeshMap *map, const float x[][6], bool all = false) {
    SoftShared &c = *ctx.ss;
    for (int i = threadIdx.x; i < c.nmove; i += THREADS) {
        const int b = c.body[i];
        if (!all && !c.touched[b]) continue;
        c.speed[b] = map[i].speed(x);
    }
    meet();
}

// Whole stores just the lower triangle, by block column. The take list of
// each diagonal block is also its list of earlier columns. Read each row in
// factor order, including the transpose of every later off-diagonal block.
// The original matrix (pcgA), never the rounded factor, defines A*p.
D void whole_rigid_matvec(const Whole &W, const float p[][6], float q[][6]) {
    for (int t = threadIdx.x; t < 6*W.n; t += THREADS) {
        const int k = t/6, i = t%6, m = W.who[k], diag = W.col[k];
        float y = 0;
        for (int a = W.takes[diag]; a < W.takes[diag+1]; a++) {
            const int b = W.take[a].x;
            const float *A = W.pcgA[b]+6*i, *x = p[W.at[b].j];
            for (int j = 0; j < 6; j++) y += A[j]*x[j];
        }
        for (int b = diag; b < W.col[k+1]; b++) {
            const float *A = W.pcgA[b]+i, *x = p[W.at[b].i];
            for (int j = 0; j < 6; j++) y += A[6*j]*x[j];
        }
        q[m][i] = y;
    }
}

// Apply L^-T L^-1 to a new residual. Columns of a level are independent.
// Whole stores reciprocal pivots, with the lower triangle in row-major order.
D void whole_precond_apply(const Whole &W, const float r[][6], float z[][6]) {
    for (int l = 0; l < W.nlevel; l++) {
        for (int k = W.level[l]+threadIdx.x; k < W.level[l+1]; k += THREADS) {
            const int m = W.who[k], diag = W.col[k];
            const float *L = W.block[diag];
            float y[6];
            for (int i = 0; i < 6; i++) y[i] = r[m][i];
            for (int a = W.takes[diag]; a < W.takes[diag+1]; a++) {
                const int b = W.take[a].x;
                const float *A = W.block[b], *x = z[W.at[b].j];
                for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) y[i] -= A[6*i+j]*x[j];
            }
            for (int i = 0; i < 6; i++) {
                for (int j = 0; j < i; j++) y[i] -= L[6*i+j]*y[j];
                y[i] *= L[7*i];
                z[m][i] = y[i];
            }
        }
        meet();
    }
    for (int l = W.nlevel; l--;) {
        for (int k = W.level[l]+threadIdx.x; k < W.level[l+1]; k += THREADS) {
            const int m = W.who[k], diag = W.col[k];
            const float *L = W.block[diag];
            float y[6];
            for (int i = 0; i < 6; i++) y[i] = z[m][i];
            for (int b = diag+1; b < W.col[k+1]; b++) {
                const float *A = W.block[b], *x = z[W.at[b].i];
                for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) y[i] -= A[6*j+i]*x[j];
            }
            for (int i = 6; i--;) {
                for (int j = i+1; j < 6; j++) y[i] -= L[6*j+i]*y[j];
                y[i] *= L[7*i];
                z[m][i] = y[i];
            }
        }
        meet();
    }
}

// Store the material part of the gradient for the line search and the
// original right side for d^T r. The contact scratch is dead once packed.
D void mesh_linearize(WholeCtx &ctx, bool slopes, float share, bool first) {
    Shared &s = *ctx.s;
    Whole &W = *s.whole;
    SoftShared &c = *ctx.ss;
    const Soft &o = *ctx.soft;
    const SoftHere H{o, size_t(ctx.en)};
    const EnvView &e = *ctx.e;
    const float h = ctx.h;
    const int tid = threadIdx.x, n = o.n;
    V *look = o.work ? H.of(o.work,n) : c.look;
    SEnv &E = H.env(); float4 *v = H.v(), *imp = H.imp(), *r = H.of(o.r, n), *diag = H.of(o.diag, 2*n), *own = H.of(o.own, 2*n);
    const float4 *force = H.of(o.force, n), *base = H.of(o.base, 2*n), *block = H.of(o.block, 96*o.slice[(n+31)/32]);
    SRow *row = H.rows(E.flip); const SHingeNow *hn = H.of(o.h, o.nhinge); const int *link = H.of(o.link, n+1), *links = H.of(o.links, 6*o.rows); int *busy = H.of(o.busy, n), *live = H.of(o.live, o.rows+1);
    const int rows = o.rows; const float4 *faces = H.of(o.face, 5*rows);
    float4 *press = H.of(o.press, 4*rows), *felt = H.of(o.felt, rows), *now = H.of(o.now, 2*rows); SHard *hard = H.of(o.hard, 6*rows), *packed = H.of(o.packed, 6*rows);      // now: impulse and its part along n; kn, kt
    const int nrow = E.nrow;
    float mass[1] = {};
    for (int k = tid; k < c.nmove; k += THREADS) c.touched[c.body[k]] = o.parent != nullptr;
    meet();
    for (int i = tid; i < n; i += THREADS) {
        if (o.parent && o.parent[i] > 0) {
            const int b = o.parent[i];
            const V arm = lever(s, H, i, b), u = at_v(s, e, b, arm)+point_delta(W.gone[b], arm);
            imp[i] = f4(v3(imp[i])+(u-v3(v[i]))*(o.node[i].mass*c.payout));
            v[i] = f4(u);
        }
        look[i] = v3(v[i]);
    }
    meet();
    for (int i = tid; i < nrow; i += THREADS) {
        const Face y = face(faces+i, rows); const Stuff &m = o.stuff[y.stuff];
        if (first) contact_owner_claim(s.owner, CDOM_SOFT, i);
        V u = apart(y, look);
        if (y.body > 0) u -= at_v(s, e, y.body, row[i].arm)+point_delta(W.gone[y.body], row[i].arm);
        float jn, kn, kt; const V j = meet(m, y.m, u, h, jn, kn, kt);
        now[i] = f4(j, jn); now[rows+i] = make_float4(kn, kt, 0, 0);
        live[i] = kn > 0;
        if (kn > 0 && y.body > 0 && !o.parent) atomicExch(c.touched+y.body, 1);
    }
    // Of the contacts that press, what the rounds need, close together.
    ONCE live[nrow] = 0;
    meet();
    starts(c, live, nrow+1);
    for (int i = tid; i < nrow; i += THREADS) {
        const float4 k = now[rows+i];
        if (!(k.x > 0)) continue;
        const float4 p = faces[i], q = faces[rows+i], r = faces[2*rows+i], z = faces[4*rows+i]; const int at = live[i];
        press[at] = make_float4(p.x, p.y, p.z, k.x-k.y); press[rows+at] = make_float4(k.y, q.x, q.y, q.z); press[2*rows+at] = make_float4(r.x, r.y, r.z, __int_as_float(i)); press[3*rows+at] = z;
        felt[at] = f4(-v3(now[i]));
    }
    meet();
    for (int i = tid; i < nrow; i += THREADS) if (!(now[rows+i].x > 0)) live[i] = -1;       // now: which of those that press it is
    meet();
    ONCE c.loaded = live[nrow] > 0;
    bend<true>(c, H, h);
    for (int i = tid; i < n; i += THREADS) {
        const float4 b0 = base[2*i], b1 = base[2*i+1];
        V f = v3(force[i])+sym(base+2*i, look[i])+pulled(o, look, block, i)+hinged(o, hn, i);
        float k[6], a[6]; const float m = o.node[i].mass*c.payout;
        k[0] = a[0] = b0.x; k[1] = a[1] = b0.y; k[2] = a[2] = b0.z; k[3] = a[3] = b0.w; k[4] = a[4] = b1.x; k[5] = a[5] = b1.y;
        for (int j = o.hinge_first[i]; j < o.hinge_first[i+1]; j++) { const int g = o.hinge_of[j]>>2; add_outer(k, hn[g].g[o.hinge_of[j]&3], hn[g].g[o.hinge_of[j]&3], answers(o.stuff[o.hinge[g].stuff], h)*o.hinge[g].k); }
        if (o.nb && !o.foundation) f += brick_force<false>(o, H.of(o.frame, o.nb), i, H.of(o.local, o.stride()*o.nb), look, h);
        if (o.npatch && o.pof[i] >= 0) { const float4 *own = H.of(o.pload, 4*n)+2*(n+i); const float4 a0 = own[0], a1 = own[1]; k[0] += a0.x; k[1] += a0.y; k[2] += a0.z; k[3] += a0.w; k[4] += a1.x; k[5] += a1.y; }
        const float before[6] = {k[0], k[1], k[2], k[3], k[4], k[5]};
        // Thick bonded solids can use the rotated 3x3 diagonal with contact
        // stiffness instead of applying a dense rest inverse every CG round.
        // Add only to k (preconditioner), never a (operator).
        if (o.nb && !o.foundation && o.stuff[o.node[i].stuff].core == -2 && !o.ranges[i].y) {
            const float dt = h*(h+o.stuff[o.node[i].stuff].slow);
            for (int j = o.bf[i]; j < o.bf[i+1]; j++) {
                const int b = o.bo[j]/8, u = o.bo[j]%8;
                const M3 &K = o.brick[b].K[u][u], &R = H.of(o.frame, o.nb)[b];
                add_outer(k, R.a, times(R, K.a), dt);
                add_outer(k, R.b, times(R, K.b), dt);
                add_outer(k, R.c, times(R, K.c), dt);
            }
        }
        now[i] = f4(f+v3(imp[i]));
        int last = link[i];                              // of the contacts that press and that the solver has to ask in every round
        for (int j = link[i], to = link[i+1]; j < to; j += 4) {
            int l[4], at[4]; float4 p[4], q[4], r[4], z[4];
            #pragma unroll
            for (int t = 0; t < 4; t++) l[t] = j+t < to ? links[j+t] : -1;
            #pragma unroll
            for (int t = 0; t < 4; t++) at[t] = l[t] >= 0 ? live[(l[t]&~PLAIN)>>3] : -1;
            #pragma unroll
            for (int t = 0; t < 4; t++) if (at[t] >= 0) { p[t] = press[at[t]]; q[t] = press[rows+at[t]]; r[t] = press[2*rows+at[t]]; z[t] = felt[at[t]]; }
            #pragma unroll
            for (int t = 0; t < 4; t++) if (at[t] >= 0) {
                const int g = l[t]&7; const float w = g == 0 ? q[t].y : g == 1 ? q[t].z : g == 2 ? q[t].w : g == 3 ? -r[t].x : g == 4 ? -r[t].y : -r[t].z, w2 = w*w, kd = p[t].w, kt = q[t].x; const V y = v3(p[t]);
                f += v3(z[t])*w;
                add_outer(k, y, y, kd*w2); k[0] += kt*w2; k[3] += kt*w2; k[5] += kt*w2;
                if (l[t]&PLAIN) { add_outer(a, y, y, kd*w2); a[0] += kt*w2; a[3] += kt*w2; a[5] += kt*w2; }
                else hard[last++] = {at[t], w};
            }
        }
        busy[i] = last-link[i];
        for (int j : {0, 3, 5}) { k[j] += m; a[j] += m; }
        if (o.npatch) { float w[6]; for (int j = 0; j < 6; j++) w[j] = k[j]-before[j]; put6(H.of(o.pload, 4*n)+2*i, w); }
        // A sewn root has no independent velocity. Its inertia and
        // residual still enter the carrier equations through mesh_reactions.
        float y[6]; inverted(k, y);
        if (o.parent && o.parent[i] > 0) for (float &z : y) z = 0;
        put6(diag+2*i, y, m); put6(own+2*i, a);
        r[i] = f4(-f-v3(imp[i]));
        if (m <= PINNED) mass[0] += m;
    }
    meet();
    if (ctx.p->reel) reel_cross(ctx,H,look,r,false);
    if (mixed_mesh(ctx)) mixed_residual_dev(ctx, r, slopes, share, first);
    meet();
    const int slices = (n+31)/32, lane = tid&31;
    if (slopes) for (int g = tid/32; g < slices; g += THREADS/32) {  // see `pushed`
        const int i = 32*g+lane, count = i < n ? busy[i] : 0, from = i < n ? link[i] : 0; int at = link[32*g];
        for (int k = 0;; k++) {
            const unsigned who = __ballot_sync(0xffffffff, k < count);
            if (!who) break;
            if (k < count) packed[at+__popc(who&((1u<<lane)-1))] = hard[from+k];
            at += __popc(who);
        }
    }
    meet();
    for (int k = tid; k < c.nmove; k += THREADS) mesh_columns(H)[k].build(ctx, c.body[k]);
    meet();
    mesh_reactions(ctx, H, r, W.r, true);
    if (!slopes) return;
    for (int i = tid; i < n; i += THREADS) {
        if (o.parent && o.parent[i] > 0) r[i] = f4(v3(0));
        now[n+i] = r[i];
    }
    add_up(c, mass, 1);
    ONCE c.mass = mass[0];
    if (o.npatch) {
        if (!c.pieces) patch_begin(o, ctx.en, h);
        patch_ready(o, ctx.en);
        ONCE c.pieces = true;
    }
    meet();
}

// Precondition the relative coordinates. Neither these blocks nor the
// factorization above replace any part of the coupled matrix product.
D float mesh_precondition(const WholeCtx &ctx, const SoftHere &H, const float4 *r, float4 *q) {
    SoftShared &c = *ctx.ss;
    const Soft &o = H.o;
    const float4 *diag = H.of(o.diag, 2*o.n);
    float rz = 0;
    for (int i = threadIdx.x; i < o.n; i += THREADS) {
        const V u = v3(r[i]), z = sym(diag+2*i, u);
        q[i] = f4(z);
        rz += dot(u, z);
    }
    if (o.nb && !o.bonded) rz = precondition(c, H, r, q);
    if (o.nwall) rz = shell_answer(o, ctx.en, r, q);
    if (o.npatch) rz = patch_answer(o, ctx.en, r, q);
    return rz;
}

// Inertia, stretching, bending, and the rotated solid tangent. Use the
// same product to get the material curvature along the accepted direction.
D V material_product(const SoftHere &H, const V *look, int i, float h, const float4 *matrix) {
    const Soft &o = H.o;
    const float4 *block = H.of(o.block, 96*o.slice[(o.n+31)/32]);
    V f = sym(matrix+2*i, look[i])+pulled(o, look, block, i);
    if (o.nb && !o.foundation)
        f += brick_force<false>(o, H.of(o.frame, o.nb), i, H.of(o.local, o.stride()*o.nb), look, h);
    if (o.nhinge) f += hinged(o, H.of(o.h, o.nhinge), i);
    return f;
}

D void mesh_pcg(WholeCtx &ctx) {
    const Soft &o = *ctx.soft;
    const SoftHere H{o, size_t(ctx.en)};
    SoftShared &c = *ctx.ss;
    Whole &W = *ctx.s->whole;
    const int tid = threadIdx.x, n = o.n, rows = o.rows;
    const SRow *row = H.rows(H.env().flip);
    const float4 *press = H.of(o.press, 4*rows), *own = H.of(o.own, 2*n);
    const int active = H.of(o.live, rows+1)[H.env().nrow];
    const SHard *packed = H.of(o.packed, 6*rows);
    const int *link = H.of(o.link, n+1), *busy = H.of(o.busy, n);
    float4 *felt = H.of(o.felt, rows), *r = H.of(o.r, n), *q = H.of(o.q, n), *d = H.of(o.d, n);
    V *look = o.work ? H.of(o.work, n) : c.look;
    auto &rr = W.pcgV[0], &pr = W.pcgV[1], &qr = W.pcgV[2], &dr = W.pcgV[3];
    // Without a live off-diagonal the rigid block is already solved
    // exactly. Keep its direction in W.d. The common line search still
    // tests every row, including those that may close during this step.
    const MeshMap *map = mesh_columns(H);
    bool linked = mixed_mesh(ctx) || ctx.p->reel;
    for (int k = tid; k < c.nmove; k += THREADS) linked |= c.touched[c.body[k]];
    const int nr = meet_or(linked) ? W.n : 0;
    for (int i = tid; i < n; i += THREADS) d[i] = f4(v3(0));
    for (int k = tid; k < nr; k += THREADS) {
        const int m = W.who[k];
        for (int j = 0; j < 6; j++) {
            rr[m][j] = W.r[m][j];
            dr[m][j] = 0;
        }
    }
    // The first rigid z is the result of Whole's factor-and-solve.
    float rz = 0, beta = 0, tolerance = 0;
    for (int round = 0;; round++) {
        if (round && nr) whole_precond_apply(W, rr, W.d);
        float sum[1] = {mesh_precondition(ctx, H, r, q)};
        for (int k = tid; k < nr; k += THREADS) {
            const int m = W.who[k];
            for (int j = 0; j < 6; j++) sum[0] += rr[m][j]*W.d[m][j];
        }
        add_up(c, sum, 1);
        if (!round) {
            const float relative = o.parent ? 1e-8f : o.nb && c.loaded ? 1e-5f : 1e-2f;
            tolerance = fmaxf(c.mass*(o.parent ? 1e-16f : 1e-12f), sum[0]*relative);
        }
        if (!(sum[0] > tolerance) || round == ROUNDS) { rz = sum[0]; break; }
        if (round) beta = sum[0]/rz;
        rz = sum[0];
        // p_s is stored as a world-space vector. Add the carrier part of
        // z, since beta*p already includes the old carrier motion.
        if (o.parent && nr) mesh_speeds(ctx, map, W.d);
        for (int k = tid; k < nr; k += THREADS) {
            const int m = W.who[k];
            for (int j = 0; j < 6; j++) pr[m][j] = W.d[m][j]+(round ? beta*pr[m][j] : 0.f);
        }
        for (int i = tid; i < n; i += THREADS) {
            const V z = o.parent && o.parent[i] > 0 ? v3(0) : v3(q[i]);
            look[i] = z+carrier_direction(ctx, H, i)+(round ? look[i]*beta : v3(0));
        }
        meet();
        if (nr) { mesh_speeds(ctx, map, pr); whole_rigid_matvec(W, pr, qr); }
        for (int j = tid; j < active; j += THREADS)
            felt[j] = f4(touch(look, c.speed, press+j, rows, row));
        if (o.nhinge) bend<false>(c, H, ctx.h);
        meet();
        for (int g = tid/32; g < (n+31)/32; g += THREADS/32) {
            const int i = 32*g+(tid&31);
            V f = i < n ? material_product(H, look, i, ctx.h, own) : v3(0);
            f = pushed(packed+link[32*g], felt, i < n ? busy[i] : 0, f);
            if (i < n) q[i] = f4(f);
        }
        meet();
        if (ctx.p->reel) reel_cross(ctx,H,look,q,true);
        if (mixed_mesh(ctx)) { mixed_product_dev(ctx, look, q); meet(); }
        if (nr) mesh_reactions(ctx, H, q, qr, false);
        sum[0] = 0;
        for (int i = tid; i < n; i += THREADS)
            if (!o.parent || o.parent[i] <= 0) sum[0] += dot(look[i]-carrier_direction(ctx, H, i), v3(q[i]));
        for (int k = tid; k < nr; k += THREADS) {
            const int m = W.who[k];
            for (int j = 0; j < 6; j++) sum[0] += pr[m][j]*qr[m][j];
        }
        add_up(c, sum, 1);
        if (!(sum[0] > 0)) break;
        const float alpha = rz/sum[0];
        for (int i = tid; i < n; i += THREADS) {
            d[i] = f4(v3(d[i])+look[i]*alpha);
            if (!o.parent || o.parent[i] <= 0) r[i] = f4(v3(r[i])-v3(q[i])*alpha);
        }
        for (int k = tid; k < nr; k += THREADS) {
            const int m = W.who[k];
            for (int j = 0; j < 6; j++) {
                dr[m][j] += alpha*pr[m][j];
                rr[m][j] -= alpha*qr[m][j];
            }
        }
        meet();
    }

    for (int k = tid; k < nr; k += THREADS) {
        const int m = W.who[k];
        for (int j = 0; j < 6; j++) W.d[m][j] = dr[m][j];
    }
    for (int i = tid; i < n; i += THREADS) look[i] = v3(d[i]);
    meet();
    mesh_speeds(ctx, map, W.d, true);
    if (o.nhinge) bend<false>(c, H, ctx.h);
    const float4 *now = H.of(o.now, 2*rows), *base = H.of(o.base, 2*n);
    float line[3] = {};
    for (int i = tid; i < n; i += THREADS) {
        const V u = look[i], f = material_product(H, look, i, ctx.h, base);
        line[0] += dot(u, v3(now[i]));
        line[1] += dot(u, f)+len2(u)*o.node[i].mass*c.payout;
        line[2] += dot(u-carrier_direction(ctx, H, i), v3(now[n+i]));
    }
    add_up(c, line, 3);
    ONCE {
        c.slope = line[0]; c.curvature = line[1];
        ctx.s->ext->fall += line[2];
        c.residual = c.mass > 0 ? sqrtf(rz/c.mass) : 0;
    }
    meet();
    if (ctx.p->reel) reel_line(ctx,H,look);
}

D void mesh_steep(WholeCtx &ctx, float alpha) {
    const SoftHere H{*ctx.soft, size_t(ctx.en)};
    const SoftShared &c = *ctx.ss;
    const Soft &o = H.o;
    const SRow *row = H.rows(H.env().flip);
    const float4 *d = H.of(o.d, o.n), *faces = H.of(o.face, 5*o.rows);
    float sum[1] = {};
    for (int i = threadIdx.x; i < H.env().nrow; i += THREADS) {
        const Face a = face(faces+i, o.rows);
        V u = apart(a, H.v()), du = apart(a, d);
        if (a.body > 0) {
            u -= at_v(*ctx.s, *ctx.e, a.body, row[i].arm)+point_delta(ctx.s->whole->gone[a.body], row[i].arm);
            du -= point_delta(c.speed[a.body], row[i].arm);
        }
        float jn, kn, kt;
        sum[0] -= dot(du, meet(o.stuff[a.stuff], a.m, u+du*alpha, ctx.h, jn, kn, kt));
    }
    add_up(*ctx.ss, sum, 1);
    ONCE ctx.s->ext->line_dir_deriv += c.slope+alpha*c.curvature+sum[0];
}

D void mesh_advance(WholeCtx &ctx, float alpha) {
    const SoftHere H{*ctx.soft, size_t(ctx.en)};
    SoftShared &c = *ctx.ss;
    const float4 *d = H.of(H.o.d, H.o.n);
    float sum[1] = {};
    for (int i = threadIdx.x; i < H.o.n; i += THREADS) {
        const V dv = v3(d[i])*alpha;
        const float m = H.o.node[i].mass*c.payout;
        H.v()[i] = f4(v3(H.v()[i])+dv);
        H.imp()[i] = f4(v3(H.imp()[i])+dv*m);
        if (m <= PINNED) sum[0] += m*len2(dv);
    }
    add_up(c, sum, 1);
    ONCE {
        const float move = c.mass > 0 ? sqrtf(sum[0]/c.mass) : 0;
        ctx.s->ext->max_res = fmaxf(ctx.s->ext->max_res, fmaxf(move, c.residual));
    }
    meet();
}
