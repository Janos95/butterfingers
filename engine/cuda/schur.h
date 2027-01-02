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
            for (int j = 0; j < n; j++)
                for (int l = j; l < n; l++) ext_add_edge(s.ext, part[j].mover, part[l].mover);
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
    const int tid = threadIdx.x, lane = tid&(WARP-1), rows = H.o.rows;
    const SRow *row = H.rows(H.env().flip);
    const float4 *press = H.of(H.o.press, 4*rows), *felt = H.of(H.o.felt, rows);
    const int active = H.of(H.o.live, rows+1)[H.env().nrow];
    for (int k = tid>>WARP_SHIFT; k < c.nmove; k += WARPS) {
        const int b = c.body[k];
        if (!c.touched[b]) continue;
        V f = v3(0), t = v3(0);
        for (int j = lane; j < active; j += WARP) {
            if (short(__float_as_int(press[3*rows+j].w)) != b) continue;
            const V a = v3(felt[j])*(residual ? 1.f : -1.f);
            f += a; t += cross(row[__float_as_int(press[2*rows+j].w)].arm, a);
        }
        if (H.o.parent) for (int i = lane; i < H.o.n; i += WARP) if (abs(H.o.parent[i]) == b) {
            const V a = v3(nodal[i]);
            f += a; t += cross(lever(*ctx.s, H, i, b), a);
        }
        for (int j = WARP>>1; j; j >>= 1) {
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
// Only on a stalled final solve, form A*d-b before rounding. A loaded
// hand can have metre/s scale motion while its mesh is already at rest.
template<class Real = float>
D void whole_rigid_matvec(const Whole &W, const float p[][6], float q[][6], const double (*full)[6] = nullptr) {
    for (int t = threadIdx.x; t < 6*W.n; t += THREADS) {
        const int k = t/6, i = t%6, m = W.who[k], diag = W.col[k];
        Real y = full ? -Real(W.r[m][i]) : 0;
        for (int a = W.takes[diag]; a < W.takes[diag+1]; a++) {
            const int b = W.take[a].x;
            const float *A = W.pcgA[b]+6*i;
            const int u = W.at[b].j;
            for (int j = 0; j < 6; j++) y += A[j]*(full ? Real(full[u][j]) : Real(p[u][j]));
        }
        for (int b = diag; b < W.col[k+1]; b++) {
            const float *A = W.pcgA[b]+i;
            const int u = W.at[b].i;
            for (int j = 0; j < 6; j++) y += A[6*j]*(full ? Real(full[u][j]) : Real(p[u][j]));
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

// The diagonal and neighbour blocks nearly cancel under translation.
// Keep the products and their sum wide only in the Newton residual.
// CG acts on increments, and walls and patches already use differences.
D V mesh_force(const Soft &o, const V *look, const float4 *block, int i,
               const float4 *base, V load, V hinge) {
    if (o.nb || o.nwall || (o.npatch && o.pof[i] >= 0))
        return load+sym(base, look[i])+pulled(o, look, block, i)+hinge;
    const float4 a = base[0], b = base[1];
    const D3 v = d3(look[i]);
    D3 f = d3(load)+hinge;
    f.x += a.x*v.x+a.y*v.y+a.z*v.z;
    f.y += a.y*v.x+a.w*v.y+b.x*v.z;
    f.z += a.z*v.x+b.x*v.y+b.y*v.z;
    for (int k = o.slice[i/32]; k < o.slice[i/32+1]; k++) {
        const float4 *at = block+96*k+i%32;
        const float4 x = at[0], y = at[32], z = at[64];
        const D3 u = d3(look[__float_as_int(z.y)]);
        f.x += x.x*u.x+x.y*u.y+x.z*u.z;
        f.y += x.w*u.x+y.x*u.y+y.y*u.z;
        f.z += y.z*u.x+y.w*u.y+z.x*u.z;
    }
    return v3(f);
}

// Search scratch follows the two checkpoints and the reel column.
// A packed row stores sqrt(kt) times its sliding direction or zero.
D float4 *mesh_slip(const SoftHere &H) {
    static_assert(sizeof(SRow) >= 6*sizeof(float4));
    return reel_column(H)+H.o.n;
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
    if (o.npatch) {
        if (c.patch_dirty) { patch_ready(o, ctx.en); ONCE c.patch_dirty = false; }
        rz = patch_answer(o, ctx.en, r, q);
    }
    return rz;
}

// Augment W.block (the rigid preconditioner, NOT W.pcgA) with the local Schur
// stiffness of active mesh contacts and sewn roots so rigid DOFs match cloth load.
struct BodyStiff { float s[21]; }; // upper-tri 6x6 symmetric wrench stiffness at s.kin[b].x
static_assert(MAX_BODY*(sizeof(MeshMap)+sizeof(BodyStiff)) <= 4*NEAR_CORNERS*sizeof(SHard));
D BodyStiff *mesh_stiff(const SoftHere &H) {
    return reinterpret_cast<BodyStiff *>(mesh_columns(H)+MAX_BODY);
}
D void mesh_precond_rigid(WholeCtx &ctx) {
    SoftShared &c = *ctx.ss;
    if (!c.nmove) return;
    const Soft &o = *ctx.soft;
    const SoftHere H{o, size_t(ctx.en)};
    Whole &W = *ctx.s->whole;
    const int tid = threadIdx.x, lane = tid&(WARP-1), rows = o.rows;
    const SRow *row = H.rows(H.env().flip);
    const float4 *press = H.of(o.press, 4*rows), *diag = H.of(o.diag, 2*o.n), *base = H.of(o.base, 2*o.n);
    const int active = H.of(o.live, rows+1)[H.env().nrow];
    BodyStiff *stiff = mesh_stiff(H);
    auto add_k3 = [](float *s, V arm, const float k[6]) {
        // K_vv = k, K_vw = -k*[arm]_x, K_ww = [arm]_x * k * [arm]_x^T
        const V c0 = v3(k[0], k[1], k[2]), c1 = v3(k[1], k[3], k[4]), c2 = v3(k[2], k[4], k[5]);
        const V e[6] = {
            v3(1,0,0), v3(0,1,0), v3(0,0,1),
            v3(0,-arm.z,arm.y), v3(arm.z,0,-arm.x), v3(-arm.y,arm.x,0)
        };
        int idx = 0;
        for (int a = 0; a < 6; a++) {
            const V ka = v3(dot(c0, e[a]), dot(c1, e[a]), dot(c2, e[a]));
            for (int b = a; b < 6; b++) s[idx++] += dot(e[b], ka);
        }
    };
    for (int k = tid>>WARP_SHIFT; k < c.nmove; k += WARPS) {
        const int b = c.body[k];
        float loc[21] = {};
        if (c.touched[b]) {
            for (int j = lane; j < active; j += WARP) {
                const float4 z = press[3*rows+j];
                if (short(__float_as_int(z.w)) != b) continue;
                const float4 p = press[j], q = press[rows+j], r = press[2*rows+j];
                const int k0 = __float_as_int(z.x), k1 = __float_as_int(z.y);
                const int a[3] = {short(k0), k0>>16, short(k1)};
                const float wa[3] = {q.y, q.z, q.w};
                const V n = v3(p);
                const float kn = p.w+q.x, kt = q.x;
                float cn = 0, ct = 0;
                for (int u = 0; u < 3; u++) if (a[u] >= 0 && wa[u] > 0) {
                    const float4 *invD = diag+2*a[u];
                    const float dn = dot(n, sym(invD, n));
                    const float w2 = wa[u]*wa[u];
                    const float sn = dn > 1e-30f ? 1.f/dn : 0.f;
                    const float sn_oth = fmaxf(sn-w2*kn, 0.f);
                    cn += sn_oth > 1e-12f ? w2/sn_oth : 1e12f;
                    if (kt > 0) {
                        const float dt = fmaxf(.5f*(invD[0].x+invD[0].w+invD[1].y-dn), 1e-30f);
                        const float st = 1.f/dt;
                        const float st_oth = fmaxf(st-w2*kt, 0.f);
                        ct += st_oth > 1e-12f ? w2/st_oth : 1e12f;
                    }
                }
                const float kn_eff = kn > 0 ? kn/(1.f+kn*cn) : 0.f;
                const float kt_eff = kt > 0 ? kt/(1.f+kt*ct) : 0.f;
                const V rad = v3(mesh_slip(H)[j]);
                const float r2 = len2(rad);
                float k3[6] = {kt_eff, 0, 0, kt_eff, 0, kt_eff};
                add_outer(k3, n, n, kn_eff-kt_eff);
                if (r2 > 0 && kt > 0) add_outer(k3, rad, rad, -(kt_eff/kt));
                add_k3(loc, row[__float_as_int(r.w)].arm, k3);
            }
            if (o.parent) for (int i = lane; i < o.n; i += WARP) if (o.parent[i] == b) {
                const float m = o.node[i].mass*c.payout;
                float4 b0 = base[2*i], b1 = base[2*i+1];
                if (o.npatch && o.pof[i] >= 0) {
                    const float4 *pl = H.of(o.pload, 4*o.n)+2*(o.n+i);
                    b0.x += pl[0].x; b0.y += pl[0].y; b0.z += pl[0].z; b0.w += pl[0].w;
                    b1.x += pl[1].x; b1.y += pl[1].y;
                }
                // Root moves rigidly with b; half its elastic diagonal approximates
                // the series stiffness of the attached strip without over-stiffening.
                const float k3[6] = {m+.5f*b0.x, .5f*b0.y, .5f*b0.z, m+.5f*b0.w, .5f*b1.x, m+.5f*b1.y};
                add_k3(loc, lever(*ctx.s, H, i, b), k3);
            }
        }
        for (int idx = 0; idx < 21; idx++) {
            float v = loc[idx];
            for (int off = WARP>>1; off; off >>= 1) v += __shfl_down_sync(~0u, v, off);
            if (!lane) stiff[k].s[idx] = v;
        }
    }
    meet();
    const MeshMap *map = mesh_columns(H);
    for (int blk = tid; blk < W.nblock; blk += THREADS) {
        const int I = W.at[blk].i, J = W.at[blk].j;
        if (W.still[I] || W.still[J]) continue;
        const int ni = W.free[I], nj = W.free[J];
        for (int k = 0; k < c.nmove; k++) {
            if (!c.touched[c.body[k]]) continue;
            const MeshMap &mp = map[k];
            int pi = -1, pj = -1;
            for (int u = 0; u < mp.n; u++) { if (mp.mover[u] == I) pi = u; if (mp.mover[u] == J) pj = u; }
            if (pi < 0 || pj < 0) continue;
            const float *s = stiff[k].s;
            float S[6][6];
            int idx = 0;
            for (int a = 0; a < 6; a++) for (int b = a; b < 6; b++) S[a][b] = S[b][a] = s[idx++];
            for (int cj = 0; cj < nj; cj++) {
                const Twist &tj = mp.axis[mp.first[pj]+cj];
                const float gj[6] = {tj.v.x, tj.v.y, tj.v.z, tj.w.x, tj.w.y, tj.w.z};
                float sg[6];
                for (int r = 0; r < 6; r++) {
                    float sum = 0;
                    for (int q = 0; q < 6; q++) sum += S[r][q]*gj[q];
                    sg[r] = sum;
                }
                for (int ci = 0; ci < ni; ci++) {
                    const Twist &ti = mp.axis[mp.first[pi]+ci];
                    W.block[blk][6*ci+cj] += ti.v.x*sg[0]+ti.v.y*sg[1]+ti.v.z*sg[2]+ti.w.x*sg[3]+ti.w.y*sg[4]+ti.w.z*sg[5];
                }
            }
        }
    }
    meet();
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
    float4 *slip = mesh_slip(H);
    float4 *press = H.of(o.press, 4*rows), *felt = H.of(o.felt, rows), *now = H.of(o.now, 2*rows); SHard *hard = H.of(o.hard, 6*rows), *packed = H.of(o.packed, 6*rows);      // now holds impulse, kt, slip direction and kn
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
        V radial;
        float jn, kn, kt; const V j = meet(m, y.m, u, h, jn, kn, kt, &radial);
        now[i] = f4(j, kt); now[rows+i] = f4(radial, kn);
        live[i] = kn > 0;
        if (kn > 0 && y.body > 0 && !o.parent) atomicExch(c.touched+y.body, 1);
    }
    // Of the contacts that press, what the rounds need, close together.
    ONCE live[nrow] = 0;
    meet();
    starts(c, live, nrow+1);
    for (int i = tid; i < nrow; i += THREADS) {
        const float4 k = now[rows+i];
        if (!(k.w > 0)) continue;
        const float kt = now[i].w;
        const float4 p = faces[i], q = faces[rows+i], r = faces[2*rows+i], z = faces[4*rows+i]; const int at = live[i];
        press[at] = make_float4(p.x, p.y, p.z, k.w-kt); press[rows+at] = make_float4(kt, q.x, q.y, q.z); press[2*rows+at] = make_float4(r.x, r.y, r.z, __int_as_float(i)); press[3*rows+at] = z;
        slip[at] = k;
        felt[at] = f4(-v3(now[i]));
    }
    meet();
    for (int i = tid; i < nrow; i += THREADS) if (!(now[rows+i].w > 0)) live[i] = -1;       // now: which of those that press it is
    meet();
    ONCE c.loaded = live[nrow] > 0;
    bend<true>(c, H, h);
    bool pl_ch = false;
    for (int i = tid; i < n; i += THREADS) {
        const float4 b0 = base[2*i], b1 = base[2*i+1];
        V f = mesh_force(o, look, block, i, base+2*i, v3(force[i]), hinged(o, hn, i));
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
                // Keep k and the PCG stopping norm unchanged. Only the
                // product uses the radial correction, here or in touch().
                if (l[t]&PLAIN) {
                    const V radial = v3(slip[at[t]]);
                    add_outer(a, y, y, kd*w2); a[0] += kt*w2; a[3] += kt*w2; a[5] += kt*w2;
                    add_outer(a, radial, radial, -w2);
                }
                else hard[last++] = {at[t], w};
            }
        }
        busy[i] = last-link[i];
        for (int j : {0, 3, 5}) { k[j] += m; a[j] += m; }
        if (o.npatch) {
            float w[6]; for (int j = 0; j < 6; j++) w[j] = k[j]-before[j];
            float4 *pl = H.of(o.pload, 4*n)+2*i;
            if (c.pieces) pl_ch |= pl[0].x != w[0] || pl[0].y != w[1] || pl[0].z != w[2] || pl[0].w != w[3] || pl[1].x != w[4] || pl[1].y != w[5];
            put6(pl, w);
        }
        // A sewn root has no independent velocity. Its inertia and
        // residual still enter the carrier equations through mesh_reactions.
        float y[6]; inverted_spd(k, y, m);
        if (o.parent && o.parent[i] > 0) for (float &z : y) z = 0;
        put6(diag+2*i, y, m); put6(own+2*i, a);
        r[i] = f4(-f-v3(imp[i]));
        if (m <= PINNED) mass[0] += slopes ? m : m*len2(look[i]);
    }
    meet();
    if (ctx.p->reel || mixed_mesh(ctx)) {
        if (ctx.p->reel) reel_cross(ctx,H,look,r,false);
        if (mixed_mesh(ctx)) mixed_residual_dev(ctx, r, slopes, share, first);
        meet();
    }
    const int slices = (n+WARP-1)>>WARP_SHIFT, lane = tid&(WARP-1);
    if (slopes) for (int g = tid>>WARP_SHIFT; g < slices; g += WARPS) {  // see `pushed`
        const int i = WARP*g+lane, count = i < n ? busy[i] : 0, from = i < n ? link[i] : 0; int at = link[WARP*g];
        for (int k = 0;; k++) {
            const unsigned who = __ballot_sync(0xffffffff, k < count);
            if (!who) break;
            if (k < count) packed[at+__popc(who&((1u<<lane)-1))] = hard[from+k];
            at += __popc(who);
        }
    }
    if (o.npatch && meet_or(pl_ch)) ONCE c.patch_dirty = true;
    meet();
    for (int k = tid; k < c.nmove; k += THREADS) mesh_columns(H)[k].build(ctx, c.body[k]);
    meet();
    mesh_reactions(ctx, H, r, W.r, true);
    // The stopping norm uses exactly the same response as the PCG
    // residual, including the rotated solid or shell stiffness. Those
    // terms are absent from the contact diagonal on these meshes.
    if (!slopes) {
        if (o.parent) {
            for (int i = tid; i < n; i += THREADS)
                if (o.parent[i] > 0) r[i] = f4(v3(0));
            meet();
        }
        float error[2] = {mesh_precondition(ctx, H, r, H.of(o.q, n)), mass[0]};
        add_up(c, error, 2);
        ONCE {
            ctx.s->ext->max_res = c.mass > 0 ? sqrtf(error[0]/c.mass) : 0;
            // One float epsilon of kinetic energy, limited to the energy
            // scale of one tenth of the target speed on a fast mesh.
            ctx.s->ext->mesh_roundoff = .5f*fminf(0x1p-23f*error[1], c.mass*sq(.1f*HOLDS));
        }
        meet();
        return;
    }
    for (int i = tid; i < n; i += THREADS) {
        if (o.parent && o.parent[i] > 0) r[i] = f4(v3(0));
        now[n+i] = r[i];
    }
    add_up(c, mass, 1);
    ONCE c.mass = mass[0];
    if (o.npatch && !c.pieces) {
        patch_begin(o, ctx.en, h);
        ONCE { c.pieces = true; c.patch_dirty = true; }
    }
    meet();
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

#include "net_factor.h"

// The packed links have replaced hard. Reserve the tail for the best
// confirmed direction and the compensated rigid direction on refinement.
// rows >= n and rows >= NEAR_CORNERS for every net.
struct RefineDirection {
    double rigid[WHOLE_MAX_MOVER][6];
    D V *nodes() { return reinterpret_cast<V *>(this+1); }
};
static_assert(MAX_BODY*sizeof(MeshMap)+sizeof(RefineDirection)+16 <= 4*NEAR_CORNERS*sizeof(SHard));
static_assert(sizeof(V) <= 2*sizeof(SHard));
D RefineDirection *refine_direction(const SoftHere &H) {
    return reinterpret_cast<RefineDirection *>(H.of(H.o.hard, 6*H.o.rows)+4*NEAR_CORNERS)-1;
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
    // Try the diagonal solve first. Charge for assembly work and for
    // the four barriers per level of factorization and substitution.
    // Keep the resulting factor across Newton steps in this substep.
    bool factored = c.net_status == 1;
    const int delay = o.net.delay;
    float rz = 0, beta = 0, tolerance = 0;
    bool restart = true, refreshed = !factored, late_ref = false;
    auto *best = refine_direction(H);
    float best_norm = INFINITY;
    constexpr int correction_budget = 64;
    for (int round = 0;; round++) {
        if (round && nr) whole_precond_apply(W, rr, W.d);
        const bool skip_patch = factored && round && o.npatch && !o.nb && !o.nwall && (refreshed || round < 2*delay);
        float sum[1] = {0};
        if (skip_patch) {
            const float4 *diag = H.of(o.diag, 2*n);
            for (int i = tid; i < n; i += THREADS) { const V u = v3(r[i]); sum[0] += dot(u, sym(diag+2*i, u)); }
        } else sum[0] = mesh_precondition(ctx, H, r, q);
        float rig_sum = 0;
        for (int k = tid; k < nr; k += THREADS) {
            const int m = W.who[k];
            for (int j = 0; j < 6; j++) rig_sum += rr[m][j]*W.d[m][j];
        }
        sum[0] += rig_sum;
        add_up(c, sum, 1);
        // P A_c^-1 P^T is SPSD, so r^T D^-1 r > tol implies r^T M_patch^-1 r > tol.
        if (skip_patch && (sum[0] <= tolerance || (restart && sum[0] < c.mass*sq(HOLDS)))) {
            sum[0] = mesh_precondition(ctx, H, r, q) + rig_sum;
            add_up(c, sum, 1);
        }
        if (!round) {
            const bool stiff_mount = o.parent && o.nb;
            const float relative = stiff_mount ? 1e-6f : o.nb && c.loaded ? 1e-5f : 1e-2f;
            // The initial right side is the current nonlinear residual.
            // Tighten its forcing fraction as the outer solve nears rest.
            const float eta2 = fminf(relative, sqrtf(fmaxf(sum[0], 0.f)/fmaxf(1e-30f,c.mass)));
            const float floor = HOLDS/(stiff_mount ? 25.f : 5.f);
            tolerance = fmaxf(c.mass*(floor*floor), sum[0]*eta2);
        }
        // Refinement uses the same tolerance and requires another true
        // residual check. Never accept a recursive norm at the budget.
        if (round > PCG_GUARD+correction_budget) {
            ONCE atomicOr(&ctx.s->overflow, PCG_LIMIT);
            rz = INFINITY;
            break;
        }
        // The norm above stays in the original units even with a net factor.
        // Confirm an apparent convergence against b-A*d, then restart if
        // recursive updates have lost accuracy.
        // A small residual may leave substantial motion along a soft mode.
        // Before a short step can end Newton, continue CG on its measured
        // residual to a fraction of the velocity target. Never let a line
        // search that merely shortens a large direction pass this test.
        if (restart && sum[0] >= 0 && sum[0] <= tolerance) {
            float peak[1] = {};
            for (int i = tid; i < n; i += THREADS)
                peak[0] = fminf(peak[0], -len2(v3(d[i])));
            least(c, peak, 1);
            if (sum[0] < c.mass*sq(HOLDS) && -peak[0] < HOLDS*HOLDS)
                tolerance = fminf(tolerance, c.mass*sq(.1f*HOLDS));
            if (sum[0] <= tolerance) { rz = sum[0]; break; }
        }
        // Preserve the ordinary solve up to its existing failure point.
        // Save only checked iterates already inside the outer target.
        if (nr && restart && round < PCG_GUARD && tolerance <= c.mass*sq(.1f*HOLDS)
            && sum[0] < c.mass*sq(HOLDS) && sum[0] < best_norm) {
            for (int i = tid; i < n; i += THREADS) best->nodes()[i] = v3(d[i]);
            for (int k = tid; k < nr; k += THREADS) {
                const int m = W.who[k];
                for (int j = 0; j < 6; j++) best->rigid[m][j] = dr[m][j];
            }
            best_norm = sum[0];
        }
        const bool refining = round >= PCG_GUARD;
        if (round == PCG_GUARD && isfinite(best_norm)) {
            for (int i = tid; i < n; i += THREADS) d[i] = f4(best->nodes()[i]);
            for (int k = tid; k < nr; k += THREADS) {
                const int m = W.who[k];
                for (int j = 0; j < 6; j++) dr[m][j] = best->rigid[m][j];
            }
        }
        const bool check = (sum[0] >= 0 && sum[0] <= tolerance) || round == PCG_GUARD;
        if (!check && o.net.levels
            && ((!c.net_status && round >= delay) || (factored && !refreshed && round >= 2*delay))) {
            factored = net_factor(H, ctx.h);
            refreshed = true;
            ONCE c.net_status = factored ? 1 : -1;
            meet();
            // Never mix two preconditioners in one CG recurrence.
            restart = true;
        }
        if (!check && factored) sum[0] = net_answer(c, H, r, q, W, nr);
        if (!check && (!(sum[0] > 0) || !isfinite(sum[0]))) {
            ONCE atomicOr(&ctx.s->overflow, PCG_LIMIT);
            rz = INFINITY;
            break;
        }
        beta = restart ? 0 : sum[0]/rz;
        rz = sum[0];
        // p_s is stored as a world-space vector. Add the carrier part of
        // z, since beta*p already includes the old carrier motion.
        if (o.parent && nr) mesh_speeds(ctx, map, W.d);
        for (int k = tid; k < nr; k += THREADS) {
            const int m = W.who[k];
            for (int j = 0; j < 6; j++) pr[m][j] = check ? dr[m][j] : W.d[m][j]+(restart ? 0.f : beta*pr[m][j]);
        }
        for (int i = tid; i < n; i += THREADS) {
            const V z = o.parent && o.parent[i] > 0 ? v3(0) : v3(q[i]);
            look[i] = check ? v3(d[i]) : z+carrier_direction(ctx, H, i)+(restart ? v3(0) : look[i]*beta);
        }
        meet();
        if (nr) {
            mesh_speeds(ctx, map, pr);
            if (refining && check && isfinite(best_norm))
                whole_rigid_matvec<double>(W, pr, qr, best->rigid);
            else whole_rigid_matvec(W, pr, qr);
        }
        for (int j = tid; j < active; j += THREADS)
            felt[j] = f4(touch(look, c.speed, press+j, rows, row, v3(mesh_slip(H)[j])));
        if (o.nhinge) bend<false>(c, H, ctx.h);
        else meet();
        for (int g = tid>>WARP_SHIFT; g < (n+WARP-1)>>WARP_SHIFT; g += WARPS) {
            const int i = WARP*g+(tid&(WARP-1));
            V f = i < n ? material_product(H, look, i, ctx.h, own) : v3(0);
            f = pushed(packed+link[WARP*g], felt, i < n ? busy[i] : 0, f);
            if (i < n) q[i] = f4(f);
        }
        if (ctx.p->reel || mixed_mesh(ctx) || nr) meet();
        if (ctx.p->reel) reel_cross(ctx,H,look,q,true);
        if (mixed_mesh(ctx)) { mixed_product_dev(ctx, look, q); meet(); }
        if (nr) mesh_reactions(ctx, H, q, qr, false);
        if (check) {
            const float4 *rhs = H.of(o.now, 2*rows)+n;
            for (int i = tid; i < n; i += THREADS)
                if (!o.parent || o.parent[i] <= 0) r[i] = f4(v3(rhs[i])-v3(q[i]));
            for (int k = tid; k < nr; k += THREADS) {
                const int m = W.who[k];
                for (int j = 0; j < 6; j++) rr[m][j] = refining ? -qr[m][j] : W.r[m][j]-qr[m][j];
            }
            meet();
            if (refining && !isfinite(best_norm)) {
                // A contact may have appeared or disappeared since the
                // factor was built. Rebuild once and solve the original
                // system again without changing its residual target.
                if (factored && !refreshed) {
                    factored = net_factor(H, ctx.h);
                    ONCE c.net_status = factored ? 1 : -1;
                    for (int i = tid; i < n; i += THREADS) {
                        r[i] = rhs[i];
                        d[i] = f4(v3(0));
                    }
                    for (int k = tid; k < nr; k += THREADS) {
                        const int m = W.who[k];
                        for (int j = 0; j < 6; j++) {
                            rr[m][j] = W.r[m][j];
                            dr[m][j] = 0;
                        }
                    }
                    meet();
                    late_ref = refreshed = restart = true;
                    round = 0;
                    continue;
                }
                ONCE atomicOr(&ctx.s->overflow, PCG_LIMIT);
                rz = INFINITY;
                break;
            }
            restart = true;
            continue;
        }
        restart = false;
        sum[0] = 0;
        for (int i = tid; i < n; i += THREADS)
            if (!o.parent || o.parent[i] <= 0) sum[0] += dot(look[i]-carrier_direction(ctx, H, i), v3(q[i]));
        for (int k = tid; k < nr; k += THREADS) {
            const int m = W.who[k];
            for (int j = 0; j < 6; j++) sum[0] += pr[m][j]*qr[m][j];
        }
        add_up(c, sum, 1);
        if (!(sum[0] > 0)) {
            ONCE atomicOr(&ctx.s->overflow, PCG_LIMIT);
            rz = INFINITY;
            break;
        }
        const float alpha = rz/sum[0];
        for (int i = tid; i < n; i += THREADS) {
            d[i] = f4(v3(d[i])+look[i]*alpha);
            if (!o.parent || o.parent[i] <= 0) r[i] = f4(v3(r[i])-v3(q[i])*alpha);
        }
        for (int k = tid; k < nr; k += THREADS) {
            const int m = W.who[k];
            for (int j = 0; j < 6; j++) {
                if (refining) {
                    best->rigid[m][j] += double(alpha)*pr[m][j];
                    dr[m][j] = float(best->rigid[m][j]);
                } else dr[m][j] += alpha*pr[m][j];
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
        if (late_ref && isfinite(rz)) atomicOr(&ctx.s->overflow, SOLVE_RECOVERED);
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
        sum[0] = fminf(sum[0], -len2(v3(d[i])));
    }
    least(c, sum, 1);
    ONCE ctx.s->ext->max_res = fmaxf(ctx.s->ext->max_res, fmaxf(sqrtf(-sum[0]), c.residual));
    meet();
}
