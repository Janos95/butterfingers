#include "unified_iface.h"
#include "geom_helpers.h"
#include "cable.h"
#include "soft_shared.h"
#include "cable_search.h"
#include "cable_jacobian.h"

namespace {
// AL metric only. All mechanical responses, including mount motion, are
// solved through the full J^T K J. The metric sets the penalty scale.
D float mobility(const Whole &w, const CableEnv &c, const CableTerm &t) {
    float give = 0;
    for (int l = 0; l < t.count; ++l) {
        const CablePoint &p = c.point[t.point[l]];
        for (int q = 0; q < p.n; ++q) {
            const int m = p.mover[q];
            for (int i = 0; i < w.free[m]; ++i) {
                const float mass = w.least[m][i];
                if (mass > 0) give += sq(t.weight[l])*len2(jacobian(p,q,i))/(3*mass);
            }
        }
    }
    return give;
}
D void begin_term(WholeCtx &a, int k, CableTerm &t) {
    const Cord &C = *a.cord;
    const CableShared &cs = *a.cs;
    CableEnv &c = *a.cable;
    const float h = a.h;
    t.initial = v3(0);
    if (k >= C.n && k < 2*C.n) {
        const int i = k-C.n;
        const V curve = (cs.x[i-1]-cs.x[i])*t.weight[0]+(cs.x[i+1]-cs.x[i])*t.weight[2];
        t.lambda = curve*(-h*C.stiff[i]);
        t.give = h*(h+C.damping)*C.stiff[i];
        return;
    }
    t.give = mobility(*a.s->whole,c,t);
    if (k < C.n) {
        t.normal = cs.dir[k];
        t.lambda = t.normal*cs.lam[k];
        t.bias = a.biased ? clamp(.2f*cs.err[k]/h,-1,1) : 0;
    } else if (k < mixed_start(a)) {
        const CRow &r = c.row[k-2*C.n];
        t.normal = r.n; t.mu = r.mu; t.lambda = r.n*r.jn+r.u*r.ju+r.w*r.jw;
        t.bias = r.sep > 0 ? r.sep/h : a.biased ? fmaxf(-1.f,.1f*fminf(0,r.sep+a.p->slop)/h) : 0;
    } else {
        const MixedRow &r = mixed_at(a,k);
        t.normal = r.n; t.mu = r.mu; t.lambda = v3(0);
        t.bias = r.sep > 0 ? r.sep/h : fmaxf(-1.f,.15f*r.sep/h);
        const STri &f = a.soft->tri[r.tri];
        for (int j = 0; j < 3; ++j) t.give += sq(r.w[j])/a.soft->node[f.v[j]].mass;
    }
    // The second (velocity relaxation) solve starts after applying the
    // biased impulse. Only the difference belongs in its residual.
    if (!a.biased) t.initial = t.lambda;
    if (k >= 2*C.n) {
        t.disk_load = fmaxf(0,dot(t.normal,t.lambda));
        if (a.retry) t.prior_load = -1;
    }
}

D M3 isotropic(float k) { return {v3(k,0,0),v3(0,k,0),v3(0,0,k)}; }

// As on rigid contacts, tightening a screw must not send the penalty
// on a light cable node beyond the precision of the velocity solve.
D float cable_share(float share, int k, int n) {
    return fmaxf(share, k < n ? .001f : .01f);
}

// Double-precision impulse evaluation for retry/precise passes. Light cable
// nodes carry large total impulses, so float32 differences across small
// Newton steps otherwise quantize to 1-ULP jumps in steep and error tests.
D D3 response_d(const WholeCtx &a, const CableTerm &t, int k, D3 u, float share, M3 *K, bool accept = false) {
    const int n = a.cord->n;
    if (k >= n && k < 2*n) {
        if (K) *K = isotropic(t.give);
        return {double(t.lambda.x)-u.x*t.give, double(t.lambda.y)-u.y*t.give, double(t.lambda.z)-u.z*t.give};
    }
    if (!(t.give > 0)) { if (K) *K = {}; return {0,0,0}; }
    const double sl = 1.0/(double(cable_share(share,k,n))*double(t.give));
    const double nx = t.normal.x, ny = t.normal.y, nz = t.normal.z;
    const double al = u.x*nx+u.y*ny+u.z*nz;
    const double ol = double(t.lambda.x)*nx+double(t.lambda.y)*ny+double(t.lambda.z)*nz;
    const double push = ol-sl*(al+double(t.bias));
    if (k < n) {
        if (K) *K = outer(t.normal,float(sl));
        return {nx*push-double(t.initial.x), ny*push-double(t.initial.y), nz*push-double(t.initial.z)};
    }
    const double pn = fmax(0.0, push), cp = double(t.mu)*(accept ? pn : double(t.disk_load));
    const double sx = (double(t.lambda.x)-nx*ol)-(u.x-nx*al)*sl;
    const double sy = (double(t.lambda.y)-ny*ol)-(u.y-ny*al)*sl;
    const double sz = (double(t.lambda.z)-nz*ol)-(u.z-nz*al)*sl;
    const double ll = sqrt(sx*sx+sy*sy+sz*sz), sc = ll > cp ? cp/ll : 1.0;
    if (K) {
        const float kt = float(sl*sc);
        *K = isotropic(kt)+outer(t.normal,(push > 0 ? float(sl) : 0)-kt);
        if (ll > cp) *K = *K-outer(v3(float(sx/ll),float(sy/ll),float(sz/ll)),.98f*kt);
    }
    return {nx*pn+sx*sc-double(t.initial.x), ny*pn+sy*sc-double(t.initial.y), nz*pn+sz*sc-double(t.initial.z)};
}

// t.u = signed relative velocity. In a line search freeze the Coulomb
// radius. Project to the newly accepted normal load on multiplier updates.
D V response(const WholeCtx &a, const CableTerm &t, int k, V u, float share, M3 *K, bool accept = false) {
    if (a.retry || a.precise) {
        const D3 r = response_d(a,t,k,{u.x,u.y,u.z},share,K,accept);
        return v3(float(r.x),float(r.y),float(r.z));
    }
    const int n = a.cord->n;
    if (k >= n && k < 2*n) {
        if (K) *K = isotropic(t.give);
        return t.lambda-u*t.give;
    }
    if (!(t.give > 0)) { if (K) *K = {}; return v3(0); }
    const float slope = 1/(cable_share(share,k,n)*t.give), along = dot(u,t.normal), old = dot(t.lambda,t.normal);
    const float push = old-slope*(along+t.bias);
    if (k < n) {
        if (K) *K = outer(t.normal,slope);
        return t.normal*push-t.initial;
    }
    const float normal = fmaxf(0,push), cap = t.mu*(accept ? normal : t.disk_load);
    const V side = (t.lambda-t.normal*old)-(u-t.normal*along)*slope;
    const float l = len(side), scale = l > cap ? cap/l : 1;
    if (K) {
        const float kt = slope*scale;
        *K = isotropic(kt)+outer(t.normal,(push > 0 ? slope : 0)-kt);
        if (l > cap) *K = *K-outer(side/l,.98f*kt);
    }
    return t.normal*normal+side*scale-t.initial;
}

D V soft_speed(const SoftHere H, const MixedRow &r, const float4 *x) {
    V v = v3(0);
    const STri &t = H.o.tri[r.tri];
    for (int j = 0; j < 3; ++j) v += v3(x[t.v[j]])*r.w[j];
    return v;
}

// Each half of a free-node block has Jacobian weight * I. Accumulate
// the four corners together, reading the common terms only once.
D void free_block(const CableEnv &c, Whole &w, int b, int i, int j, int nt, bool slopes) {
    const int a = 2*(i-MAX_BODY), d = 2*(j-MAX_BODY);
    M3 h[2][2] = {};
    V f[2] = {};
    for (int l = 0; l < (nt+31)/32; ++l) {
        unsigned bits = c.incident[i][l]&c.incident[j][l];
        for (; bits; bits &= bits-1) {
            const int k = l*32+__ffs(bits)-1;
            if (k >= nt) break;
            const CableTerm &t = c.term[k];
            float left[2] = {}, right[2] = {};
            #pragma unroll
            for (int o = 0; o < 4; ++o) if (o < t.count) {
                const int p = t.packed[o];
                if (p == a) left[0] += t.weight[o];
                if (p == a+1) left[1] += t.weight[o];
                if (p == d) right[0] += t.weight[o];
                if (p == d+1) right[1] += t.weight[o];
            }
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                if (i == j) f[u] += t.impulse*left[u];
                if (!slopes) continue;
                #pragma unroll
                for (int v = 0; v < 2; ++v) {
                    h[u][v].a += t.tangent.a*left[u]*right[v];
                    h[u][v].b += t.tangent.b*left[u]*right[v];
                    h[u][v].c += t.tangent.c*left[u]*right[v];
                }
            }
        }
    }
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        if (i == j) {
            float *r = w.r[i]+3*u;
            r[0] += f[u].x; r[1] += f[u].y; r[2] += f[u].z;
        }
        if (!slopes) continue;
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            float *p = w.block[b]+18*u+3*v;
            const M3 &m = h[u][v];
            p[0] += m.a.x;  p[1] += m.b.x;  p[2] += m.c.x;
            p[6] += m.a.y;  p[7] += m.b.y;  p[8] += m.c.y;
            p[12] += m.a.z; p[13] += m.b.z; p[14] += m.c.z;
        }
    }
}
}

// Assembly by destination, in increasing term order. Only integer bit sets
// are built with atomics. This also avoids a dense element per contact.
__device__ __noinline__ void cord_linearize(WholeCtx &a, bool slopes, float share, bool first) {
    if (!a.cord) return;
    const int tid = threadIdx.x, n = a.cord->n, nt = term_count(a);
    CableEnv &c = *a.cable;
    Whole &w = *a.s->whole;
    if (first) {
        for (int i = tid; i < n; i += THREADS) {
            const int b = a.cord->glue[i];
            c.point[i].v = b < 0 ? a.cs->v[i] : at_v(*a.s,*a.e,b,a.cs->x[i]-a.s->kin[b].x);
        }
        for (int i = tid; i < c.nrow; i += THREADS) {
            const CRow &r = c.row[i];
            if (r.j < 0) c.point[n+i].v = at_v(*a.s,*a.e,r.b,r.r);
        }
        sync128();
    }
    for (int k = tid; k < nt; k += THREADS) {
        CableTerm &t = c.term[k];
        if (!t.count) continue;
        if (first) {
            begin_term(a,k,t);
            if (a.biased && !a.retry && k >= 2*n) {
                const bool mixed = k >= mixed_start(a);
                contact_owner_claim(a.s->owner,mixed ? CDOM_MIXED : CDOM_CABLE,k-(mixed ? mixed_start(a) : 2*n));
            }
        }
        if (!a.biased && k >= n && k < 2*n) { t.impulse = v3(0); t.tangent = {}; continue; }
        t.u = change(w,c,t,w.x);
        for (int l = 0; l < t.count; ++l) t.u += c.point[t.point[l]].v*t.weight[l];
        if (k >= mixed_start(a)) {
            const SoftHere H{*a.soft,size_t(a.en)};
            t.u -= soft_speed(H,mixed_at(a,k),H.v());
        }
        if (slopes || (k >= n && k < 2*n)) t.impulse = response(a,t,k,t.u,share,&t.tangent);
        else t.impulse = t.lambda-t.initial;  // last accepted multipliers, with the matching velocities
    }
    sync128();
    for (int b = tid; b < w.nblock; b += THREADS) {
        const int i = w.at[b].i, j = w.at[b].j;
        if (i >= MAX_BODY && j >= MAX_BODY && (slopes || i == j)) free_block(c,w,b,i,j,nt,slopes);
    }
    for (int z = tid; z < 6*w.nblock; z += THREADS) {
        const int b = z/6, i = w.at[b].i, j = w.at[b].j, row = z%6;
        if (row >= w.free[i] || (!slopes && i != j)) continue;
        if (i >= MAX_BODY && j >= MAX_BODY) continue;
        const bool matrix = slopes && !w.still[i] && !w.still[j];
        float f = 0, h[6] = {};
        for (int l = 0; l < (nt+31)/32; ++l) {
            unsigned bits = c.incident[i][l]&c.incident[j][l];
            for (; bits; bits &= bits-1) {
                const int k = l*32+__ffs(bits)-1;
                if (k >= nt) break;
                const CableTerm &t = c.term[k];
                V left = v3(0);
                for (int o = 0; o < t.count; ++o) {
                    const CablePoint &p = c.point[t.point[o]];
                    for (int q = 0; q < p.n; ++q) if (p.mover[q] == i) left += jacobian(p,q,row)*t.weight[o];
                }
                if (i == j) f += dot(left,t.impulse);
                if (!matrix) continue;
                const V product = t.tangent*left;
                V right[6]; rows(c,t,j,w.free[j],right);
                #pragma unroll
                for (int col = 0; col < 6; ++col) h[col] += dot(product,right[col]);
            }
        }
        if (i == j) {
            if (w.still[i]) w.held[i] += f;
            else w.r[i][row] += f;
        }
        if (matrix) {
            #pragma unroll
            for (int col = 0; col < 6; ++col) if (col < w.free[j]) w.block[b][6*row+col] += h[col];
        }
    }
    sync128();
}

__device__ __noinline__ void cord_coupled_step(WholeCtx &a) {
    if (!a.cord) return;
    const Whole &w = *a.s->whole;
    for (int k = threadIdx.x; k < term_count(a); k += THREADS) {
        CableTerm &t = a.cable->term[k];
        if (!t.count) continue;
        t.du = change(w,*a.cable,t,w.d);
        if (k >= mixed_start(a)) {
            const SoftHere H{*a.soft,size_t(a.en)};
            t.du -= soft_speed(H,mixed_at(a,k),H.of(H.o.d,H.o.n));
        }
    }
    sync128();
}

namespace {
template<class Combine>
D float reduce_cord(Shared &s, float x, Combine op) {
    const int tid = threadIdx.x;
    for (int j = WARP>>1; j; j >>= 1) x = op(x,__shfl_down_sync(~0u,x,j));
    if (!(tid&(WARP-1))) s.tell[tid>>WARP_SHIFT][0] = x;
    sync128();
    x = s.tell[0][0];
    for (int j = 1; j < WARPS; ++j) x = op(x,s.tell[j][0]);
    sync128();
    return x;
}
}

__device__ __noinline__ void cord_steep(WholeCtx &a, float alpha, float share) {
    if (!a.cord) return;
    const int n = a.cord->n;
    float d = 0;
    for (int k = threadIdx.x; k < term_count(a); k += THREADS) {
        const CableTerm &t = a.cable->term[k];
        if (!t.count || (!a.biased && k >= n && k < 2*n)) continue;
        if (a.retry) {
            const D3 u0 = {t.u.x,t.u.y,t.u.z};
            const D3 ua = {u0.x+double(t.du.x)*alpha,u0.y+double(t.du.y)*alpha,u0.z+double(t.du.z)*alpha};
            d -= dot(t.du,response_d(a,t,k,ua,share,nullptr)-response_d(a,t,k,u0,share,nullptr));
        } else d -= dot(t.du,response(a,t,k,t.u+t.du*alpha,share,nullptr));
    }
    d = reduce_cord(*a.s,d,[](float x, float y) { return x+y; });
    ONCE a.s->ext->line_dir_deriv += d;
    sync128();
}

// Report errors *before* the shared multiplier decision. A contact can
// open or start sliding even when the rigid-only Newton model is exact.
// Like rigid contacts, separate the frozen-disk error from the change
// in the disk itself. The caller reduces these thread-local contributions.
__device__ __noinline__ void cord_error(WholeCtx &a, float alpha, float share, float *worst, float *rough) {
    if (!a.cord) return;
    const int n = a.cord->n;
    for (int k = threadIdx.x; k < term_count(a); k += THREADS) {
        CableTerm &t = a.cable->term[k];
        if (!t.count || (k >= n && k < 2*n)) continue;
        const float R = cable_share(share,k,n)*t.give;
        const V u = t.u+t.du*alpha;
        worst[2] = fmaxf(worst[2],len2(t.du));
        worst[3] = fmaxf(worst[3],len2(u));
        if (a.retry || a.precise) {
            const D3 u0 = {t.u.x,t.u.y,t.u.z}, init = {t.initial.x,t.initial.y,t.initial.z}, lam = {t.lambda.x,t.lambda.y,t.lambda.z};
            const D3 ua = {u0.x+double(t.du.x)*alpha,u0.y+double(t.du.y)*alpha,u0.z+double(t.du.z)*alpha};
            const D3 tr = response_d(a,t,k,ua,share,nullptr);
            worst[1] = fmaxf(worst[1],R*len(D3{tr.x+init.x,tr.y+init.y,tr.z+init.z}-lam));
            D3 next = tr;
            if (k >= 2*n) {
                const V error = (tr-response_d(a,t,k,u0,share,nullptr))+(t.tangent*t.du)*alpha;
                worst[0] = fmaxf(worst[0],R*len(error));
                rough[0] += R*len2(error);
                next = response_d(a,t,k,ua,share,nullptr,true);
                const float slip = t.give*len(next-tr);
                worst[1] = fmaxf(worst[1],slip);
                rough[1] += slip;
            }
            t.impulse = v3(float(next.x+init.x),float(next.y+init.y),float(next.z+init.z));
        } else {
            const V trial = response(a,t,k,u,share,nullptr);
            worst[1] = fmaxf(worst[1],R*len(trial+t.initial-t.lambda));
            V next = trial;
            if (k >= 2*n) {
                const V error = trial-(t.impulse-(t.tangent*t.du)*alpha);
                worst[0] = fmaxf(worst[0],R*len(error));
                rough[0] += R*len2(error);
                next = response(a,t,k,u,share,nullptr,true);
                const float slip = t.give*len(next-trial);
                worst[1] = fmaxf(worst[1],slip);
                rough[1] += slip;
            }
            t.impulse = next+t.initial;
        }
    }
}

// Refresh the frozen disk without changing the accepted multipliers.
__device__ __noinline__ void cord_refresh(WholeCtx &a) {
    for (int k = 2*a.cord->n+threadIdx.x; k < term_count(a); k += THREADS) {
        CableTerm &t = a.cable->term[k];
        if (!t.count) continue;
        const float load = fmaxf(0,dot(t.normal,t.impulse));
        t.disk_load = a.retry ? retry_load(t, t.disk_load, load) : load;
    }
    sync128();
}

__device__ __noinline__ void cord_advance(WholeCtx &a, float, float, bool take) {
    if (!a.cord || !take) return;
    const int n = a.cord->n;
    for (int k = threadIdx.x; k < term_count(a); k += THREADS) {
        CableTerm &t = a.cable->term[k];
        if (t.count && (k < n || k >= 2*n)) {
            t.lambda = t.impulse;
            if (k >= 2*n) t.disk_load = fmaxf(0,dot(t.normal,t.lambda));
        }
    }
    sync128();
}

__device__ __noinline__ void cord_post_substep(WholeCtx &a) {
    if (!a.cord) return;
    const int n = a.cord->n, tid = threadIdx.x;
    CableEnv &c = *a.cable;
    const Whole &w = *a.s->whole;
    for (int i = tid; i < n; i += THREADS) {
        const CableTerm &t = c.term[i];
        a.cs->lam[i] = t.count ? dot(t.lambda,t.normal) : 0;
        if (a.cord->glue[i] < 0) {
            const int p = c.packed[i];
            const float *x = w.x[MAX_BODY+p/2]+3*(p%2);
            a.cs->v[i] += v3(x[0],x[1],x[2]);
        } else {
            const CablePoint &p = c.point[i];
            V v = p.v;
            for (int j = 0; j < p.n; ++j) {
                const int m = p.mover[j];
                for (int q = 0; q < w.free[m]; ++q) v += jacobian(p,j,q)*w.x[m][q];
            }
            a.cs->v[i] = v;
        }
    }
    for (int k = tid; k < c.nrow; k += THREADS) {
        CRow &r = c.row[k];
        const V j = c.term[2*n+k].lambda;
        r.jn = fmaxf(0,dot(j,r.n)); r.ju = dot(j,r.u); r.jw = dot(j,r.w);
    }
    sync128();
}

#include "mixed.h"

__device__ __noinline__ bool mixed_search_dev(const Soft &o, size_t en, const Cord &C, const CableShared &cs, CableEnv &c, float h) {
    return mixed_search({o, en}, C, cs, c, h);
}
