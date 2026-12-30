// Patches of a stiff sheet (paper, card): the solver's second preconditioner. Included by soft_tick.h; engine/patch.py makes the patches and says why.
//
// Groups of about 16 nodes move as rigid pieces, each with six numbers: how fast its middle goes, and how fast it turns (times o.wide, so that both are of one size). Their matrix is what the net answers when
// neighbouring pieces move against each other, with the weight of the nodes and the contacts they have now. It is block-tridiagonal as that of a thin wall, a piece counting as two nodes there, and shell_factor does it.
// Of the bending only each hinge's own part is in it: with all of it no round is saved.
struct Piece { const SLot *lot; int own, at; };          // where the numbers of a piece are: its block, and which of the block's pseudo-nodes is its first
D Piece piece_of(const Soft &o, int p) { const int b = o.phome[p]; return {o.plot+b, b, 2*p-o.plot[b].first}; }
D V part(int a, V arm, V f) { return a < 3 ? v3(a == 0 ? f.x : a == 1 ? f.y : f.z, 0, 0) : v3(a == 3 ? arm.y*f.z-arm.z*f.y : a == 4 ? arm.z*f.x-arm.x*f.z : arm.x*f.y-arm.y*f.x, 0, 0); }

// What the pieces' net answers, from where it is at the beginning of the substep. One row of the matrix after another: 6 for each piece.
__device__ __noinline__ void patch_begin(const Soft &o, int en, float h) {
    const SoftHere H{o, size_t(en)}; const D3 *x = H.x(); const STriNow *tn = H.of(o.t, o.ntri); const SHingeNow *hn = H.of(o.h, o.nhinge); float4 *arm = H.of(o.parm, o.n), *base = H.of(o.pbase, o.npfactor);
    const int tid = threadIdx.x, G = o.npatch;
    const float per = 1/o.wide;
    for (int p = tid; p < G; p += THREADS) {
        const int from = o.pfirst[p], to = o.pfirst[p+1]; if (from == to) continue;
        const D3 zero = x[o.pnode[from]]; V m = v3(0);
        for (int k = from; k < to; k++) m += x[o.pnode[k]]-zero;
        m = m*(1.f/(to-from));
        for (int k = from; k < to; k++) { const int i = o.pnode[k]; arm[i] = f4(((x[i]-zero)-m)*per); }
    }
    meet();
    const int *tf = o.phome+G, *hf = tf+G+1, *tl = o.plist, *hl = tl+tf[G];
    for (int u = tid; u < 6*G; u += THREADS) {
        const int p = u/6, a = u%6; const Piece y = piece_of(o, p); const SPlace s = place_of(o.plot, *y.lot); const int row = 3*y.at+a;
        float *own = (float *)(base+s.d+row*s.wd), *back = (float *)(base+s.f+row*s.wf);
        for (int j = 0; j < 4*s.wd; j++) own[j] = 0;
        for (int j = 0; j < 4*s.wf; j++) back[j] = 0;
        for (int j = 0; j < s.wn; j++) base[s.n+row*s.wn+j] = make_float4(0, 0, 0, 0);
        auto add = [&](int i, V f) {
            const int q = o.pof[i]; if (q < 0) return;       // fixed
            const int b = o.phome[q];
            if (b != y.own && b != y.lot->prev) return;
            float *to = (b == y.own ? own : back)+3*(2*q-o.plot[b].first); const V w = cross(v3(arm[i]), f);
            to[0] += f.x; to[1] += f.y; to[2] += f.z; to[3] += w.x; to[4] += w.y; to[5] += w.z;
        };
        for (int k = tf[p]; k < tf[p+1]; k++) {
            const STri &t = o.tri[tl[k]]; const STriNow &n = tn[tl[k]]; const Stuff &m = o.stuff[t.stuff];
            V l0[3], l1[3], l2[3]; float e0 = 0, e1 = 0, e2 = 0;
            for (int z = 0; z < 3; z++) {
                const float c = z == 0 ? -(t.inv[0]+t.inv[2]) : t.inv[2*z-2], d = z == 0 ? -(t.inv[1]+t.inv[3]) : t.inv[2*z-1];
                l0[z] = n.u*c; l1[z] = n.v*d; l2[z] = n.u*d+n.v*c;
                if (o.pof[t.v[z]] == p) { const V r = v3(arm[t.v[z]]); e0 += part(a, r, l0[z]).x; e1 += part(a, r, l1[z]).x; e2 += part(a, r, l2[z]).x; }
            }
            const float A = t.area*(h*h*(1+m.stuck)+h*m.slow), s0 = (m.along*e0+m.both*e1)*A, s1 = (m.both*e0+m.across*e1)*A, s2 = n.shear*e2*A;
            for (int z = 0; z < 3; z++) add(t.v[z], l0[z]*s0+l1[z]*s1+l2[z]*s2);
        }
        for (int k = hf[p]; k < hf[p+1]; k++) {
            const SHinge &g = o.hinge[hl[k]]; const SHingeNow &n = hn[hl[k]]; float e = 0;
            for (int z = 0; z < 4; z++) if (o.pof[g.v[z]] == p) e += part(a, v3(arm[g.v[z]]), n.g[z]).x;
            e *= answers(o.stuff[g.stuff], h)*g.k;
            for (int z = 0; z < 4; z++) add(g.v[z], n.g[z]*e);
        }
    }
    meet();
}
// The factor, with what the nodes weigh and how they are pressed now (load: a 3 x 3 block for each).
__device__ __noinline__ void patch_ready(const Soft &o, int en) {
    const SoftHere H{o, size_t(en)}; const float4 *arm = H.of(o.parm, o.n), *load = H.of(o.pload, 4*o.n), *base = H.of(o.pbase, o.npfactor); float4 *room = H.of(o.pfactor, o.npfactor);
    const int tid = threadIdx.x;
    meet();
    for (int k = tid; k < o.npfactor; k += THREADS) room[k] = base[k];
    meet();
    for (int u = tid; u < 6*o.npatch; u += THREADS) {
        const int p = u/6, a = u%6; const Piece y = piece_of(o, p); const SPlace s = place_of(o.plot, *y.lot); const int row = 3*y.at+a;
        float *own = (float *)(room+s.d+row*s.wd)+3*y.at, more = 1e-9f; const V e = v3(a%3 == 0 ? 1.f : 0.f, a%3 == 1 ? 1.f : 0.f, a%3 == 2 ? 1.f : 0.f);
        for (int k = o.pfirst[p]; k < o.pfirst[p+1]; k++) {
            const int i = o.pnode[k]; const V r = v3(arm[i]), f = sym(load+2*i, a < 3 ? e : cross(e, r)), w = cross(r, f);
            own[0] += f.x; own[1] += f.y; own[2] += f.z; own[3] += w.x; own[4] += w.y; own[5] += w.z; more += .05f*o.node[i].mass;
        }
        own[a] += a > 2 ? more : 1e-9f;                       // a piece whose nodes all lie in one line could spin about it
    }
    meet();
    shell_factor(o.plot, 0, o.nplot, room);
}
// In every round, once each node has its own answer: q += what the pieces answer to r. Returns this thread's part of r q, of all nodes.
__device__ __noinline__ float patch_answer(const Soft &o, int en, const float4 *r, float4 *q) {
    const SoftHere H{o, size_t(en)}; const float4 *arm = H.of(o.parm, o.n), *F = H.of(o.pfactor, o.npfactor); float4 *y4 = H.of(o.psweep, 2*o.npsweep), *z4 = y4+o.npsweep; float *y = (float *)y4, *z = (float *)z4;
    const int tid = threadIdx.x;
    meet();
    for (int p = tid; p < o.npatch; p += THREADS) {
        V f = v3(0), w = v3(0);
        for (int k = o.pfirst[p]; k < o.pfirst[p+1]; k++) { const int i = o.pnode[k]; const V a = v3(r[i]); f += a; w += cross(v3(arm[i]), a); }
        const Piece s = piece_of(o, p); float *to = y+4*s.lot->sweep+3*s.at;
        to[0] = f.x; to[1] = f.y; to[2] = f.z; to[3] = w.x; to[4] = w.y; to[5] = w.z;
    }
    meet();
    for (int s = 1; s < o.npstage; s++) {
        for (int k = o.pstage[s]+tid; k < o.pstage[s+1]; k += THREADS) {
            const SLot &l = o.plot[o.pline[k]>>10]; const int i = o.pline[k]&1023; const SPlace p = place_of(o.plot, l);
            y[4*l.sweep+i] -= along(F+p.f+i*p.wf, y4+o.plot[l.prev].sweep, p.wf);
        }
        meet();
    }
    for (int s = o.npstage-1; s >= 0; s--) {
        for (int k = o.pstage[s]+tid; k < o.pstage[s+1]; k += THREADS) {
            const SLot &l = o.plot[o.pline[k]>>10]; const int i = o.pline[k]&1023; const SPlace p = place_of(o.plot, l);
            float a = along(F+p.d+i*p.wd, y4+l.sweep, p.wd);
            if (l.next >= 0) a -= along(F+p.n+i*p.wn, z4+o.plot[l.next].sweep, p.wn);
            z[4*l.sweep+i] = a;
        }
        meet();
    }
    float sum = 0;
    for (int i = tid; i < o.n; i += THREADS) {
        if (o.pof[i] >= 0) { const Piece s = piece_of(o, o.pof[i]); const float *a = z+4*s.lot->sweep+3*s.at; q[i] = f4(v3(q[i])+v3(a[0], a[1], a[2])+cross(v3(a[3], a[4], a[5]), v3(arm[i]))); }
        sum += dot(v3(r[i]), v3(q[i]));
    }
    return sum;
}
