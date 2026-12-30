// The winding integral is L(q) = L0 + R q - thickness q²/(4 pi).
// Differentiate the strip's strain in the hub coordinate as well as its
// nodes. A frozen prediction of either side injects energy on a short span.
D float winding_radius(const Params &P, float q) { return P.outer-P.layer*q*.159154943f; }
D float payout(const EnvView &e, const Params &P) {
    const float q = e.dyn[P.reel].angle;
    return fmaxf(.001f,P.tail+q*(P.outer+winding_radius(P,q))*.5f)/P.tail;
}
D STri unwound(STri t,float ratio) {
    if (ratio != 1) {
        t.inv[0] /= ratio;
        t.inv[2] /= ratio;
        t.area *= ratio;
    }
    return t;
}

// After the two mesh checkpoints, before CCD reuses the search buffer.
D float4 *reel_column(const SoftHere &H) {
    static_assert(NEAR_CORNERS*sizeof(SRow) >= 5*MAX_SOFT*sizeof(float4));
    return reinterpret_cast<float4 *>(H.of(H.o.raw,H.o.rows))+4*H.o.n;
}
__device__ __noinline__ void reel_prepare(Shared &s, SoftShared &c, const SoftHere &H,
                                         const EnvView &e, const Params &P, float h) {
    const Soft &o = H.o;
    const STriNow *tn = H.of(o.t,o.ntri);
    const float rate = winding_radius(P,e.dyn[P.reel].angle)/(P.tail*c.payout);
    float sum[2] = {};
    for (int i = threadIdx.x; i < o.n; i += THREADS) {
        V g = {};
        for (int j = o.tri_first[i]; j < o.tri_first[i+1]; j++) {
            const int f = o.tri_of[j]>>2, z = o.tri_of[j]&3;
            const STri t = unwound(o.tri[f],c.payout);
            const Stuff &m = o.stuff[t.stuff];
            const STriNow &y = tn[f];
            const float a = z == 0 ? -(t.inv[0]+t.inv[2]) : t.inv[2*z-2];
            const float b = z == 0 ? -(t.inv[1]+t.inv[3]) : t.inv[2*z-1];
            // du/dq = -u L'/L, dv/dq = 0. Use the same positive material
            // tangent as pull_of. For an axial strip the limiting torque
            // at small strain is radius times tension.
            const float u = -rate*len2(y.u), shear = -rate*dot(y.u,y.v);
            const float A = t.area*h*(h*(1+m.stuck)+m.slow);
            g += ((y.u*(a*m.along)+y.v*(b*m.both))*u+(y.u*b+y.v*a)*(y.shear*shear))*A;
            if (!z) {
                sum[0] += rate*dot(y.u,y.bu);
                sum[1] += A*(m.along*u*u+y.shear*shear*shear);
            }
        }
        reel_column(H)[i] = f4(g);
    }
    add_up(c,sum,2);
    // The mechanism row supplies the hub diagonal and its rest torque.
    ONCE s.whole->mech.reel = sum[1] == 0 ? MechanismRow{} : MechanismRow{uint8_t(P.reel),0,true,true,v3(1,0,0),{}, {},
                               -sum[0]/sum[1],1/sum[1],-INFINITY,INFINITY};
    meet();
}
D float reel_speed(const WholeCtx &ctx) {
    const int b = ctx.p->reel;
    const Body &m = ctx.body[b];
    return joint_speed(*ctx.s,ctx.e->tie[m.tie-1],ctx.e->tie+m.root-1)+ctx.s->whole->x[b][0];
}
// The two off-diagonal products are exact transposes, including seams.
__device__ __noinline__ void reel_cross(WholeCtx &ctx, const SoftHere &H, const V *look, float4 *out, bool product) {
    const int b = ctx.p->reel;
    Whole &W = *ctx.s->whole;
    const float w = product ? W.pcgV[1][b][0] : -reel_speed(ctx);
    float y[1] = {};
    for (int i = threadIdx.x; i < H.o.n; i += THREADS) {
        const V g = v3(reel_column(H)[i]);
        out[i] = f4(v3(out[i])+g*w);
        y[0] += dot(look[i],g);
    }
    add_up(*ctx.ss,y,1);
    ONCE {
        if (product) W.pcgV[2][b][0] += y[0];
        else W.r[b][0] -= y[0];
    }
    meet();
}

__device__ __noinline__ void reel_line(WholeCtx &ctx, const SoftHere &H, const V *look) {
    float y[2] = {};
    for (int i = threadIdx.x; i < H.o.n; i += THREADS) {
        const V g = v3(reel_column(H)[i]);
        y[0] += dot(v3(H.v()[i]),g); y[1] += dot(look[i],g);
    }
    add_up(*ctx.ss,y,2);
    ONCE {
        const float dw = ctx.s->whole->d[ctx.p->reel][0];
        ctx.ss->slope += dw*y[0]+reel_speed(ctx)*y[1];
        ctx.ss->curvature += 2*dw*y[1];
    }
    meet();
}
