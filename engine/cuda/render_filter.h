// Edge-stopping a-trous filter. Direct light is guided by blocker-derived penumbra radius (.w), specular by GGX lobe footprint (.w).
__global__ __launch_bounds__(64, 16) void filter_kernel(Buffers g, int W, int H, int step, int mask) {
    int x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y;
    if (x >= W || y >= H) return;
    size_t base = size_t(blockIdx.z)*H*W, at = base+size_t(y)*W+x;
    float4 p4 = g.pos[at], n4 = g.nrm[at];
    float id = g.rgb[at].w;
    if (p4.w < 0) { for (int k = 0; k < 3; k++) if (mask>>k & 1) g.b[k][at] = g.a[k][at]; return; }
    float4 a0 = (mask & 1) ? g.a[0][at] : make_float4(0, 0, 0, 0);
    float4 a2 = (mask & 4) ? g.a[2][at] : make_float4(0, 0, 0, 0);
    float rp = a0.w, sp = a2.w;
    float sp_eff = (rp > 0 && rp < sp) ? rp : sp;
    bool do0 = (mask & 1) && (step == 1 || (step == 2 && rp > 0) || rp > step*.85f);
    bool dil0 = (mask & 1) && (step == 2 && rp == 0.f);
    bool do1 = (mask & 2) != 0;
    bool do2 = (mask & 4) && (n4.w < .56f) && (step <= 2 || sp_eff > step*.85f);
    if (!do0 && !dil0 && (mask & 1)) g.b[0][at] = a0;
    if (!do2 && (mask & 4)) g.b[2][at] = a2;
    if (!do0 && !dil0 && !do1 && !do2) return;
    V p = v3(p4.x, p4.y, p4.z), n = v3(n4.x, n4.y, n4.z), sum[3] = {};
    float weight[3] = {}, sharp = 1/(p4.w*step*1.5f+2e-5f);
    float sharp_ds = step > 2 ? 1/(p4.w*3.f+2e-5f) : sharp;
    float rp_min = 1e9f, sp_inv = 0, sp_den = 0;
    const float s2 = float(step*step);
    const float sg0 = rp*.45f, inv2sg0 = do0 && step > 2 ? -.5f/(sg0*sg0) : 0.f;
    const float sg2 = sp_eff*.45f, inv2sg2 = do2 && step > 2 ? -.5f/(sg2*sg2) : 0.f;
    const float a_s = fmaxf(.0025f, n4.w*n4.w), spec_n = 1.f/fmaxf(2e-3f, 2.f*a_s*a_s);
    const float k01 = step > 2 && do0 ? .25f*expf(s2*inv2sg0) : .25f, k02 = step > 2 && do0 ? .0625f*expf(4.f*s2*inv2sg0) : .0625f;
    const float k21 = step > 2 && do2 ? .25f*expf(s2*inv2sg2) : .25f, k22 = step > 2 && do2 ? .0625f*expf(4.f*s2*inv2sg2) : .0625f;
    auto kw = [](int a, float w1, float w2) { return a == 0 ? .375f : a == 1 ? w1 : w2; };
    for (int j = -2; j <= 2; j++) {
        int v = y+j*step;
        if (v < 0 || v >= H) continue;
        int aj = abs(j);
        float w0j = kw(aj, k01, k02), w1j = kw(aj, .25f, .0625f), w2j = kw(aj, k21, k22);
        for (int i = -2; i <= 2; i++) {
            int u = x+i*step;
            if (u < 0 || u >= W) continue;
            size_t q = base+size_t(v)*W+u;
            float4 a = g.pos[q], b = g.nrm[q];
            if (a.w < 0) continue;
            float nd = fmaxf(0.f, n.x*b.x+n.y*b.y+n.z*b.z);
            float c = nd*nd; c *= c; c *= c; c *= c; c *= c;
            if (c < 1e-4f) continue;
            int ai = abs(i);
            float pd = fabsf(dot(n, v3(a.x, a.y, a.z)-p));
            float f = (do1 || step <= 2) ? c*expf(-pd*sharp) : 0.f;
            float f_ds = (step > 2 && (do0 || do2)) ? (pd*sharp_ds > 7.f ? 0.f : c*expf(-pd*sharp_ds)) : f;
            if (do0) {
                float4 z = g.a[0][q];
                float r = f_ds*kw(ai, k01, k02)*w0j;
                if (step == 1 && z.w > 0 && f > .25f) rp_min = fminf(rp_min, z.w);
                sum[0] += v3(z.x, z.y, z.z)*r; weight[0] += r;
            } else if (dil0) {
                float zw = g.a[0][q].w;
                float d2 = float(i*i+j*j)*s2;
                if (zw > 4.f && f > .25f && d2 <= .25f*zw*zw) rp_min = fminf(rp_min, zw);
            }
            if (do1) {
                float4 z = g.a[1][q];
                float fk = f*kw(ai, .25f, .0625f)*w1j;
                sum[1] += v3(z.x, z.y, z.z)*fk; weight[1] += fk;
            }
            if (do2) {
                float r = g.rgb[q].w == id ? f_ds*kw(ai, k21, k22)*w2j : 0.f;
                if (r > 0) {
                    if ((i || j) && nd < .99999f) r *= expf(-(1.f-nd)*spec_n);
                    float4 z = g.a[2][q];
                    if (step == 1) { sp_inv += r/fmaxf(z.w, .5f); sp_den += r; }
                    sum[2] += v3(z.x, z.y, z.z)*r; weight[2] += r;
                }
            }
        }
    }
    if (do0) {
        V r = sum[0]/fmaxf(weight[0], 1e-9f);
        float rp_out = step == 1 ? (rp_min < 1e8f ? rp_min : 0.f) : rp;
        g.b[0][at] = make_float4(r.x, r.y, r.z, rp_out);
    } else if (dil0) {
        g.b[0][at] = make_float4(a0.x, a0.y, a0.z, rp_min < 1e8f ? rp_min : 0.f);
    }
    if (do1) { V r = sum[1]/fmaxf(weight[1], 1e-9f); g.b[1][at] = make_float4(r.x, r.y, r.z, 0.f); }
    if (do2) {
        V r = sum[2]/fmaxf(weight[2], 1e-9f);
        float sp_out = step == 1 ? (sp_inv > 0 ? sp_den/sp_inv : sp) : sp;
        g.b[2][at] = make_float4(r.x, r.y, r.z, sp_out);
    }
}

D V agx(V c) {
    V x = v3(.842479062253094f, .0423282422610123f, .0423756549057051f)*c.x+v3(.0784335999999992f, .878468636469772f, .0784336f)*c.y
         +v3(.0792237451477643f, .0791661274605434f, .879142973793104f)*c.z;
    float *f = &x.x;
    for (int i = 0; i < 3; i++) {
        float a = clamp((log2f(fmaxf(f[i], 1e-10f))+12.47393f)/(4.026069f+12.47393f), 0, 1), b = a*a, e = b*b;
        f[i] = 15.5f*e*b-40.14f*e*a+31.96f*e-6.868f*b*a+.4298f*b+.1191f*a-.00232f;
    }
    return v3(1.19687900512017f, -.0528968517574562f, -.0529716355144438f)*x.x+v3(-.0980208811401368f, 1.15190312990417f, -.0980434501171241f)*x.y
          +v3(-.0990297440797205f, -.0989611768448433f, 1.15107367264116f)*x.z;
}
D V radiance(const Buffers &g, size_t at) {
    float4 a = g.rgb[at], b = g.a[0][at], c = g.a[1][at], d = g.a[2][at];
    V r = v3(a.x, a.y, a.z);
    return a.w < 0 ? r : r*v3(b.x+c.x, b.y+c.y, b.z+c.z)*(1/PI)+v3(d.x, d.y, d.z);
}
// CLEAR as a template, here and above: the pictures without clear things must come out of the very same arithmetic as before, to the last bit.
template<bool CLEAR> D V pixel(const Buffers &g, int image, int x, int y, int W, int H, int ss, float exposure, int samples) {
    V sum = v3(0);
    for (int j = 0; j < ss; j++) for (int i = 0; i < ss; i++) {
        size_t at = (size_t(image)*H+y*ss+j)*W+x*ss+i;
        V r = radiance(g, at);
        if constexpr (CLEAR) {
            float4 t = g.left[at], m = g.more[at];
            int k = int(t.w+.5f);
            if (k > 0 && x*ss+i >= k && x*ss+i+k < W && y*ss+j >= k && y*ss+j+k < H)
                r = r*.4f+(radiance(g, at-k)+radiance(g, at+k)+radiance(g, at-k*W)+radiance(g, at+k*W))*.15f;
            r = r*v3(t.x, t.y, t.z)+v3(m.x, m.y, m.z);
        }
        if (g.rgb[at].w == 0 && !(CLEAR && maxc(r) > 0)) continue;
        sum += samples == 1 ? vmin(vmax(agx(r*exposure), v3(0)), v3(1)) : r;
    }
    return sum/float(ss*ss);
}
D void put(uint8_t *out, size_t at, V c) {
    uint8_t *o = out+3*at;
    o[0] = uint8_t(c.x*255+.5f); o[1] = uint8_t(c.y*255+.5f); o[2] = uint8_t(c.z*255+.5f);
}
// A small real camera (engine/real.py): the picture of always through a lens that is not quite sharp, a Gaussian of `soft` pixels cut to 3 x 3.
template<bool CLEAR> __global__ void average_kernel(Buffers g, int W, int H, int ss, float exposure, int pass, int samples) {
    int x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y, w = W/ss, h = H/ss;
    if (x >= w || y >= h) return;
    V c = pixel<CLEAR>(g, blockIdx.z, x, y, W, H, ss, exposure, samples);
    float4 &sum = g.b[0][(size_t(blockIdx.z)*h+y)*w+x];
    if (pass) c += v3(sum.x, sum.y, sum.z);
    if (samples > 1 && pass+1 == samples)
        c = vmin(vmax(agx(c*(exposure/samples)), v3(0)), v3(1));
    sum = make_float4(c.x, c.y, c.z, 0);
}
__global__ void lens_kernel(Buffers g, const Camera *cams, const Lens lens, int w, int h, uint8_t *out) {
    int x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y;
    if (x >= w || y >= h) return;
    const float4 *in = g.b[0]+size_t(blockIdx.z)*w*h;
    const float soft = cams[blockIdx.z].body > 0 ? lens.soft : lens.room;
    float e = soft > 0 ? expf(-.5f/(soft*soft)) : 0, n = 1/((1+2*e)*(1+2*e));
    V v = v3(0);
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
        float4 q = in[min(h-1, max(0, y+j))*w+min(w-1, max(0, x+i))];
        v += v3(q.x, q.y, q.z)*(n*(i ? e : 1)*(j ? e : 1));
    }
    if (lens.saturation != 1) {
        const V grey = v3(dot(v, v3(.2126f, .7152f, .0722f)));
        v = vmin(vmax(grey+(v-grey)*lens.saturation, v3(0)), v3(1));
    }
    put(out, (size_t(blockIdx.z)*h+y)*w+x, v);
}
