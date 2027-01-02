// The next clear wall on a ray. What bends has no tree of its clear triangles alone: it moves; so there everything is asked for, and what is not clear passed over.
D bool clear_wall(const World &w, const Placed &pose, V o, V d, float far, Hit &h, float from) {
    // Round cables are opaque. In a mixed scene any clear soft
    // triangles are in the second tree.
    const int bent = w.dbody+(w.dsecond != 0);
    const bool bends = bent && w.clear.has(bent);
    Bodies skip{};
    if (bends) skip.add(bent);
    bool hit = cast<false, 2>(w, pose, o, d, far, h, skip, from);
    if (!bends) return hit;
    float t = hit ? h.t : far; Hit z;
    for (int k = 0; k < 8 && trace<false>(w, w.dnode0+pose.env*w.dnodes+w.dsecond, o, d, from, t, z, bent); k++) {
        if (w.tri[z.tri].mat&GLASS) { h = z; return true; }
        from = z.t; t = hit ? h.t : far;
    }
    return hit;
}
// Clear things, laid over the picture of everything else: wall by wall from the eye on, each with its reflection of the room and the little light it scatters.
__global__ void clear_kernel(const World w, const Pose *poses, const Camera *cams, Buffers g, int W, int H, int ss, const RenderExtra ex, int j) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= *g.count) return;
    const size_t at = __float_as_int(g.more[i].w);
    const int im = at/(size_t(W)*H), x = at%W, y = at/W%H;
    const Camera &c = cams[im];
    const Placed pose = placed(w, poses, c.env, ex);
    V left = v3(1), more = v3(0), o, d;
    float from = c.body > 0 ? .01f : 0;
    Hit h, z;
    const float pixel = 1/(c.fx*ss), far = g.pos[at].w > 0 ? g.pos[at].w/pixel*1.00001f : 1e30f;      // no farther than what shade_kernel saw
    if (camera_ray(c, pose, x, y, ss, j, o, d) && clear_wall(w, pose, o, d, far, h, from)) {
        // No filter follows, so the pattern is the same in every pixel: another one would show as a grid. What is dull gets more rays, else it shows hard edges.
        const float2 turn = r2(ss == 1 ? 0 : (y&1)*2+(x&1), make_float2(.5f, .5f));
        V e = v3(0);                                     // the light on the first wall that scatters some; those behind it get the same
        bool lit = false;
        for (int k = 0; k < 8 && (!k || clear_wall(w, pose, o, d, far, h, from)); k++) {
            from = h.t+1e-5f;
            Surf s = surface(w, pose, o, d, h, pixel);
            bool back = dot(s.ng, d) > 0;
            if (back) s = surface(w, pose, o+d*(2*h.t), -d, h, pixel);      // the smooth normal, seen from its own side
            const Tri &t = w.tri[h.tri];
            Material m = w.mat[paint(t)];
            if (m.tex >= 0 && w.dbody && h.tri >= w.dtri0) {
                // Film slopes follow the moving UV frame. The two faces have opposite handedness.
                const Shade &sh = w.shade[w.dsrc+(h.tri-w.dtri0)%w.dtris];
                float2 a = sh.uv[0], b = sh.uv[1], c = sh.uv[2];
                V u = unit(t.e1*(c.y-a.y)-t.e2*(b.y-a.y));
                V v = unit(t.e2*(b.x-a.x)-t.e1*(c.x-a.x));
                V map = s.rgb;
                V normal = unit(s.n+u*(2*map.x-1)+v*(2*map.y-1));
                if (dot(normal, d)*dot(s.n, d) > 0) s.n = normal;
                m.rgb = v3(1)+(m.rgb-v3(1))*map.z;
                // The first film spreads transmitted light over a cone. In contact the footprint vanishes.
                if (!k) g.left[at].w = fminf(3*ss, m.rough*m.rough*(far-h.t)/(far*pixel));
            }
            const bool dull = m.rough > .15f;
            V n = back ? -s.n : s.n;
            float cc = clamp(-dot(n, d), .02f, 1);
            V pass = wall(m, cc), shine = v3(0);
            float f = mirrored(m, 1-cc);
            if (k < 2 || (m.tex >= 0 && f > .25f)) {
                const int rays = k || m.rough < .1f ? 1 : dull ? 8 : 4;
                for (int i = 0; i < rays; i++) {                                // a little apart, as the surface is not quite smooth
                    float2 u = r2(i*16, turn);
                    float a = m.rough*m.rough*sqrtf(u.x/fmaxf(.05f, 1-u.x)), b = 2*PI*u.y;
                    V e0, e1; basis(n, e0, e1);
                    V f0 = unit(n+(e0*cosf(b)+e1*sinf(b))*a), q = d-f0*(2*dot(d, f0));
                    bool tube;
                    if (dot(q, n) > 0 && cast<false, 1>(w, pose, s.p+(back ? -s.ng : s.ng)*2e-5f, q, 1e30f, z)) shine += vmin(smooth_outgoing<true>(w, pose, s.p, q, z, tube), v3(25))*(1.f/rays);
                }
            }
            V dim = m.rgb*(1-powf(lets(m), 1/fmaxf(cc, .2f)));     // scattered in the wall, from whichever side the light comes. Not from the baked light: its grid would show
            if (!lit && maxc(dim*left) > .02f) {
                lit = true;
                const int each = dull ? 6 : 1, lamp = dull ? 4 : 1;           // rays to either side and to every lamp
                for (int l = 0; l < w.nlight*lamp; l++) {
                    const Light &from = w.light[l/lamp];
                    LightSample q = sample(from, s.p, r2(l%lamp*16, turn), w.lens.lamp);
                    if (q.d.z > 0 && !cast<true, 1>(w, pose, s.p+q.d*1e-4f, q.d, q.dist-.002f, z)) e += from.emit*(fabsf(dot(n, q.d))/(q.pdf*lamp));
                }
                for (int i = 0; i < 2*each; i++) {
                    const float2 u = r2(i/2*16, turn);
                    V side = i&1 ? -n : n, q = cosine(side, u.x, u.y);
                    bool tube;
                    if (!cast<false, 1>(w, pose, s.p+q*1e-4f, q, 1e30f, z)) continue;
                    V b = outgoing<true>(w, pose, s.p, q, z, tube);
                    if (!tube) e += b*(PI*.5f/each);
                }
            }
            more += left*(shine*f+dim*e*((1-f)/PI)+s.emit);
            left = left*pass;
        }
    }
    put(g.left[at], left); put(g.more[at], more);
}

template<int SEEN, bool MULTI = false>                                       // 0: nothing clear in the scene, 1: something, 2: also something full
__global__ void shade_kernel(const World w, const Pose *poses, const Camera *cams, Buffers g, int W, int H, int ss, int gather, const RenderExtra ex, int j) {
    constexpr bool CLEAR = SEEN > 0;
    int x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y, im = blockIdx.z;
    if (x >= W || y >= H) return;
    const Camera &c = cams[im];
    const Placed pose = placed(w, poses, c.env, ex);
    size_t at = (size_t(im)*H+y)*W+x;
    float pixel = 1/(c.fx*ss);
    V o, d;
    bool dark = !camera_ray(c, pose, x, y, ss, MULTI ? j : -1, o, d);
    int sample_id = MULTI ? j : 0, count = MULTI ? c.samples : 1;
    float4 none = make_float4(0, 0, 0, 0);
    for (int k = 0; k < 3; k++) g.a[k][at] = none;
    g.nrm[at] = g.rgb[at] = none;
    g.pos[at] = make_float4(0, 0, 0, -1);
    Hit h;
    // The wrist camera sits inside its own lens, so it starts looking 10 mm out.
    const float from = c.body > 0 ? .01f : 0;
    float way = 0;
    if constexpr (CLEAR) { g.left[at] = make_float4(1, 1, 1, 0); put(g.more[at], v3(0)); }
    if (dark) return;
    V clean = v3(1);
    bool seen = cast<false, CLEAR ? 3 : 0>(w, pose, o, d, 1e30f, h, {}, from, &clean);
    if (CLEAR && clean.x == 0) g.more[atomicAdd(g.count, 1)].w = __int_as_float(int(at));         // for clear_kernel
    if constexpr (SEEN == 2) behind(w, pose, o, d, seen, h, from, way);
    if (!seen) return;
    Surf s = surface(w, pose, o, d, h, pixel);
    if constexpr (CLEAR) {
        if (dot(s.ng, d) > 0 && w.clear.has(h.body)) { s = surface(w, pose, o+d*(2*h.t), -d, h, pixel); s.n = -s.n; s.ng = -s.ng; }      // the inside of a clear thing that is painted outside
        s.t += way;
    }
    if (maxc(s.emit) > 5) { g.rgb[at] = make_float4(s.emit.x, s.emit.y, s.emit.z, -1); return; }
    V vv = -d, p = s.p+s.ng*fmaxf(2e-5f, 2e-5f*s.t);
    float nv = fmaxf(.02f, dot(s.n, vv)), alpha = fmaxf(.0025f, s.rough*s.rough), a2 = alpha*alpha;
    V f0 = lerp(v3(s.f0), s.rgb, s.metal), diffuse = s.rgb*(1-s.metal);
    bool mirror = s.rough < .56f;
    if (!mirror) diffuse += f0*.6f;
    diffuse = diffuse*(1-s.f0*(1-s.metal));
    g.pos[at] = make_float4(s.p.x, s.p.y, s.p.z, s.t*pixel);
    g.nrm[at] = make_float4(s.n.x, s.n.y, s.n.z, s.rough);
    g.rgb[at] = make_float4(diffuse.x, diffuse.y, diffuse.z, float(1+paint(w.tri[h.tri])));
    V direct = v3(0), indirect = v3(0), spec = s.emit;
    float r_pen = 1e9f, r_term = 0.f;
    for (int l = 0; l < w.nlight; l++) {
        const Light &lt = w.light[l];
        const float2 u = strat(x, y, sample_id, count, 0x517cc1b7u^(unsigned(l)*0x27d4eb2du));
        LightSample ls = sample(lt, p, u, w.lens.lamp);
        float nl = dot(s.n, ls.d);
        V to_l = v3(lt.cx, lt.cy, lt.z)-p;
        float dl = len(to_l), lrad = fminf(lt.hx, lt.hy)*w.lens.lamp;
        float ntl = dot(s.n, to_l);
        bool term = fabsf(ntl) < 1.5f*lrad && dot(s.ng, to_l) > -1.5f*lrad && to_l.z > -1.5f*lrad;
        if (nl <= 0 || dot(s.ng, ls.d) <= 0 || ls.d.z <= 0) {
            if (term) r_term = 6.f;
            continue;
        }
        Hit z; V pass = v3(1);                           // what clear walls leave of its light
        if (cast<true, CLEAR ? 3 : 0>(w, pose, p, ls.d, ls.dist-.002f, z, {}, 0, &pass)) {
            float rp = lrad*z.t/fmaxf(dl-z.t, .05f)/fmaxf(s.t*pixel, 1e-6f);
            if (z.t > .015f && fminf(r_pen, rp) > 3.f && z.body+1 < w.nb) { // find any closer small occluder after z.body
                Hit z2;
                if (near_hit<CLEAR ? 1 : 0>(w, pose, p, ls.d, fminf(z.t, .05f), z.body, z2)) {
                    z.t = z2.t;
                    rp = lrad*z.t/fmaxf(dl-z.t, .05f)/fmaxf(s.t*pixel, 1e-6f);
                }
            }
            r_pen = fminf(r_pen, clamp(rp, .1f, 48.f));
            continue;
        }
        if (term) r_term = 6.f;
        if constexpr (CLEAR) {
            if (fminf(pass.x, fminf(pass.y, pass.z)) < .99f) r_pen = fminf(r_pen, 8.f);
            direct += lt.emit*pass*(nl/ls.pdf);
        } else {
            direct += lt.emit*(nl/ls.pdf);
        }
        if (mirror) {
            ls = sample(lt, p, u); nl = fmaxf(0, dot(s.n, ls.d));     // its reflection keeps its size
            V m = unit(vv+ls.d);
            float nh = fmaxf(0, dot(s.n, m)), dd = ggx(nh, a2), g1 = smith(nv, a2), pb = dd*g1/(4*nv);
            V shine = fresnel(f0, dot(vv, m))*lt.emit*(dd*g1*smith(nl, a2)/(4*nv)/(ls.pdf+pb));
            if constexpr (CLEAR) shine = shine*pass;
            spec += shine;
        }
    }
    r_pen = s.metal > .5f ? 0.f : (r_pen < 1e8f ? r_pen : r_term);
    g.a[0][at] = make_float4(direct.x, direct.y, direct.z, r_pen);
    for (int k = 0; k < gather; k++) {
        float2 u = strat(x, y, sample_id*gather+k, count*gather, 0x9e3779b9u);
        V q = cosine(s.n, u.x, u.y);
        Hit z; bool tube;
        if (dot(q, s.ng) <= 0 || !cast<false, CLEAR>(w, pose, p, q, 1e30f, z)) continue;
        V r = outgoing<CLEAR>(w, pose, p, q, z, tube, x, y, sample_id, count, 0x510e527fu+32*k);
        if (!tube) indirect += r*(PI/gather);
    }
    g.a[1][at] = make_float4(indirect.x, indirect.y, indirect.z, 0);
    float r_spec = 0;
    if (mirror) {
        V a, b; basis(s.n, a, b);
        V lv = v3(dot(vv, a), dot(vv, b), nv), m = visible_normal(unit(lv), alpha, strat(x, y, sample_id, count, 0x243f6a88u));
        V q = unit(a*m.x+b*m.y+s.n*m.z);
        q = 2*dot(vv, q)*q-vv;
        float nl = dot(s.n, q);
        Hit z; bool tube;
        float tref = 1e6f, rp_ref = 0.f;
        if (nl > 0 && dot(q, s.ng) > 0 && cast<false, CLEAR>(w, pose, p, q, 1e30f, z)) {
            tref = z.t;
            V ref_w = fresnel(f0, fmaxf(0, nv*m.z+lv.x*m.x+lv.y*m.y))*smith(nl, a2);
            V r = MULTI ? outgoing<CLEAR>(w, pose, p, q, z, tube, x, y, j, count, 0x1f83d9abu)
                        : reflect_outgoing<CLEAR>(w, pose, p, q, z, x, y, alpha*tref, ref_w, (s.t+tref)*pixel, rp_ref, tube);
            if (tube) {
                float pl = 0;
                for (int l = 0; l < w.nlight; l++) {
                    const Light &t = w.light[l];
                    V e = p+q*z.t;
                    if (fabsf(e.x-t.cx) < t.hx*1.1f && fabsf(e.y-t.cy) < t.hy*1.1f) {
                        pl = z.t*z.t/(fmaxf(1e-3f, q.z)*4*t.hx*t.hy);
                        r = t.emit;
                    }
                }
                float pb = ggx(fmaxf(0, m.z), a2)*smith(nv, a2)/(4*nv);
                r = r*(pb/(pb+pl));
            }
            r = vmin(r, v3(25));
            spec += ref_w*r;
        }
        r_spec = fmaxf(fminf((alpha/pixel)*(tref/(s.t+tref)), 64.f), rp_ref);
    }
    g.a[2][at] = make_float4(spec.x, spec.y, spec.z, r_spec);
}
