// Smooth barycentric lookup of the baked irradiance cache. With VIS=true, skips dark cells hidden under adjacent geometry.
template<bool VIS = false> D V cache_smooth(const World &w, const Placed &pose, const Surf &sf, const Hit &h, float min_e = 0.f) {
    const int copy = w.dbody && h.tri >= w.dtri0 ? h.tri-w.dtri0 : -1;
    const Shade &s = w.shade[copy < 0 ? h.tri : w.dsrc+copy%w.dtris];
    const int R = s.res;
    if (R <= 1) { float4 e = w.cache[s.cache]; return v3(e.x, e.y, e.z); }
    const Tri &t = w.tri[h.tri];
    float fu = h.u*R-.5f, fv = h.v*R-.5f;
    int i0 = int(floorf(fu)), j0 = int(floorf(fv));
    float du = fu-i0, dv = fv-j0;
    V p0 = sf.p+sf.ng*1e-3f;
    float max_e = 0.f;
    if constexpr (VIS) {
        for (int dj = 0; dj <= 1; dj++) for (int di = 0; di <= 1; di++) {
            int ii = i0+di, jj = j0+dj;
            if (ii < 0 || jj < 0 || ii+jj >= R) continue;
            float4 e = w.cache[s.cache+jj*R+ii];
            max_e = fmaxf(max_e, maxc(v3(e.x, e.y, e.z)));
        }
    }
    V sum = v3(0); float wt = 0;
    int ci = min(R-1, int(h.u*R)), cj = min(R-1-ci, int(h.v*R));
    for (int pass = 0; pass < (VIS ? 2 : 1); pass++) {
        int lo = pass ? -1 : 0;
        for (int dj = lo; dj <= 1; dj++) for (int di = lo; di <= 1; di++) {
            int ii = (pass ? ci : i0)+di, jj = (pass ? cj : j0)+dj;
            if (ii < 0 || jj < 0 || ii+jj >= R) continue;
            float4 e = w.cache[s.cache+jj*R+ii];
            if constexpr (VIS) {
                if (pass || maxc(v3(e.x, e.y, e.z)) < .8f*max_e || max_e < .5f*min_e) {
                    float cu = (ii+.5f)/R, cv = (jj+.5f)/R;
                    cu += (1/3.f-cu)*.03f; cv += (1/3.f-cv)*.03f;
                    V cp = t.a+t.e1*cu+t.e2*cv;
                    if (h.body) cp = pose[h.body]*cp;
                    cp += sf.ng*1e-3f;
                    V delta = cp-p0; float dist = len(delta);
                    Hit blk;
                    if (dist > 2e-4f && cast<true, 1>(w, pose, p0, delta*(1/dist), dist-2e-4f, blk)) continue;
                }
            }
            float wk = pass ? 1.f/(1.f+float(di*di+dj*dj)) : (di ? du : 1-du)*(dj ? dv : 1-dv);
            sum += v3(e.x, e.y, e.z)*wk; wt += wk;
        }
        if (wt > 1e-6f) return sum*(1/wt);
    }
    float4 e = w.cache[s.cache+cj*R+ci];
    return v3(e.x, e.y, e.z);
}
// Closest blocker among bodies not yet tested by an earlier cast<true> (bodies <= from_body already missed or hit near).
template<int SEE = 0> D bool near_hit(const World &w, const Placed &pose, V o, V d, float tmax, int from_body, Hit &h) {
    h.t = tmax; h.tri = -1;
    const int extra = pose.ex ? pose.ex->kind : 0;
    bool hit = false;
    for (int b = from_body+1; b < w.nb; b++) {
        if (extra && pose.ex->shapes.has(b)) continue;
        const BodyMesh &m = w.body[b];
        if (b == w.dbody || (w.dsecond && b == w.dbody+1)) {
            const int first = w.dnode0+pose.env*w.dnodes+(b == w.dbody ? 0 : w.dsecond);
            if (trace<false, SEE>(w, first, o, d, 0, tmax, h, b)) hit = true;
            continue;
        }
        V c = pose[b]*m.c-o;
        float s = dot(c, d);
        if (s < -m.r || s-m.r > tmax || !(len2(c)-s*s <= m.r*m.r)) continue;
        if (trace<false, SEE>(w, m.root, inv(pose[b], o), irot(pose[b].q, d), 0, tmax, h, b)) hit = true;
    }
    return hit;
}
template<bool CLEAR = false> D V smooth_outgoing(const World &w, const Placed &pose, V o, V d, const Hit &h, bool &tube) {
    Surf s = surface(w, pose, o, d, h, .02f);
    tube = maxc(s.emit) > 5;
    if (dot(s.ng, d) > 0 && !(CLEAR && w.clear.has(h.body))) return v3(0);
    return s.emit+s.rgb*(cache_smooth<false>(w, pose, s, h)*w.glow)*(1/PI);
}
// When a reflection resolves sub-cache detail, compute real direct light at the hit point and take only
// the smooth indirect rest from the visibility-checked cache (no 4 cm wedges, no re-bake).
template<bool CLEAR = false> D V reflect_direct(const World &w, const Placed &pose, const Surf &s, const Hit &h, int x, int y, float pixel_ref, float &rp_ref) {
    V p = s.p+s.ng*fmaxf(2e-5f, 2e-5f*s.t);
    V ed = v3(0), ed_baked = v3(0);
    for (int l = 0; l < w.nlight; l++) {
        const Light &lt = w.light[l];
        V to_l = v3(lt.cx, lt.cy, lt.z)-p;
        float dl2 = len2(to_l)+1e-6f, nl0 = dot(s.n, to_l), lmax = fmaxf(lt.hx, lt.hy)*w.lens.lamp;
        if (nl0 <= -lmax || dot(s.ng, to_l) <= -lmax || to_l.z <= 0) continue;
        V c_baked = (nl0 > 0) ? lt.emit*(4*lt.hx*lt.hy*nl0*to_l.z/(dl2*dl2)) : v3(0);
        float2 u = strat(x, y, 0, 1, 0x3c6ef372u^(unsigned(l)*0x27d4eb2du));
        LightSample ls = sample(lt, p, u, w.lens.lamp);
        float nl = dot(s.n, ls.d);
        if (nl <= 0 || dot(s.ng, ls.d) <= 0 || ls.d.z <= 0) continue;
        Hit z; V pass = v3(1);
        bool blk = cast<true, CLEAR ? 3 : 0>(w, pose, p, ls.d, ls.dist-.002f, z, {}, 0, &pass);
        if (!blk) {
            if constexpr (CLEAR) { ed += lt.emit*pass*(nl/ls.pdf); ed_baked += c_baked*pass; }
            else { ed += lt.emit*(nl/ls.pdf); ed_baked += c_baked; }
        } else {
            float lrad = fminf(lt.hx, lt.hy)*w.lens.lamp;
            float rpr = lrad*z.t/fmaxf(sqrtf(dl2)-z.t, .05f)/fmaxf(pixel_ref, 1e-6f);
            rp_ref = fmaxf(rp_ref, fminf(rpr, 32.f));
            if (z.body > 0 && z.body != h.body) ed_baked += c_baked;       // static cache skipped movable occluders
        }
    }
    V etot = cache_smooth<true>(w, pose, s, h, maxc(ed_baked)/fmaxf(maxc(w.glow), 1e-3f))*w.glow;
    V ei = vmax(v3(0), etot-ed_baked);
    return s.emit+s.rgb*((ed+ei)*(1/PI));
}
template<bool CLEAR = false> D V reflect_outgoing(const World &w, const Placed &pose, V o, V d, const Hit &h, int x, int y, float cone_r, V ref_w, float pixel_ref, float &rp_ref, bool &tube) {
    Surf s = surface(w, pose, o, d, h, .02f);
    tube = maxc(s.emit) > 5;
    if (dot(s.ng, d) > 0 && !(CLEAR && w.clear.has(h.body))) return v3(0);
    if (cone_r >= .020f || maxc(ref_w*s.rgb) <= .025f) return s.emit+s.rgb*(cache_smooth<false>(w, pose, s, h)*w.glow)*(1/PI);
    return reflect_direct<CLEAR>(w, pose, s, h, x, y, pixel_ref, rp_ref);
}
