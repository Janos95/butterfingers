// Ray-traced images of the same triangles the contact solver uses.
//
// Each pixel is a grid of SS x SS samples. A sample casts one camera ray, one shadow ray per ceiling light,
// a few diffuse gather rays that read a baked irradiance cache, and one reflection ray. Lighting is
// filtered across neighbouring samples of the same surface, multiplied by the unfiltered texture, tone
// mapped with AgX and averaged. With multiple samples per subpixel the samples
// themselves replace the spatial filter and are averaged before tone mapping.
#include "sim.h"
#include <condition_variable>
#include <mutex>

namespace {
struct Placed {                                          // one environment; body MAX_BODY+i: grain i
    const Pose *pose; int env; const Pose *grain; const RenderExtra *ex;
    D const Pose &operator[](int b) const { return b < MAX_BODY ? pose[b] : grain[b-MAX_BODY]; }
};
constexpr float PI = 3.14159265f;
struct Surf { V p, ng, n, rgb, emit; float rough, metal, f0, t; int cell, tri; };

template<bool ANY, int SEE = 0> D bool cast(const World &w, const Placed &pose, V o, V d, float tmax, Hit &h, const Bodies &skip_in = {}, float tmin = 0, V *see = nullptr) {
    h.t = tmax; h.tri = -1;
    const int extra = pose.ex ? pose.ex->kind : 0;
    Bodies skip = skip_in;
    if (extra) for (int k = 0; k < MAX_BODY/32; k++) skip.w[k] |= pose.ex->shapes.w[k];
    if constexpr (SEE == 2) {
        bool hit = false;
        for (int k = 0; k < w.nb; k += 32) for (unsigned left = w.clear.w[k/32]&~skip.w[k/32]; left; left &= left-1) {
            const int b = k+__ffs(left)-1;
            const Glass &m = w.glass[b];
            V c = (b ? pose[b]*m.c : m.c)-o;
            float s = dot(c, d);
            if (s < -m.r || s-m.r > tmax || !(len2(c)-s*s <= m.r*m.r)) continue;
            if (b ? trace<ANY, 2>(w, m.root, inv(pose[b], o), irot(pose[b].q, d), tmin, tmax, h, b) : trace<ANY, 2>(w, m.root, o, d, tmin, tmax, h, 0)) { hit = true; if (ANY) return true; }
        }
        if (extra == 2 && trace_liquid(w, *pose.ex->liquid, pose.env, o, d, tmin, tmax, h, see, skip_in, ANY, 2)) return true;
        return hit;
    }
    bool hit = trace<ANY, SEE>(w, w.body[0].root, o, d, tmin, tmax, h, 0, see);
    if (ANY && hit) return true;
    for (int b = 1; b < w.nb; b++) if (!skip.has(b)) {
        const BodyMesh &m = w.body[b];
        if (b == w.dbody || (w.dsecond && b == w.dbody+1)) {
            const int first = w.dnode0+pose.env*w.dnodes+(b == w.dbody ? 0 : w.dsecond);
            if (trace<ANY, SEE>(w, first, o, d, tmin, tmax, h, b, see)) { hit = true; if (ANY) return true; }
            continue;
        }
        V c = pose[b]*m.c-o;
        float s = dot(c, d);
        if (s < -m.r || s-m.r > tmax || !(len2(c)-s*s <= m.r*m.r)) continue;   // also if its place is not a number
        if (trace<ANY, SEE>(w, m.root, inv(pose[b], o), irot(pose[b].q, d), tmin, tmax, h, b, see)) { hit = true; if (ANY) return true; }
    }
    if (extra == 1 && trace_loose(w, *pose.ex->loose, pose.env, o, d, tmin, tmax, h, see, ANY, SEE)) return true;
    if (extra == 2 && trace_liquid(w, *pose.ex->liquid, pose.env, o, d, tmin, tmax, h, see, skip_in, ANY, SEE)) return true;
    return hit;
}
D Surf surface(const World &w, const Placed &pose, V o, V d, const Hit &h, float pixel) {
    const Tri &t = w.tri[h.tri];
    const int copy = w.dbody && h.tri >= w.dtri0 ? h.tri-w.dtri0 : -1;            // corner of a bent cable triangle
    const Shade &s = w.shade[copy < 0 ? h.tri : w.dsrc+copy%w.dtris];
    const V *corner = copy < 0 ? s.n : w.dnrm+3*size_t(copy);
    const Material &m = w.mat[paint(t)];
    Surf r;
    float a = 1-h.u-h.v;
    r.t = h.t; r.p = o+d*h.t; r.tri = h.tri;
    r.ng = unit(cross(t.e1, t.e2));
    r.n = unit(corner[0]*a+corner[1]*h.u+corner[2]*h.v);
    if (h.body) { r.ng = rot(pose[h.body].q, r.ng); r.n = rot(pose[h.body].q, r.n); }
    float c = dot(r.n, d);
    if (c > -.02f) r.n = unit(r.n-(c+.02f)*d);          // keep the shading normal towards the viewer
    r.f0 = m.f0; r.rough = m.rough; r.metal = m.metal; r.emit = m.emit; r.rgb = m.rgb;
    if (m.tex >= 0) {
        float2 q = make_float2(s.uv[0].x*a+s.uv[1].x*h.u+s.uv[2].x*h.v, s.uv[0].y*a+s.uv[1].y*h.u+s.uv[2].y*h.v);
        float foot = h.t*pixel/sqrtf(fmaxf(.05f, fabsf(dot(r.ng, d))));
        float4 x = tex2DLod<float4>(w.tex[m.tex], q.x, q.y, fmaxf(0, s.lod+log2f(foot)));
        r.rgb = (copy >= 0 && m.metal < 0 ? v3(1) : r.rgb)*v3(x.x, x.y, x.z);
    }
    int i = min(s.res-1, int(h.u*s.res)), j = min(s.res-1-i, int(h.v*s.res));
    r.cell = s.cache+j*s.res+i;
    return r;
}
// Looks through the first clear thing on the ray if it is full: the ray that leaves it, and what that meets, or what is in it. The way to there comes on top of `way`.
D void behind(const World &w, const Placed &pose, V &o, V &d, bool &seen, Hit &h, float from, float &way) {
    Hit c;
    if (pose.ex && pose.ex->kind == 2) {
        for (int k = 0; k < 4; k++) {                        // through the thin glass before it
            if (!cast<false, 2>(w, pose, o, d, seen ? h.t : 1e30f, c, {}, from)) return;
            if (full(w.mat[paint(w.tri[c.tri])])) break;
            from = c.t+1e-5f;
        }
        if (!full(w.mat[paint(w.tri[c.tri])])) return;
    } else {
        if (!cast<false, 2>(w, pose, o, d, seen ? h.t : 1e30f, c, {}, from) || !full(w.mat[paint(w.tri[c.tri])])) return;
    }
    Surf s = surface(w, pose, o, d, c, 0);
    if (dot(s.ng, d) > 0) return;                        // the eye is in it
    constexpr float N = 1.37f;                           // between water and glass
    auto turn = [](V d, V n, float e, V &out) { float c = -dot(d, n), k = 1-e*e*(1-c*c); if (k < 0) return false; out = unit(d*e+n*(e*c-sqrtf(k))); return true; };
    V p = s.p, q;
    turn(d, s.n, 1/N, q);
    float far = c.t;
    Bodies others;
    for (unsigned &x : others.w) x = ~0u;
    others.w[c.body>>5] &= ~(1u<<(c.body&31));
    for (int i = 0; i < 3; i++) {
        Hit e, z;
        if (!cast<false, 2>(w, pose, p, q, 1e30f, e, others, 1e-4f)) return;           // not closed there
        if (cast<false, 1>(w, pose, p, q, e.t, z, {}, 1e-5f)) { o = p; d = q; h = z; way = far; seen = true; return; }
        V x = p+q*e.t, out;
        Surf a = surface(w, pose, p+q*(2*e.t), -q, e, 0);
        far += e.t;
        if (turn(q, -a.n, N, out) || i == 2) {
            if (i == 2) out = q;
            o = x; d = out; way = far;
            seen = cast<false, 1>(w, pose, o, d, 1e30f, h, {}, 1e-5f);
            return;
        }
        p = x; q = unit(q-a.n*(2*dot(q, a.n)));          // total reflection
    }
}
// What clear walls leave of the light between two points, if nothing else is in the way.
D V through(const World &w, const Placed &pose, V o, V d, float far, const Bodies &skip = {}) {
    V left = v3(1);
    float from = 0;
    for (int k = 0; k < 8; k++) {
        Hit h;
        if (!cast<false, 2>(w, pose, o, d, far, h, skip, from)) break;
        const Tri &t = w.tri[h.tri];
        V n = unit(cross(t.e1, t.e2));
        left = left*wall(w.mat[paint(t)], fabsf(dot(h.body ? rot(pose[h.body].q, n) : n, d)));
        from = h.t+1e-5f;
    }
    return left;
}
D V cosine(V n, float a, float b) {
    V s, t; basis(n, s, t);
    float r = sqrtf(a), p = 2*PI*b;
    return unit(s*(r*cosf(p))+t*(r*sinf(p))+n*sqrtf(fmaxf(1e-4f, 1-a)));
}
D float frac(float x) { return x-floorf(x); }
D float2 r2(int i, float2 shift) { return make_float2(frac(shift.x+i*.7548776662f), frac(shift.y+i*.5698402909f)); }
D float2 hash(unsigned x) {
    x = (x^61)^(x>>16); x *= 9; x ^= x>>4; x *= 0x27d4eb2du; x ^= x>>15;
    unsigned y = x*1664525u+1013904223u; y ^= y>>16;
    return make_float2((x>>8)*(1/16777216.f), (y>>8)*(1/16777216.f));
}
D float ggx(float nh, float a2) { float d = nh*nh*(a2-1)+1; return a2/(PI*d*d); }
D float smith(float nx, float a2) { return 2*nx/(nx+sqrtf(a2+(1-a2)*nx*nx)); }
D V fresnel(V f0, float c) { float k = 1-c; k = k*k*k*k*k; return f0+(v3(1)-f0)*k; }
D V visible_normal(V v, float a, float2 u) {             // Heitz 2018, v and the result in the tangent frame
    V h = unit(v3(a*v.x, a*v.y, v.z));
    float l = h.x*h.x+h.y*h.y;
    V s = l > 1e-9f ? v3(-h.y, h.x, 0)/sqrtf(l) : v3(1, 0, 0), t = cross(h, s);
    float r = sqrtf(u.x), p = 2*PI*u.y, x = r*cosf(p), y = r*sinf(p), k = .5f*(1+h.z);
    y = (1-k)*sqrtf(fmaxf(0, 1-x*x))+k*y;
    V n = s*x+t*y+h*sqrtf(fmaxf(0, 1-x*x-y*y));
    return unit(v3(a*n.x, a*n.y, fmaxf(1e-6f, n.z)));
}
struct LightSample { V d; float dist, pdf; };
D LightSample sample(const Light &l, V p, float2 u, float size = 1) {          // size: of the lamp that casts the shadows; it gives the same light
    V x = v3(l.cx+(2*u.x-1)*(l.hx*size), l.cy+(2*u.y-1)*(l.hy*size), l.z)-p;           // size 1: the same bits as without it
    float r = len(x);
    V d = x/r;
    return {d, r, r*r/(fmaxf(1e-4f, d.z)*4*l.hx*l.hy)};
}

// One irradiance estimate, used both for a cache cell and along a gather ray.
template<bool CLEAR> D V lamps(const World &w, const Placed &pose, V p, V n, float2 h, int count, const Bodies &skip) {
    V e = v3(0);
    for (int l = 0; l < w.nlight; l++) for (int q = 0; q < count; q++) {
        LightSample x = sample(w.light[l], p, r2(q, h));
        float nl = dot(n, x.d);
        Hit g;
        if (nl > 0 && x.d.z > 0 && !cast<true, CLEAR>(w, pose, p, x.d, x.dist-.002f, g, skip)) {
            V add = w.light[l].emit*(nl/(x.pdf*count));
            if constexpr (CLEAR) add = add*through(w, pose, p, x.d, x.dist-.002f, skip);
            e += add;
        }
    }
    return e;
}
template<bool CLEAR> D bool bounce(const World &w, const Placed &pose, V p, V n, float2 u, const Bodies &skip, Surf &s) {
    V d = cosine(n, u.x, u.y);
    Hit hit;
    if (!cast<false, CLEAR>(w, pose, p, d, 1e30f, hit, skip)) return false;
    s = surface(w, pose, p, d, hit, .02f);
    return maxc(s.emit) <= 5 && dot(s.ng, d) <= 0;
}

template<bool CLEAR>
__global__ void bake_kernel(const World w, const Pose *poses, const int *owner, const float4 *old, float4 *out, int rays, int first, const Bodies moving) {
    const Placed pose{poses, 0, nullptr, nullptr};
    int c = first+blockIdx.x*blockDim.x+threadIdx.x;
    if (c >= w.ncell) return;
    int f = owner[c];
    const Tri &t = w.tri[f];
    const Shade &s = w.shade[f];
    int k = c-s.cache, i = k%s.res, j = k/s.res;
    if (i+j >= s.res) { out[c] = make_float4(0, 0, 0, 0); return; }
    float u = (i+.5f)/s.res, v = (j+.5f)/s.res;
    if (s.res == 1) u = v = 1/3.f;
    u += (1/3.f-u)*.03f; v += (1/3.f-v)*.03f;
    int body = t.feature;
    V n = unit(cross(t.e1, t.e2)), p = t.a+t.e1*u+t.e2*v;
    if (body) { n = rot(pose[body].q, n); p = pose[body]*p; }
    p += n*1e-4f;
    // A movable object lights and shades itself, but leaves no baked shadow on the static scene.
    const Bodies skip = body ? Bodies{} : moving;
    float2 h = hash(c);
    V e = lamps<CLEAR>(w, pose, p, n, h, 16, skip);
    V sum = v3(0);
    for (int q = 0; q < rays; q++) {
        Surf r;
        if (!bounce<CLEAR>(w, pose, p, n, r2(q, h), skip, r)) continue;
        float4 x = old[r.cell];
        sum += r.emit*PI+r.rgb*v3(x.x, x.y, x.z);
    }
    e += sum/float(rays);
    out[c] = make_float4(e.x, e.y, e.z, 0);
}

}

int bake(Sim &s, const Pose *pose, int rays, int bounces) {
    World &w = s.w;
    CHECK(bend_cables(s));
    int *owner; float4 *next;
    CHECK(cudaMalloc(&owner, sizeof(int)*w.ncell)); CHECK(cudaMalloc(&next, sizeof(float4)*w.ncell));
    CHECK(cudaMemcpy(owner, s.owner.data(), sizeof(int)*w.ncell, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(w.cache, 0, sizeof(float4)*w.ncell));
    for (int b = 0; b < bounces; b++) {
        constexpr int CHUNK = 1<<16;                      // short launches keep the desktop responsive
        for (int c = 0; c < w.ncell; c += CHUNK) {
            (w.clear.any() ? bake_kernel<true> : bake_kernel<false>)<<<(min(CHUNK, w.ncell-c)+127)/128, 128>>>(w, pose, owner, w.cache, next, rays, c, s.moving);
            CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            if (stopping()) return 0;
        }
        std::swap(w.cache, next);
    }
    cudaFree(owner); cudaFree(next);
    return cudaGetLastError();
}

// PICTURES: nothing below changes the baked light, so the files of baked light stay good when it is changed (build.sh)
namespace {
D Placed placed(const World &w, const Pose *poses, int env, const RenderExtra &ex) {
    return {poses+size_t(env)*w.nb, env, ex.grain ? ex.grain+size_t(env)*ex.grain_n : nullptr, &ex};
}
struct Buffers { float4 *pos, *nrm, *rgb, *a[3], *b[3], *left, *more; int *count; };       // left, more: only with clear things, what they leave of the light behind them and what they add. more[i].w: the i-th of the `count` samples that see one

D void put(float4 &to, V v) { to.x = v.x; to.y = v.y; to.z = v.z; }     // w stays: it belongs to another sample
// Heitz 2019 Z-sampler (Morton-indexed Owen-scrambled 2D Sobol): every aligned 2^m x 2^m block
// forms a (0, 2m, 2)-net with zero tiling repetition and no image-index dependence.
D unsigned owen(unsigned x, unsigned seed) {
    x = __brev(x);
    x += seed;
    x ^= x*0x6c50b47cu;
    x ^= x*0xb82f1e52u;
    x ^= x*0xc7afe638u;
    x ^= x*0x8d22f6e6u;
    return __brev(x);
}
D unsigned sobol_y(unsigned n) {
    unsigned y = 0, v = 0x80000000u;
    for (; n; n >>= 1, v ^= v>>1) if (n & 1) y ^= v;
    return y;
}
D unsigned morton(unsigned x, unsigned y) {
    x = (x|(x<<8)) & 0x00ff00ffu; x = (x|(x<<4)) & 0x0f0f0f0fu;
    x = (x|(x<<2)) & 0x33333333u; x = (x|(x<<1)) & 0x55555555u;
    y = (y|(y<<8)) & 0x00ff00ffu; y = (y|(y<<4)) & 0x0f0f0f0fu;
    y = (y|(y<<2)) & 0x33333333u; y = (y|(y<<1)) & 0x55555555u;
    return x|(y<<1);
}
D float2 strat(int x, int y, int k, int stride, unsigned salt) {
    unsigned n = owen(morton(unsigned(x)&4095u, unsigned(y)&4095u)*unsigned(stride)+unsigned(k), salt);
    unsigned sx = owen(__brev(n), salt^0x27d4eb2du);
    unsigned sy = owen(sobol_y(n), salt^0x85ebca6bu);
    return make_float2(sx*(1.f/4294967296.f), sy*(1.f/4294967296.f));
}

// With more samples we can afford a longer gather before consulting the
// irradiance cache. As in the bake, sample lamps separately at every bounce.
template<bool CLEAR> D V outgoing(const World &w, const Placed &pose, V o, V d, const Hit &hit, bool &tube,
                                  int x=0, int y=0, int j=0, int count=1, unsigned salt=0) {
    Surf s = surface(w, pose, o, d, hit, .02f);
    tube = maxc(s.emit) > 5;
    if (dot(s.ng, d) > 0 && !(CLEAR && w.clear.has(hit.body))) return v3(0);
    V sum = s.emit, weight = s.rgb;
    if (count > 1 && tube) return sum;
    for (int budget = count; budget > 1; budget /= 4) {
        V p = s.p+s.ng*1e-4f;
        sum += weight*lamps<CLEAR>(w, pose, p, s.ng, strat(x, y, j, count, salt++), 1, {})*(1/PI);
        if (!bounce<CLEAR>(w, pose, p, s.ng, strat(x, y, j, count, salt++), {}, s)) return sum;
        sum += weight*s.emit;
        weight = weight*s.rgb;
    }
    float4 e = w.cache[s.cell];
    return sum+weight*(v3(e.x, e.y, e.z)*w.glow)*(1/PI);
}
// Both the opaque and the clear pass must start on the same ray.
D bool camera_ray(const Camera &c, const Placed &pose, int x, int y, int ss, int j, V &o, V &d) {
    float2 u = j < 0 ? make_float2(.5f, .5f) : strat(x, y, j, c.samples, 0x6a09e667u);
    float px = ((x+u.x)/ss-c.cx)/c.fx, py = ((y+u.y)/ss-c.cy)/c.fy;
    d = v3(px, py, 1);
    bool dark = false;
    if (c.fish) {
        float r = sqrtf(px*px+py*py);
        dark = c.circle > 0 && r*c.fx > c.circle;
        d = r < 1e-7f ? v3(0, 0, 1) : v3(px*sinf(r)/r, py*sinf(r)/r, cosf(r));
    }
    Pose view = c.body > 0 ? pose[c.body]*c.pose : c.pose;
    o = view.p; d = rot(view.q, unit(d));
    return !dark;
}
#include "render_lighting.h"
#include "render_shading.h"
#include "render_filter.h"
}

namespace {
// Which body the middle of each pixel shows, and how far along the ray: labels for training data, no light needed.
__global__ void ids_kernel(const World w, const Pose *poses, const Camera *cams, int W, int H, float2 *out, const RenderExtra ex) {
    int x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y, im = blockIdx.z;
    if (x >= W || y >= H) return;
    const Camera &c = cams[im];
    const Placed pose = placed(w, poses, c.env, ex);
    Pose view = c.body > 0 ? pose[c.body]*c.pose : c.pose;
    V d = v3((x+.5f-c.cx)/c.fx, (y+.5f-c.cy)/c.fy, 1);
    Hit h;
    bool hit = cast<false>(w, pose, view.p, rot(view.q, unit(d)), 1e30f, h, {}, c.body > 0 ? .01f : 0);
    out[(size_t(im)*H+y)*W+x] = hit ? make_float2(h.body, h.t) : make_float2(-1, 0);
}
}

int ids(Sim &s, const Pose *poses, const Camera *cams, int n, int W, int H, float2 *out) {
    CHECK(bend_cables(s));
    World w = s.w; RenderExtra ex{};
    if (s.loose) CHECK(arrange_loose(s, ex));
    else if (s.liquid) CHECK(arrange_liquid(s, ex, w));
    Camera *c; float2 *o; size_t bytes = sizeof(float2)*n*W*H;
    CHECK(cudaMalloc(&c, sizeof(Camera)*n)); CHECK(cudaMalloc(&o, bytes));
    CHECK(cudaMemcpy(c, cams, sizeof(Camera)*n, cudaMemcpyHostToDevice));
    ids_kernel<<<dim3((W+7)/8, (H+7)/8, n), dim3(8, 8)>>>(w, poses, c, W, H, o, ex);
    CHECK(cudaMemcpy(out, o, bytes, cudaMemcpyDeviceToHost));
    cudaFree(c); cudaFree(o);
    return cudaGetLastError();
}

// Working memory for pictures. It belongs to the process, not to a sim: whoever draws borrows one. The card draws one picture after the other anyway, so two are enough: one is drawn, the next one gets ready.
constexpr int FILMS = 2;
constexpr size_t FILM_BYTES = size_t(320)<<20;         // larger batches run in several passes
namespace {
struct Film {
    float4 *film = nullptr; size_t bytes = 0;
    Camera *cams = nullptr; int ncam = 0;
    uint8_t *image = nullptr; size_t image_bytes = 0;
    bool lent = false;
};
template<class T, class N> int room(T *&p, N &have, size_t want) {
    if (size_t(have) >= want) return 0;
    cudaFree(p); p = nullptr; have = 0;
    CHECK(cudaMalloc(&p, sizeof(T)*want));
    have = N(want);
    return 0;
}
Film films[FILMS];
std::mutex film_lock;
std::condition_variable film_back;
struct Lent {
    Film *f = nullptr;
    Lent() {
        std::unique_lock<std::mutex> l(film_lock);
        film_back.wait(l, [&] { for (Film &x : films) if (!x.lent) { f = &x; return true; } return false; });     // the first one free: with one picture at a time only one is ever made
        f->lent = true;
    }
    ~Lent() {
        cudaStreamSynchronize(cudaStreamPerThread);
        { std::lock_guard<std::mutex> l(film_lock); f->lent = false; }
        film_back.notify_one();
    }
};
}
void free_films() {                                      // when the last sim of the process closes
    Lent all[FILMS];
    for (Lent &l : all) {
        cudaFree(l.f->film); cudaFree(l.f->cams); cudaFree(l.f->image);
        l.f->film = nullptr; l.f->cams = nullptr; l.f->image = nullptr; l.f->bytes = l.f->image_bytes = 0; l.f->ncam = 0;
    }
}
int render(Sim &s, const Pose *poses, const Camera *cams, int n, int width, int height, int ss, int gather, uint8_t *out) {
    const int layers = s.w.clear.any() ? 11 : 9;               // of the film
    int W = width*ss, H = height*ss, chunk = max(1, min(n, int(FILM_BYTES/(size_t(W)*H*16*layers))));
    size_t px = size_t(W)*H*chunk, each = size_t(width)*height*3;
    CHECK(bend_cables(s));
    World w = s.w; RenderExtra ex{};
    if (s.loose) CHECK(arrange_loose(s, ex));
    else if (s.liquid) CHECK(arrange_liquid(s, ex, w));
    Lent lent;
    Film &m = *lent.f;
    CHECK(room(m.film, m.bytes, px*11+1));       // as for clear things in any case, so that it is not given back while other sims compute
    CHECK(room(m.cams, m.ncam, chunk)); CHECK(room(m.image, m.image_bytes, each*n));
    Buffers g{}; float4 *f = m.film;
    for (float4 **q : {&g.pos, &g.nrm, &g.rgb, &g.a[0], &g.a[1], &g.a[2], &g.b[0], &g.b[1], &g.b[2]}) { *q = f; f += px; }
    if (s.w.clear.any()) { g.left = f; g.more = f+px; g.count = (int *)(f+2*px); }
    dim3 block(8, 8);
    for (int i = 0; i < n; i += chunk) {
        int k = min(chunk, n-i);
        CHECK(cudaMemcpy(m.cams, cams+i, sizeof(Camera)*k, cudaMemcpyHostToDevice));
        dim3 grid((W+7)/8, (H+7)/8, k);
        dim3 small((width+7)/8, (height+7)/8, k);
        const int samples = cams[i].samples;
        for (int pass = 0; pass < samples; pass++) {
            if (s.w.clear.any()) CHECK(cudaMemset(g.count, 0, sizeof(int)));
            if (samples == 1)
                (s.w.full.any() ? shade_kernel<2> : s.w.clear.any() ? shade_kernel<1> : shade_kernel<0>)<<<grid, block>>>(w, poses, m.cams, g, W, H, ss, gather, ex, 0);
            else (s.w.full.any() ? shade_kernel<2,true> : s.w.clear.any() ? shade_kernel<1,true> : shade_kernel<0,true>)<<<grid, block>>>(w, poses, m.cams, g, W, H, ss, gather, ex, pass);
            if (s.w.clear.any()) clear_kernel<<<int((size_t(W)*H*k+63)/64), 64>>>(w, poses, m.cams, g, W, H, ss, ex, samples == 1 ? -1 : pass);     // over the list; not told its length, as asking for it would wait for the GPU
            const int passes = samples > 1 ? 0 : max(W, H) > 1024 ? 5 : 4;
            for (int j = 0; j < passes; j++) {
                int mask = j < 4 ? 7 : 5;
                filter_kernel<<<grid, block>>>(g, W, H, 1<<j, mask);
                for (int q = 0; q < 3; q++) if (mask>>q & 1) std::swap(g.a[q], g.b[q]);
            }
            (s.w.clear.any() ? average_kernel<true> : average_kernel<false>)<<<small, block>>>(g, W, H, ss, s.w.exposure, pass, samples);
        }
        lens_kernel<<<small, block>>>(g, m.cams, s.w.lens, width, height, m.image+each*i);
    }
    CHECK(cudaGetLastError());
    return cudaMemcpy(out, m.image, each*n, cudaMemcpyDeviceToHost);
}
