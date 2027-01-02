// C interface used by engine.py.
#include <csignal>
#include "sim.h"
#include "cable.h"
#include "build.h"
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>

namespace {
template<class T> int upload(T *&dst, const std::vector<T> &src) {
    if (src.empty()) { dst = nullptr; return 0; }
    CHECK(cudaMalloc(&dst, sizeof(T)*src.size()));
    return cudaMemcpy(dst, src.data(), sizeof(T)*src.size(), cudaMemcpyHostToDevice);
}
float linear(uint8_t x) { float s = x/255.f; return s <= .04045f ? s/12.92f : powf((s+.055f)/1.055f, 2.4f); }
uint8_t encode(float x) { x = x <= .0031308f ? 12.92f*x : 1.055f*powf(x, 1/2.4f)-.055f; return uint8_t(clamp(x, 0, 1)*255+.5f); }
// The same, averaged as stored: quicker, a little darker where pixels differ much.
int quick(cudaMipmappedArray_t mip, const uint8_t *rgb, int w, int h, int levels) {
    std::vector<uchar4> level(size_t(w)*h);
    for (size_t i = 0; i < level.size(); i++) level[i] = make_uchar4(rgb[3*i], rgb[3*i+1], rgb[3*i+2], 255);
    for (int k = 0; k < levels; k++) {
        cudaArray_t a;
        CHECK(cudaGetMipmappedArrayLevel(&a, mip, k));
        CHECK(cudaMemcpy2DToArray(a, 0, 0, level.data(), size_t(w)*4, size_t(w)*4, h, cudaMemcpyHostToDevice));
        int nw = max(1, w/2), nh = max(1, h/2);
        std::vector<uchar4> next(size_t(nw)*nh);
        for (int y = 0; y < nh; y++) for (int x = 0; x < nw; x++) {
            const uchar4 *p = &level[size_t(min(2*y, h-1))*w], *q = &level[size_t(min(2*y+1, h-1))*w];
            int i = min(2*x, w-1), j = min(2*x+1, w-1);
            next[size_t(y)*nw+x] = make_uchar4((p[i].x+p[j].x+q[i].x+q[j].x+2)/4, (p[i].y+p[j].y+q[i].y+q[j].y+2)/4, (p[i].z+p[j].z+q[i].z+q[j].z+2)/4, 255);
        }
        level.swap(next); w = nw; h = nh;
    }
    return 0;
}
int fill(cudaMipmappedArray_t mip, const uint8_t *rgb, int w, int h, int levels) {
    static float table[256];
    for (int i = 0; i < 256; i++) table[i] = linear(uint8_t(i));
    std::vector<V> level(size_t(w)*h);
    for (size_t i = 0; i < level.size(); i++) level[i] = v3(table[rgb[3*i]], table[rgb[3*i+1]], table[rgb[3*i+2]]);
    for (int k = 0; k < levels; k++) {
        std::vector<uchar4> out(level.size());
        for (size_t i = 0; i < out.size(); i++) out[i] = make_uchar4(encode(level[i].x), encode(level[i].y), encode(level[i].z), 255);
        cudaArray_t a;
        CHECK(cudaGetMipmappedArrayLevel(&a, mip, k));
        CHECK(cudaMemcpy2DToArray(a, 0, 0, out.data(), size_t(w)*4, size_t(w)*4, h, cudaMemcpyHostToDevice));
        int nw = max(1, w/2), nh = max(1, h/2);
        std::vector<V> next(size_t(nw)*nh);
        for (int y = 0; y < nh; y++) for (int x = 0; x < nw; x++) {
            int x0 = min(2*x, w-1), x1 = min(2*x+1, w-1), y0 = min(2*y, h-1), y1 = min(2*y+1, h-1);
            next[size_t(y)*nw+x] = (level[size_t(y0)*w+x0]+level[size_t(y0)*w+x1]+level[size_t(y1)*w+x0]+level[size_t(y1)*w+x1])*.25f;
        }
        level.swap(next); w = nw; h = nh;
    }
    return 0;
}
using Key = std::array<uint64_t, 3>;
Key name(const uint8_t *rgb, int w, int h) {
    uint64_t a = 0x9e3779b97f4a7c15ull, b = 0xc2b2ae3d27d4eb4full, x;
    const size_t n = size_t(w)*h*3;
    for (size_t i = 0; i < n; i += 8) {
        x = 0; memcpy(&x, rgb+i, std::min<size_t>(8, n-i));
        a = (a^x)*0x100000001b3ull; a ^= a>>29;
        b = (b+x)*0x9fb21c651e98df25ull; b ^= b>>32;
    }
    return {a, b, uint64_t(w)<<32|uint32_t(h)};
}
}
struct Texture {
    cudaMipmappedArray_t array = nullptr; cudaTextureObject_t object = 0; int levels = 1;
    ~Texture() { if (object) cudaDestroyTextureObject(object); if (array) cudaFreeMipmappedArray(array); }
};
namespace {
std::mutex shelf_lock;
std::map<Key, std::weak_ptr<Texture>> shelf;             // every texture that is as it was loaded
int blank(Texture &t, int w, int h) {
    while (max(w, h)>>t.levels) t.levels++;
    auto format = cudaCreateChannelDesc<uchar4>();
    CHECK(cudaMallocMipmappedArray(&t.array, &format, make_cudaExtent(w, h, 0), t.levels));
    cudaResourceDesc res{};
    res.resType = cudaResourceTypeMipmappedArray;
    res.res.mipmap.mipmap = t.array;
    cudaTextureDesc d{};
    d.addressMode[0] = d.addressMode[1] = cudaAddressModeWrap;
    d.filterMode = cudaFilterModeLinear; d.mipmapFilterMode = cudaFilterModeLinear;
    d.readMode = cudaReadModeNormalizedFloat; d.normalizedCoords = 1; d.sRGB = 1;
    d.maxMipmapLevelClamp = float(t.levels-1);
    return cudaCreateTextureObject(&t.object, &res, &d, nullptr);
}
int texture(Sim &s, const uint8_t *rgb, int w, int h) {
    const Key key = name(rgb, w, h);
    auto find = [&] { auto it = shelf.find(key); return it == shelf.end() ? nullptr : it->second.lock(); };
    std::shared_ptr<Texture> t;
    { std::lock_guard<std::mutex> l(shelf_lock); t = find(); }
    if (!t) {
        auto own = std::make_shared<Texture>();
        CHECK(blank(*own, w, h));
        CHECK(fill(own->array, rgb, w, h, own->levels));
        CHECK(cudaStreamSynchronize(cudaStreamPerThread));    // small levels may still be on their way, and other threads take it from here
        std::lock_guard<std::mutex> l(shelf_lock);
        t = find();                                      // another sim may have been faster
        if (!t) shelf[key] = t = own;
    }
    s.textures.push_back(t);
    return 0;
}
std::atomic<int> sims{0};
thread_local char message[512];
// A process that dies while the GPU works for it takes down everybody who shares the GPU: `kill` waits for the end of the running work.
std::atomic<int> busy{0};                                // several threads work at once
volatile sig_atomic_t stop = 0;
void leave(int sig) { stop = sig; if (!busy) { signal(sig, SIG_DFL); raise(sig); } }
}

int fail(int rc) { if (rc) snprintf(message, sizeof message, "CUDA: %s", cudaGetErrorString(cudaError_t(rc))); return rc; }
bool stopping() { return stop; }
Work::Work() {
    static const bool once = [] { for (int s : {SIGTERM, SIGHUP}) { auto was = signal(s, leave); if (was != SIG_DFL) signal(s, was); } return true; }();
    (void)once; busy++;
}
Work::~Work() { cudaStreamSynchronize(cudaStreamPerThread); if (!--busy && stop) { signal(stop, SIG_DFL); raise(stop); } }

extern "C" {
const char *mesh_error() { return message; }
void mesh_destroy(Sim *s);

// materials: rgb, rough, metal, emit rgb, texture, reflectance. lights: cx, cy, z, hx, hy, rgb. texdim: width, height.
Sim *mesh_create(int nt, const float *pos, const float *nrm, const float *uv, const int *mat, const int *body, const int *index, int nv,
                 int nb, int nmat, const float *materials, int nlight, const float *lights, int ntex, const uint8_t *const *texels,
                 const int *texdim, float exposure, const Bodies *moving, int batch, int cable, int sheets) {
    Work work;
    message[0] = 0;
    if (nb > MAX_BODY || nlight > 8 || batch < 1) { snprintf(message, sizeof message, "Too many bodies or lights"); return nullptr; }
    Sim *s = new Sim;
    sims++;
    try {
        std::vector<Material> m(nmat);
        for (int i = 0; i < nmat; i++) {
            const float *f = materials+10*i;
            m[i] = {v3(f[0], f[1], f[2]), f[3], f[4], v3(f[5], f[6], f[7]), int(f[8]), f[9]};
        }
        HostWorld h = build_world(nt, pos, nrm, uv, mat, body, index, nv, nb, m.data(), texdim);
        for (auto &t : h.tri) t.feature = body[t.id];      // body number of a triangle
        s->owner.resize(h.ncell);
        for (int f = 0; f < nt; f++) for (int k = 0; k < h.shade[f].res*h.shade[f].res; k++) s->owner[h.shade[f].cache+k] = f;
        World &w = s->w;
        for (const Tri &t : h.tri) if (m[t.mat].metal < 0) { w.clear.add(t.feature); if (m[t.mat].metal < -1) w.full.add(t.feature); }
        std::vector<Node> cnode; std::vector<Tri> ctri; std::vector<Glass> glass;
        if (w.clear.any()) build_glass(h.tri, m.data(), nb, cnode, ctri, glass);
        for (std::vector<Tri> *q : {&h.tri, &ctri}) for (Tri &t : *q) if (m[t.mat].metal < 0) t.mat |= GLASS;
        w.nb = nb; w.ntri = nt; w.nlight = nlight; w.ncell = h.ncell; w.exposure = exposure; w.glow = v3(1);
        for (int i = 0; i < nlight; i++) {
            const float *f = lights+8*i;
            w.light[i] = {f[0], f[1], f[2], f[3], f[4], v3(f[5], f[6], f[7])};
        }
        s->batch = batch; s->moving = *moving;
        std::vector<Skin> skin;
        std::vector<int> order;
        if (cable) {                                     // room for one bent copy per environment
            const BodyMesh &m = h.body[cable];
            int t0 = int(h.tri.size()), t1 = 0;
            for (int f = 0; f < nt; f++) if (h.tri[f].feature == cable) { t0 = min(t0, f); t1 = max(t1, f+1); }
            if (sheets) {
                // compile_scene appends all cords as one body, then Soft
                // appends all sheets and solids. The two BVHs are adjacent.
                if (sheets != cable+1 || sheets != nb-1 || t1 >= nt || h.tri[t1].feature != sheets)
                    throw std::runtime_error("expected cable and sheet triangles at end");
                s->cable_faces = t1-t0;
                w.dsecond = h.body[sheets].root-m.root;
                t1 = nt;
            }
            std::vector<std::vector<int>> depth;
            auto walk = [&](auto &self, int n, size_t d) -> void {
                if (depth.size() <= d) depth.emplace_back();
                depth[d].push_back(n-m.root);
                for (int i = 0; i < 4; i++) if (!h.node[n].count[i]) self(self, h.node[n].child[i], d+1);
            };
            walk(walk, m.root, 0);
            if (sheets) walk(walk, h.body[sheets].root, 0);
            s->levels = {0};
            for (size_t d = depth.size(); d--;) { order.insert(order.end(), depth[d].begin(), depth[d].end()); s->levels.push_back(int(order.size())); }
            w.dbody = cable; w.dsrc = t0; w.dtris = t1-t0; w.dtri0 = nt; w.dnsrc = m.root; w.dnodes = int(order.size()); w.dnode0 = int(h.node.size());
            order.insert(order.end(), s->levels.begin(), s->levels.end());
            for (int f = t0; f < (sheets ? t0+s->cable_faces : t1); f++) {
                Skin k{};
                const float *p = pos+9*h.tri[f].id;
                for (int j = 0; j < 3; j++) { k.s[j] = p[3*j]/SKIN_PITCH; k.o[j] = make_float2(p[3*j+1], p[3*j+2]); k.n[j] = h.shade[f].n[j]; }
                skin.push_back(k);
            }
            h.tri.resize(nt+size_t(w.dtris)*batch); h.node.resize(w.dnode0+size_t(w.dnodes)*batch);
        }
        int rc = 0;
        for (int i = 0; i < ntex && !rc; i++) rc = texture(*s, texels[i], texdim[2*i], texdim[2*i+1]);
        rc = rc ? rc : upload(w.node, h.node); rc = rc ? rc : upload(w.tri, h.tri); rc = rc ? rc : upload(w.shade, h.shade);
        rc = rc ? rc : upload(w.cnode, cnode); rc = rc ? rc : upload(w.ctri, ctri); rc = rc ? rc : upload(w.glass, glass);
        std::vector<cudaTextureObject_t> objects;
        for (auto &t : s->textures) objects.push_back(t->object);
        rc = rc ? rc : upload(w.mat, m); rc = rc ? rc : upload(w.tex, objects); rc = rc ? rc : upload(w.feat, h.feat);
        rc = rc ? rc : upload(w.vert, h.vert); rc = rc ? rc : upload(w.edge, h.edge); rc = rc ? rc : upload(w.vlist, h.vlist); rc = rc ? rc : upload(w.way, h.way);
        rc = rc ? rc : upload(w.elist, h.elist); rc = rc ? rc : upload(w.cluster, h.cluster); rc = rc ? rc : upload(w.body, h.body);
        rc = rc ? rc : cudaMalloc(&w.cache, sizeof(float4)*w.ncell);
        rc = rc ? rc : cudaMemset(w.cache, 0, sizeof(float4)*w.ncell);    // no indirect light until the first bake or cache upload
        rc = rc ? rc : cudaMalloc(&s->poses, sizeof(Pose)*nb*size_t(batch));
        if (cable) {
            rc = rc ? rc : upload(s->skin, skin); rc = rc ? rc : upload(s->order, order);
            rc = rc ? rc : cudaMalloc(&w.dnrm, sizeof(V)*3*w.dtris*size_t(batch));
        }
        if (fail(rc)) { mesh_destroy(s); return nullptr; }    // the next try finds the memory it had taken
    } catch (const std::exception &e) { snprintf(message, sizeof message, "%s", e.what()); mesh_destroy(s); return nullptr; }
    return s;
}
int mesh_set_poses(Sim *s, const float *p) { Work work; return fail(cudaMemcpy(s->poses, p, sizeof(Pose)*s->w.nb*s->batch, cudaMemcpyHostToDevice)); }
int mesh_bake(Sim *s, int rays, int bounces) { Work work; return fail(bake(*s, s->poses, rays, bounces)); }
int mesh_lens(Sim *s, const Lens *l) { s->w.lens = *l; return 0; }
// Other materials (as many, in the same order), lamps, exposure and a factor for the baked light. Textures and everything that has a shape stay.
int mesh_dress(Sim *s, const float *materials, int nmat, const float *lights, float exposure, const float *glow) {
    Work work;
    std::vector<Material> m(nmat);
    for (int i = 0; i < nmat; i++) {
        const float *f = materials+10*i;
        m[i] = {v3(f[0], f[1], f[2]), f[3], f[4], v3(f[5], f[6], f[7]), int(f[8]), f[9]};
    }
    for (int i = 0; i < s->w.nlight; i++) {
        const float *f = lights+8*i;
        s->w.light[i] = {f[0], f[1], f[2], f[3], f[4], v3(f[5], f[6], f[7])};
    }
    s->w.exposure = exposure; s->w.glow = v3(glow[0], glow[1], glow[2]);
    return fail(cudaMemcpy(const_cast<Material *>(s->w.mat), m.data(), sizeof(Material)*nmat, cudaMemcpyHostToDevice));
}
// Another picture of the same size in place of texture i, for this sim alone.
int mesh_texture(Sim *s, int i, const uint8_t *rgb, int w, int h, int exact) {
    Work work;
    bool mine = false;
    {
        std::lock_guard<std::mutex> l(shelf_lock);
        for (auto it = shelf.begin(); it != shelf.end();) {
            auto t = it->second.lock();
            if (!t || (t == s->textures[i] && t.use_count() == 2)) it = shelf.erase(it); else ++it;      // 2: this sim's and t itself
        }
        mine = s->textures[i].use_count() == 1;
    }
    if (!mine) {
        auto own = std::make_shared<Texture>();
        if (int rc = blank(*own, w, h)) return fail(rc);
        if (int rc = cudaMemcpy(s->w.tex+i, &own->object, sizeof own->object, cudaMemcpyHostToDevice)) return fail(rc);
        s->textures[i] = own;
    }
    return fail((exact ? fill : quick)(s->textures[i]->array, rgb, w, h, s->textures[i]->levels));
}
int mesh_cells(Sim *s) { return s->w.ncell; }
int mesh_light(Sim *s, float *light, int set) {                 // the bake's result, 4 numbers per cell
    Work work;
    size_t bytes = sizeof(float4)*s->w.ncell;
    return fail(set ? cudaMemcpy(s->w.cache, light, bytes, cudaMemcpyHostToDevice) : cudaMemcpy(light, s->w.cache, bytes, cudaMemcpyDeviceToHost));
}
int mesh_render(Sim *s, const Camera *cams, int n, int width, int height, int ss, int gather, uint8_t *out) {
    Work work;
    return fail(render(*s, s->poses, cams, n, width, height, ss, gather, out));
}
int mesh_ids(Sim *s, const Camera *cams, int n, int width, int height, float *out) { Work work; return fail(ids(*s, s->poses, cams, n, width, height, reinterpret_cast<float2 *>(out))); }
// cable: node count, friction, damping, drag; then mass, radius, rest and stiffness per node; the body and point a node is fixed to; the ignored body.
int mesh_physics(Sim *s, const Body *bodies, const Params *p, int n, const float *cable, const float *nodes, const int *fixed, const float *at, const int *own) {
    Work work;
    Cord c{};
    if (n > MAX_NODE) { snprintf(message, sizeof message, "Too many cable nodes"); return 1; }
    if (n) { c.mu = cable[0]; c.damping = cable[1]; c.drag = cable[2]; c.profile = cable[3] != 0; }
    c.n = n;
    for (int i = 0; i < n; i++) {
        c.mass[i] = nodes[4*i]; c.radius[i] = nodes[4*i+1]; c.rest[i] = nodes[4*i+2]; c.stiff[i] = nodes[4*i+3];
        c.glue[i] = fixed[i]; c.own[i] = own[i]; c.at[i] = v3(at[3*i], at[3*i+1], at[3*i+2]);
    }
    return fail(physics_create(*s, bodies, *p, &c));
}
int mesh_nodes(Sim *s, float *x, int set) { Work work; return fail(physics_nodes(*s, x, set)); }
int mesh_params(Sim *s, const Params *p) { Work work; return fail(physics_params(*s, *p)); }
int mesh_set(Sim *s, const float *state) { Work work; return fail(physics_set(*s, state)); }
int mesh_get(Sim *s, float *state, float *diag) { Work work; return fail(physics_get(*s, state, diag)); }
int mesh_contacts(Sim *s, int env, float *out, int *count) { Work work; return fail(physics_contacts(*s, env, out, count)); }
int mesh_crowd(Sim *s, int env, float *out, float *at, int *count, int *places) { Work work; return fail(physics_crowd(*s, env, out, at, count, places)); }
int mesh_step(Sim *s, const Target *goals, int ticks, float *states, float *diags, float *nodes) { Work work; return fail(physics_step(*s, goals, ticks, states, diags, nodes)); }
void mesh_destroy(Sim *s) {
    if (!s) return;
    Work work;
    physics_destroy(*s);
    World &w = s->w;
    for (void *p : {(void *)w.node, (void *)w.tri, (void *)w.shade, (void *)w.mat, (void *)w.tex, (void *)w.feat, (void *)w.vert, (void *)w.edge,
                    (void *)w.vlist, (void *)w.way, (void *)w.cnode, (void *)w.ctri, (void *)w.glass, (void *)w.elist, (void *)w.cluster, (void *)w.body, (void *)w.cache, (void *)s->poses,
                    (void *)s->skin, (void *)s->order, (void *)w.dnrm}) cudaFree(p);
    delete s;
    if (!--sims) free_films();
}
}
