#include "tick_state.h"
#include "../build/feature_data.h"
#include "cable.h"
#include "soft.h"
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <memory>
#include <vector>

#include "physics_tick.h"

namespace {
constexpr size_t HEAD = HEAD_OF<Crowd>, CORD = offsetof(CableEnv, lam);
constexpr int BATCH_CHUNK = 32;

__global__ void build_tri_cmask_kernel(const Feature *feat, const Edge *edge, uint8_t *tri_cmask, int ntri, float flat) {
    int f = blockIdx.x*256+threadIdx.x;
    if (f >= ntri) return;
    uint8_t m = 0;
    for (int u = 0; u < 3; u++) {
        int o = feat[f].e[u];
        if (o >= 0 && edge[o].convex && !(dot(edge[o].n0, edge[o].n1) > flat)) m |= uint8_t(1u << u);
    }
    tri_cmask[f] = m;
}
__global__ void build_node_cmask_kernel(const Node *node, const BodyMesh *bmesh, const Body *body, int nb, const uint8_t *tri_cmask, uint8_t *node_cmask) {
    int b = threadIdx.x;
    if (b >= nb) return;
    int root = bmesh[b].root;
    if (root < 0 || body[b].kind == CABLE) return;
    constexpr int INIT_STACK = 64;
    int st[INIT_STACK]; uint8_t ci[INIT_STACK], acc[INIT_STACK];
    int top = 0;
    st[top] = root; ci[top] = 0; acc[top] = 0; top++;
    while (top) {
        int id = st[top-1];
        uint8_t g = ci[top-1];
        const Node &k = node[id];
        if (g < 4) {
            ci[top-1] = uint8_t(g+1);
            if (k.count[g] > 0) {
                uint8_t lm = 0;
                for (int f = k.child[g], e = f+k.count[g]; f < e; f++) lm |= tri_cmask[f];
                if (lm) acc[top-1] |= uint8_t(1u << g);
            } else if (k.count[g] == 0 && top < INIT_STACK) {
                st[top] = k.child[g]; ci[top] = 0; acc[top] = 0; top++;
            }
        } else {
            uint8_t nm = acc[top-1];
            node_cmask[id] = nm;
            top--;
            if (top && nm) acc[top-1] |= uint8_t(1u << (ci[top-1]-1));
        }
    }
}

}

int loose_launch(const Sim &s, void *const *a, int copies, int npass, int nitem, int ticks, int from);
int liquid_launch(const Sim &s, void *const *a, int copies, int npass, int nitem, int ticks, int from);
int loose_count(const Sim &), liquid_count(const Sim &);
void flex_init_attrs();
int launch_crowd_step(int copies, const World &w, const Body *body, const Pass *pass, int npass, int nitem, CrowdEnv *envs, Pose *poses, const Target *goals, int ticks, int from, const Log &log,
                      Raw *raws, Job *works, Item *itemss, const Params *P, const Cord *cord, CableEnv *cables, const uint8_t *tri_cmask, const uint8_t *node_cmask, const Soft *soft, bool roll, bool tied);

struct Physics {
    Params p; Params *dp; Body *body; Pass *pass; int npass, nitem; CrowdEnv *env; Target *goals; Raw *raw; Job *work; Item *items; size_t room;
    uint8_t *tri_cmask, *node_cmask;
    char *log; size_t logged; std::vector<char> host_log;
    bool vast;
    std::vector<Pair> pairs; Pair *all;
    EffectData *features; ForceRow *rows;
    bool rolls, tied; std::vector<Body> host; Cord cable; Cord *cord; CableEnv *cables;
};

static void with_pairs(Physics &f) {
    f.p.features = f.features; f.p.rows = f.rows;
    f.p.npair = int(f.pairs.size()); f.p.all = f.all;
    for (int i = 0; i < std::min(f.p.npair, GIVEN); i++) f.p.pairs[i] = f.pairs[i];
    for (int i = 0; i < MAX_LINK; i++) if (f.p.more[i][0] | f.p.more[i][1] | f.p.more[i][2]) f.p.meets[i] |= 1;
}
int physics_create(Sim &s, const Body *bodies, const Params &p, const Cord *cord) {
    Physics *f = s.phys = new Physics{};
    f->p = p; f->host.assign(bodies, bodies+s.w.nb);
    std::vector<Pass> pass;
    std::vector<BodyMesh> mesh(s.w.nb);
    CHECK(cudaMemcpy(mesh.data(), s.w.body, sizeof(BodyMesh)*s.w.nb, cudaMemcpyDeviceToHost));
    auto meets = [](int k) { return k != LINK && k != GRIPPER; };
    for (int a = 0; a < s.w.nb; a++) for (int b = a+1; b < s.w.nb; b++) {
        int x = bodies[a].kind, y = bodies[b].kind;
        if (a >= p.chain && b < p.chain+p.nchain && (b-a == 1 || b-a == p.nchain-1)) continue;
        auto jointed = [](int k) { return k == HINGE || k == SLIDE; };
        if (x == CABLE || y == CABLE || (x == STATIC && y == STATIC) || mesh[a].root < 0 || mesh[b].root < 0) continue;
        if ((bodies[a].on || bodies[b].on) && bodies[a].group == bodies[b].group) continue;
        const int near_b = x == LINK && !bodies[a].group ? a : y == LINK && !bodies[b].group ? b : -1;
        const bool robots = !meets(x) && !meets(y);
        if (robots) {
            auto owner = [&](int b) { return bodies[b].kind == LINK ? (b-p.link[0])/LINKS : bodies[b].hand; };
            if (owner(a) == owner(b)) continue;
        }
        if (near_b >= 0 && !robots) {
            int i = 0; while (i < p.nlink && p.link[i] != near_b) i++;
            const int o = a+b-near_b;
            if (i == p.nlink || !((o < 32 ? p.meets[i] : p.more[i][o/32-1])>>(o%32)&1)) continue;
        }
        if ((x == GRIPPER && y == GRIPPER && bodies[a].hand == bodies[b].hand) || (x == STATIC && jointed(y)) || (jointed(x) && jointed(y) && bodies[a].group == bodies[b].group)) continue;
        if (f->pairs.size() >= MANY_PAIR || s.w.ntri*3 >= 1<<20) return cudaErrorInvalidValue;
        const short k = short(f->pairs.size());
        const bool held = !meets(x) || !meets(y);
        Pair &z = f->pairs.emplace_back(Pair{a, b, sqrtf(bodies[a].mu*bodies[b].mu), held ? 0 : fmaxf(bodies[a].roll, bodies[b].roll)});
        for (int i = 0; i < p.npair; i++) if (p.pairs[i].a == a && p.pairs[i].b == b) z.mu = p.pairs[i].mu;
        f->rolls |= z.roll > 0;
        bool first = mesh[a].nclusters < mesh[b].nclusters;
        pass.push_back({short(a), short(b), k, short(first)});
        pass.push_back({short(b), short(a), k, short(!first)});
    }
    f->vast = s.w.nb > BODIES || f->pairs.size() > MAX_PAIR;
    CHECK(cudaMalloc(&f->all, sizeof(Pair)*std::max<size_t>(f->pairs.size(), 1))); CHECK(cudaMemcpy(f->all, f->pairs.data(), sizeof(Pair)*f->pairs.size(), cudaMemcpyHostToDevice));
    if (p.nfeature) {
        const size_t bytes = sizeof(EffectData)*p.nfeature;
        CHECK(cudaMalloc(&f->features, bytes));
        CHECK(cudaMemcpy(f->features, p.features, bytes, cudaMemcpyHostToDevice));
        CHECK(cudaMalloc(&f->rows, sizeof(ForceRow)*p.nfeature*s.batch));
    }
    with_pairs(*f);
    for (int b = 0; b < s.w.nb; b++) f->tied |= bodies[b].on || bodies[b].hold > 0;
    f->npass = int(pass.size());
    int nc = 0;
    for (const BodyMesh &m : mesh) nc = max(nc, m.cluster0+m.nclusters);
    std::vector<Cluster> cluster(nc);
    CHECK(cudaMemcpy(cluster.data(), s.w.cluster, sizeof(Cluster)*nc, cudaMemcpyDeviceToHost));
    for (Pass &q : pass) {
        q.item0 = f->nitem;
        for (int i = 0; i < mesh[q.a].nclusters; i++) { const Cluster &c = cluster[mesh[q.a].cluster0+i]; q.room += c.nv+(q.edges ? c.ne : 0); }
        f->nitem += q.room = min(q.room, MAX_ITEM);
    }
    CHECK(cudaMalloc(&f->dp, sizeof(Params))); CHECK(cudaMemcpy(f->dp, &f->p, sizeof(Params), cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&f->body, sizeof(Body)*s.w.nb)); CHECK(cudaMemcpy(f->body, bodies, sizeof(Body)*s.w.nb, cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&f->pass, sizeof(Pass)*pass.size())); CHECK(cudaMemcpy(f->pass, pass.data(), sizeof(Pass)*pass.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&f->goals, sizeof(Target)*s.batch*(p.nhand+p.nlink))); f->room = size_t(s.batch)*(p.nhand+p.nlink);
    CHECK(cudaMalloc(&f->items, sizeof(Item)*f->nitem*s.batch));
    CHECK(cudaMalloc(&f->env, sizeof(CrowdEnv)*s.batch));
    for (int e = 0; e < s.batch; e++) CHECK(cudaMemset(&f->env[e].whole.n, 0, sizeof(int)));
    const int room = std::min(s.batch, BATCH_CHUNK);
    CHECK(cudaMalloc(&f->raw, sizeof(Raw)*CROWD_RAW*room));
    CHECK(cudaMalloc(&f->work, sizeof(Job)*CROWD_WORK*room));
    const int nnode_max = s.w.ntri+s.w.nb;
    CHECK(cudaMalloc(&f->tri_cmask, std::max(1, s.w.ntri)));
    CHECK(cudaMalloc(&f->node_cmask, std::max(1, nnode_max)));
    CHECK(cudaMemset(f->node_cmask, 0, std::max(1, nnode_max)));
    if (s.w.ntri > 0) {
        build_tri_cmask_kernel<<<(s.w.ntri+255)/256, 256>>>(s.w.feat, s.w.edge, f->tri_cmask, s.w.ntri, 2.f);
        build_node_cmask_kernel<<<1, s.w.nb>>>(s.w.node, s.w.body, f->body, s.w.nb, f->tri_cmask, f->node_cmask);
        CHECK(cudaGetLastError());
    }
    if (cord && cord->n) {
        f->cable = *cord;
        CHECK(cudaMalloc(&f->cord, sizeof(Cord))); CHECK(cudaMalloc(&f->cables, sizeof(CableEnv)*s.batch));
        CHECK(cudaMemset(f->cables, 0, sizeof(CableEnv)*s.batch));
        CHECK(cudaMemcpy(f->cord, cord, sizeof(Cord), cudaMemcpyHostToDevice));
        s.cord = f->cord; s.cables = f->cables;
    }
    static const bool carve = [] {
        flex_init_attrs();
        return true;
    }();
    (void)carve;
    return 0;
}

int sharp_edges(const Sim &s, uint8_t *tri, uint8_t *node) {
    build_tri_cmask_kernel<<<(s.w.ntri+255)/256, 256>>>(s.w.feat, s.w.edge, tri, s.w.ntri, .996f);
    build_node_cmask_kernel<<<1, s.w.nb>>>(s.w.node, s.w.body, s.phys->body, s.w.nb, tri, node);
    return cudaGetLastError();
}
bool physics_vast(const Sim &s) { return s.phys->vast; }
int physics_params(Sim &s, const Params &p) {
    s.phys->p = p;
    with_pairs(*s.phys);
    CHECK(cudaMemcpy(s.phys->dp, &s.phys->p, sizeof(Params), cudaMemcpyHostToDevice));
    return 0;
}

#include "physics_state.h"

struct ReplayBuffers { const Target *goals; float *states, *diags, *nodes; };
constexpr int LAUNCH = 5;
static int bent_count(const Sim &s) { return s.soft ? soft_count(s) : s.loose ? loose_count(s) : s.liquid ? liquid_count(s) : 0; }
static size_t bent_size(const Sim &s) { return sizeof(V)*bent_count(s)+(s.phys->cord ? CORD : 0); }
template<class T> static int grow(T *&p, size_t &have, size_t need) {
    if (have >= need) return 0;
    cudaFree(p); p = nullptr; have = 0;
    CHECK(cudaMalloc(&p, sizeof(T)*need)); have = need;
    return 0;
}
static int replay_chunk(Sim &s, const ReplayBuffers &x, int start, int ticks, int from, int copies) {
    Physics &f = *s.phys;
    const size_t each = f.p.nhand+f.p.nlink, B = copies, nb = s.w.nb, nc = f.cord ? f.cable.n : 0, ns = bent_count(s), one = B*(HEAD+nb*sizeof(Pose)+bent_size(s));
    CHECK(grow(f.goals, f.room, B*each*ticks));
    if (copies == s.batch) CHECK(cudaMemcpy(f.goals, x.goals+start*B*each, sizeof(Target)*B*each*ticks, cudaMemcpyHostToDevice));
    else CHECK(cudaMemcpy2D(f.goals, sizeof(Target)*B*each, x.goals+(size_t(start)*s.batch+from)*each, sizeof(Target)*s.batch*each, sizeof(Target)*B*each, ticks, cudaMemcpyHostToDevice));
    if (x.states) { CHECK(grow(f.log, f.logged, one*ticks)); if (f.host_log.size() < one*ticks) f.host_log.resize(one*ticks); }
    for (int t = 0, go; t < ticks; t += go) {
        go = std::min(s.soft || s.loose || s.liquid ? LAUNCH : 20, ticks-t);
        char *log = x.states ? f.log+one*t : nullptr;
        const Log keep{log, nullptr, one, start+t, 0};
        if (s.loose || s.liquid) {
            void *const a[] = {f.body, f.pass, f.env, f.goals+t*B*each, (void *)&keep, f.raw, f.work, f.items, f.dp, f.tri_cmask, f.node_cmask};
            CHECK((s.loose ? loose_launch : liquid_launch)(s, a, copies, f.npass, f.nitem, go, from));
        } else {
            CHECK(launch_crowd_step(copies, s.w, f.body, f.pass, f.npass, f.nitem, f.env, s.poses, f.goals+t*B*each, go, from, keep, f.raw, f.work, f.items, f.dp, f.cord, f.cables, f.tri_cmask, f.node_cmask, s.soft, f.rolls, f.tied));
        }
        if (stopping()) return 0;
    }
    CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    if (!x.states) return 0;
    CHECK(cudaMemcpy(f.host_log.data(), f.log, one*ticks, cudaMemcpyDeviceToHost));
    for (int t = 0; t < ticks; t++) for (size_t e = 0; e < B; e++) {
        const char *in = f.host_log.data()+one*t;
        const size_t k = size_t(start+t)*s.batch+from+e;
        unpack_state(f, int(nb), in+e*HEAD, (const Pose *)(in+B*HEAD)+e*nb, x.states+14*nb*k, x.diags+8*k);
        const char *c = in+B*(HEAD+nb*sizeof(Pose)); float *y = x.nodes+3*(nc+ns)*k;
        static_assert(sizeof(V) == 3*sizeof(float));
        if (nc) memcpy(y, c+e*CORD, nc*sizeof(V));
        if (ns) memcpy(y+3*nc, c+(nc ? B*CORD : 0)+e*ns*sizeof(V), ns*sizeof(V));
    }
    return 0;
}

int physics_step(Sim &s, const Target *goals, int ticks, float *states, float *diags, float *nodes) {
    const ReplayBuffers x{goals, states, diags, nodes};
    const size_t one = size_t(s.batch)*(HEAD+s.w.nb*sizeof(Pose)+bent_size(s));
    const int most = int(std::min<size_t>(std::max<size_t>((size_t(16) << 20)/one, 1), 200));
    for (int first = 0; first < ticks; first += most) {
        for (int a = 0; a < s.batch; a += BATCH_CHUNK) {
            CHECK(replay_chunk(s, x, first, std::min(most, ticks-first), a, std::min(BATCH_CHUNK, s.batch-a)));
            if (stopping()) return 0;
        }
    }
    return 0;
}

void physics_destroy(Sim &s) {
    soft_destroy(s); loose_destroy(s); liquid_destroy(s);
    if (Physics *f = s.phys) {
        for (void *p : {(void *)f->dp, (void *)f->body, (void *)f->pass, (void *)f->env, (void *)f->goals, (void *)f->raw, (void *)f->work, (void *)f->items, (void *)f->tri_cmask, (void *)f->node_cmask, (void *)f->cord, (void *)f->cables, (void *)f->log}) cudaFree(p);
        cudaFree(f->all);
        cudaFree(f->features); cudaFree(f->rows);
        delete f;
        s.phys = nullptr;
    }
}
