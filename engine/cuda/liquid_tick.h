// The part of a tick that moves a liquid. Included by liquid.cu's copy of physics.cu, inside its nameless namespace; called by all CREW threads of a copy together.
//
// Each particle has a volume. Its compression C is how much more than its share of space it and its neighbours take, walls counted as full. A substep looks for the speeds that make
//     1/2 m |v - v0|^2 + sum of volume * firm/2 * max(0, C + h dC/dt)^2
// smallest: pressure as a stiff spring, solved for together with the rigid things it touches. So nothing can get lost, and things float by themselves.
#include "loose_tick.h"

constexpr float FAR = .003f;                             // m: beyond what it feels, a particle knows this much more of the walls
constexpr float GAP = 5e-5f;                             // m: so far a particle stays in front of a wall
constexpr float FIRST_LAYER = .17242f;                  // how much of its surroundings a flat wall hides from a particle half a spacing away
constexpr float PULL = .001f;                            // s: damping of pressure: it pushes as it would so much later
constexpr float HELD = 2.67f, WALL_HELD = 3.7f;          // half of bond() below over all neighbours, inside, for d = 1; and what a wall is worth, for each share it hides
constexpr float TOP = .06f, BARE = .2f;                  // lacking this share of its bonds a particle begins to be at the surface, and is
constexpr int LEAVES = 128, LIST = 192, PLANES = 24;    // boxes of triangles near one particle, triangles, and planes they lie in, at most
constexpr int GROUNDS = 60;                              // of the conjugate gradients, at most, each time

__constant__ const float RAY[RAYS][3] = {                         // as even as so many points on a ball can be; where a thread need not wait for them
    {0.1094989f, -0.2429352f, 0.9638426f}, {-0.2501138f, 0.0103382f, 0.9681612f}, {0.2651027f, 0.1938408f, 0.9445350f}, {-0.3043883f, -0.4634904f, 0.8321806f},
    {-0.1002812f, 0.4435905f, 0.8906016f}, {0.5288091f, -0.1708640f, 0.8313642f}, {-0.6396688f, -0.1632367f, 0.7511175f}, {0.4406298f, 0.5365309f, 0.7197083f},
    {0.1209702f, -0.6400004f, 0.7587923f}, {-0.5320351f, 0.3197586f, 0.7840237f}, {0.7313770f, 0.1790093f, 0.6580603f}, {-0.6323783f, -0.5695039f, 0.5251314f},
    {0.0690180f, 0.7683693f, 0.6362744f}, {0.5260362f, -0.5703847f, 0.6308305f}, {-0.8630499f, 0.1134589f, 0.4922114f}, {0.7515121f, 0.5403555f, 0.3784779f},
    {-0.1967431f, -0.8327778f, 0.5174682f}, {-0.3657774f, 0.7361075f, 0.5695197f}, {0.8413242f, -0.2666271f, 0.4701953f}, {-0.9061270f, -0.3040069f, 0.2941320f},
    {0.3766516f, 0.8636934f, 0.3349138f}, {0.2701046f, -0.8881349f, 0.3718333f}, {-0.7319757f, 0.5350142f, 0.4218665f}, {0.9630705f, 0.1121785f, 0.2447677f},
    {-0.5008151f, -0.8425775f, 0.1981093f}, {-0.0921560f, 0.9676961f, 0.2346733f}, {0.6946468f, -0.6795848f, 0.2358606f}, {-0.9936151f, 0.0909541f, 0.0667562f},
    {0.6375453f, 0.7703360f, -0.0108828f}, {-0.0671060f, -0.9950667f, 0.0730686f}, {-0.5224623f, 0.8447648f, 0.1157827f}, {0.9546650f, -0.2967372f, 0.0237013f},
    {-0.8008216f, -0.5984338f, -0.0237013f}, {0.2104538f, 0.9707232f, -0.1157827f}, {0.3954666f, -0.9155693f, -0.0730686f}, {-0.8581479f, 0.5132872f, 0.0108828f},
    {0.9062391f, 0.4174617f, -0.0667562f}, {-0.4279056f, -0.8725059f, -0.2358606f}, {-0.2362045f, 0.9429400f, -0.2346733f}, {0.7533812f, -0.6270322f, -0.1981093f},
    {-0.9452645f, -0.2157866f, -0.2447677f}, {0.5113588f, 0.7486928f, -0.4218665f}, {0.0419039f, -0.9273533f, -0.3718333f}, {-0.6433915f, 0.6883895f, -0.3349138f},
    {0.9556316f, 0.0159536f, -0.2941320f}, {-0.7040363f, -0.5322116f, -0.4701953f}, {0.0990351f, 0.8159898f, -0.5695197f}, {0.4634841f, -0.7193116f, -0.5174682f},
    {-0.8887948f, 0.2584535f, -0.3784779f}, {0.7756519f, 0.3950850f, -0.4922114f}, {-0.3054267f, -0.7132793f, -0.6308305f}, {-0.3215841f, 0.7012407f, -0.6362744f},
    {0.7862280f, -0.3257033f, -0.5251314f}, {-0.7491768f, -0.0754376f, -0.6580603f}, {0.3947548f, 0.4790360f, -0.7840237f}, {0.0996398f, -0.6436662f, -0.7587923f},
    {-0.5944730f, 0.3586389f, -0.7197083f}, {0.6574647f, 0.0596877f, -0.7511175f}, {-0.4414236f, -0.3376075f, -0.8313642f}, {-0.0535688f, 0.4516184f, -0.8906016f},
    {0.4416634f, -0.3352744f, -0.8321806f}, {-0.3146073f, 0.0942123f, -0.9445350f}, {0.2323117f, 0.0932475f, -0.9681612f}, {-0.0221104f, -0.2655534f, -0.9638426f},
};

using Some = Liquid;
struct LiquidShared : Crew { int next1, next2; float gone, first; };       // how far the things around it went in the last substep, at most; how far from done the first solve of this one began
struct Here {
    const Liquid &o; const size_t en;
    D LEnv &env() const { return o.env[en]; }
    template<class T> D T *of(T *all, int k = 1) const { return all+en*o.n*k; }
    D int *start() const { return o.start+en*(BUCKETS+1); }
};

// ---- The kernel (Wendland C2)
D float bell(float r, float R) { const float q = 1-r/R; return 3.3422538f/(R*R*R)*q*q*q*q*(5-4*q); }                    // 21/(2 pi)
D float bend_of(float r, float R) { const float q = 1-r/R; return -66.845076f/(R*R*R*R*R)*q*q*q; }                       // its slope over r: times the way between the two it is the gradient
D float beyond(float q) { const float q3 = q*q*q; return 1-q3*(14+q*q*(-84+q*(140+q*(-90+21*q)))); }                    // how much of it lies farther than q R in every direction
D float shell(float q) { const float a = 1-q; return 42*q*q*a*a*a*a*(4*q+1); }                                           // minus its slope
D float tug(float r, float d) { const float u = fminf(r/(2*d), 1); return 16*u*u*(1-u)*(1-u); }                          // how two attract each other
D float bond(float r, float d) { const float u = fminf(r/(2*d), 1); return 32*d*(1/30.f-u*u*u*(1/3.f-u*(.5f-.2f*u))); }   // and what it takes to part them

// A gradient and whose it is in 8 bytes, as the solver reads nothing more often: three numbers of 16 bits, the greatest standing for .9/R (it never is more than .86/R), and the neighbour's place.
D uint2 packed(V g, int j, float R) { const float k = 32767*R/.9f; auto of = [&](float x) { return uint32_t(int(rintf(x*k))+32768)&0xffff; }; return {of(g.x)|of(g.y)<<16, of(g.z)|uint32_t(j)<<16}; }
D V whole(uint2 a) { auto of = [](uint32_t x) { return __int_as_float(0x4b000000|x)-8421376.f; }; return {of(a.x&0xffff), of(a.x>>16), of(a.y&0xffff)}; }       // times .9/32767/R; no conversion, they are slow
D int whose(uint2 a) { return a.y>>16; }
// All neighbours of one, eight at a time, the next eight asked for before these are used: a thread mostly waits for memory, and so it waits for many things at once.
template<class F> D void eights(const uint2 *a, int n, int m, F f) {
    if (m <= 0) return;
    uint2 g[8];
#pragma unroll
    for (int q = 0; q < 8; q++) g[q] = a[q*n];
    for (int k = 8;; k += 8) {
        uint2 next[8]; const uint2 *b = a+(k < m ? k : 0)*n;
#pragma unroll
        for (int q = 0; q < 8; q++) next[q] = b[q*n];
        f(g);
        if (k >= m) break;
#pragma unroll
        for (int q = 0; q < 8; q++) g[q] = next[q];
    }
}

// ---- Walls: what a particle at p sees of them within R, in RAYS directions. For threads side by side to do the same, and wait little, all goes in steps.
template<class T> D void put(T *p, const T &a) { for (int i = 0; i < int(sizeof(T)/16); i++) ((float4 *)p)[i] = ((const float4 *)&a)[i]; }
template<class T> D T fetched(const T *p) { T a; for (int i = 0; i < int(sizeof(T)/16); i++) ((float4 *)&a)[i] = ((const float4 *)p)[i]; return a; }     // 16 bytes at a time
// First: everything within `reach`. Triangles in one plane count as one (tri -1): if none of them has a brim there, a sharp edge behind which there may be liquid, then the plane hides all that is behind it. The others one by one.
// Gives how many; more than LIST: some are missing.
__device__ __noinline__ int around(Shared &s, const World &w, const Liquid &o, V p, float reach, LSeen *seen) {
    int list[LIST], found = 0; uint8_t whose[LIST], in[LIST]; int2 leaf[LEAVES];
    for (int b = 0; b < w.nb; b++) {
        const BodyMesh &M = w.body[b];
        if (M.root < 0 || s.bkind[b] == CABLE) continue;
        const V q = b ? inv(s.pose[b], p) : p;
        if (b && !(len2(q-M.c) < sq(M.r+reach))) continue;
        int stack[STACK], top = 0, nleaf = 0;
        stack[top++] = M.root;
        while (top) {
            const Node k = fetched(w.node+stack[--top]);
            for (int g = 0; g < 4; g++) if (k.count[g] >= 0 && outside(k, g, q) < reach*reach) {
                if (!k.count[g]) { if (top < STACK) stack[top++] = k.child[g]; }
                else if (nleaf < LEAVES) leaf[nleaf++] = {k.child[g], k.count[g]};
                else s.overflow |= 128;
            }
        }
        int at = 0, f = 0, end = 0;
        while (f < end || at < nleaf) {
            if (f == end) { f = leaf[at].x; end = f+leaf[at++].y; }
            const Tri z = fetched(w.tri+f++);
            const V N = cross(z.e1, z.e2), r = q-z.a; const float inv = rsqrtf(len2(N)), high = dot(N, r)*inv;
            if (high <= 0 || high >= reach) continue;    // from behind, or far off
            const V e3 = z.e2-z.e1; auto past = [&](V e, V from) { return dot(cross(e, N), from)*inv*rsqrtf(len2(e)); };       // beside it, by the plane through each of its sides
            const float side = fmaxf(fmaxf(past(z.e1, r), past(e3, r-z.e1)), past(-z.e2, r));
            if (high*high+sq(fmaxf(side, 0)) >= reach*reach) continue;
            int region; const float l = side <= 0 ? high*high : len2(corner(z, q, region)-q);
            if (l >= reach*reach) continue;
            if (found < LIST) { list[found] = f-1; whose[found++] = b; } else s.overflow |= 128;
        }
    }
    int n = 0; bool brim[PLANES];
    for (int i = 0; i < found; i++) {
        const Tri z = fetched(w.tri+list[i]); const int b = whose[i], brims = o.brim[list[i]];
        const V up = unit(cross(z.e1, z.e2)); const float high = dot(up, z.a);
        int k = 0;
        while (k < n && !(seen[k].body == b && fabsf(seen[k].high-high) < 2e-6f && dot(seen[k].up, up) > .999999f)) k++;
        if (k == n && n < PLANES) { seen[n] = {up, high, b, -1}; brim[n++] = false; }
        in[i] = k;
        if (k < n && brims && !brim[k]) {
            const V q = b ? inv(s.pose[b], p) : p;
            for (int u = 0; u < 3; u++) if (brims>>u&1) {
                const V c = u == 1 ? z.a+z.e1 : z.a, d = u == 0 ? z.e1 : u == 1 ? z.e2-z.e1 : z.e2;
                if (len2(q-c-d*clamp(dot(q-c, d)/len2(d), 0, 1)) < reach*reach) brim[k] = true;
            }
        }
    }
    const int planes = n;
    for (int k = n = 0; k < planes; k++) { seen[n] = seen[k]; const int to = brim[k] ? 255 : n++; for (int i = 0; i < found; i++) if (in[i] == k) in[i] = to; }
    for (int i = 0; i < found; i++) if (in[i] == 255 || in[i] >= PLANES) seen[n++] = {v3(0), 0, whose[i], list[i]};
    return n;
}
// Then what each ray meets first. hidden: which of its m neighbours are behind a wall.
__device__ __noinline__ void walls(const Shared &s, const World &w, const Liquid &o, V p, const LSeen *seen, int n, const V *other, int m, unsigned long long &hidden, LWall *out) {
    // y: 1 over how far it is. A ray along d meets a plane at 1/y = 1/dot(d, up/down), and there it is u, v along the sides of the triangle; all of this times y needs no division.
    const float R = o.R;
    float y[RAYS]; int who[RAYS]; V ups[LIST+PLANES];
#pragma unroll
    for (int r = 0; r < RAYS; r++) y[r] = 1/R;
    for (int i = 0; i < n; i++) {
        const LSeen a = fetched(seen+i); const Pose &T = s.pose[a.body];
        if (a.tri < 0) {
            const V up = a.body ? rot(T.q, a.up) : a.up; const float down = a.high-dot(a.up, a.body ? inv(T, p) : p);
            if (down >= 0 || down <= -R) continue;
            const V Y = up*(1/down); ups[i] = up;
#pragma unroll                                           // all in a row without a jump: a thread alone with one after the other would wait most of the time
            for (int r = 0; r < RAYS; r++) { const float at = dot(v3(RAY[r][0], RAY[r][1], RAY[r][2]), Y); const bool now = at > y[r]; y[r] = now ? at : y[r]; who[r] = now ? i : who[r]; }
#pragma unroll 4
            for (int j = 0; j < m; j++) hidden |= (unsigned long long)(dot(other[j], Y) > 1)<<j;
            continue;
        }
        const Tri z = fetched(w.tri+a.tri);
        V c, e1 = z.e1, e2 = z.e2;
        if (a.body) { c = rot(T.q, z.a-inv(T, p)); e1 = rot(T.q, e1); e2 = rot(T.q, e2); } else c = z.a-p;
        const V N = cross(e1, e2); const float per = 1/len2(N), slack = 1e-3f; const V up = N*sqrtf(per);
        const float down = dot(up, c);
        if (down >= 0 || down <= -R) continue;
        const V Y = up*(1/down), U = cross(e2, N)*per, W = cross(N, e1)*per, Z = U+W;
        const float au = dot(c, U)-slack, av = dot(c, W)-slack, az = dot(c, Z)+1+slack;
        auto meets = [&](V d, float at) { return (dot(d, U) >= at*au) & (dot(d, W) >= at*av) & (dot(d, Z) <= at*az); };
        ups[i] = up;
#pragma unroll
        for (int r = 0; r < RAYS; r++) {
            const V d = v3(RAY[r][0], RAY[r][1], RAY[r][2]); const float at = dot(d, Y); const bool now = (at > y[r]) & meets(d, at);
            y[r] = now ? at : y[r]; who[r] = now ? i : who[r];
        }
#pragma unroll 4
        for (int j = 0; j < m; j++) { const float at = dot(other[j], Y); hidden |= (unsigned long long)((at > 1) & meets(other[j], at))<<j; }
    }
    float sum[SIDES] = {};
    for (int r = 0; r < RAYS; r++) if (y[r] > 1/R) {
        const int of = seen[who[r]].body, b = s.bkind[of] == STATIC ? 0 : of;
        int k = 0;
        while (k < SIDES-1 && out[k].body >= 0 && out[k].body != b) k++;
        LWall &z = out[k]; const V d = v3(RAY[r][0], RAY[r][1], RAY[r][2]), up = ups[who[r]]; const float t = 1/y[r], q = t/R, a = shell(q)/(R*RAYS);
        z.body = b; z.g += up*(a/dot(d, up)); z.at += (p+d*t)*a; sum[k] += a; z.share += beyond(q)*(1.f/RAYS);
    }
    for (int k = 0; k < SIDES; k++) out[k].at = out[k].at/fmaxf(sum[k], 1e-20f);
}

// ---- The beginning of a substep: who is near whom, how compressed all are, and what pulls on them besides pressure
__device__ __noinline__ void liquid_begin(Shared &s, LiquidShared &c, const Liquid &o, int en, const World &w, const Body *body, EnvView &e, const Params &P, float h) {
    const Here H{o, size_t(en)};
    const int n = o.n; LEnv &E = H.env(); float4 *x = H.of(o.x), *v = H.of(o.v), *x2 = H.of(o.x2), *v2 = H.of(o.v2), *star = H.of(o.star); uint2 *side = H.of(o.side, CLOSE);
    LSeen *seen = H.of(o.seen, KEPT); int *nseen = H.of(o.nseen), *start = H.start(), *cell = H.of(o.cell); LWall *wall = H.of(o.wall, SIDES); float *dense = H.of(o.c), *rate = H.of(o.rate), *loose = H.of(o.press); int *many = H.of(o.many);
    const float R = o.R, per = 1/R;
    enlist(s, c, w, E.push);
    // How far have the things around it gone since the last time?
    FIRST {
        float far = E.fresh ? 1e3f : 0;
        for (int b = 1; b < w.nb; b++) if (s.bkind[b] != STATIC && s.bkind[b] != CABLE && w.body[b].root >= 0) {
            const Pose &a = s.pose[b], &z = E.seen[b]; const Q q = a.q*conj(z.q);
            far = fmaxf(far, len(a*w.body[b].c-z*w.body[b].c)+2*len(v3(q.x, q.y, q.z))*w.body[b].r);
            E.seen[b] = a;
        }
        E.fresh = 0; c.gone = far; c.next = c.next1 = c.next2 = 0; c.first = -1;
    }
    auto bucket = [&](int a, int b, int d) { return (a&31)|(b&31)<<5|(d&15)<<10; };
    EACH(i, BUCKETS+1) start[i] = 0;
    together();
    EACH(i, n) { const float4 a = x[i]; cell[i] = bucket(int(floorf(a.x*per)), int(floorf(a.y*per)), int(floorf(a.z*per))); atomicAdd(start+cell[i], 1); }
    together();
    places(c, start, BUCKETS+1);
    // Into the order of the cells, and in each of them in the old order.
    int *line = (int *)H.of(o.q);                        // free until the solver runs
    EACH(i, n) line[i] = -1;
    together();
    EACH(i, n) for (int k = start[cell[i]];; k++) if (atomicCAS(line+k, -1, i) == -1) break;
    together();
    EACH(b, BUCKETS) for (int j = start[b]+1; j < start[b+1]; j++) { const int k = line[j]; int q = j; for (; q > start[b] && line[q-1] > k; q--) line[q] = line[q-1]; line[q] = k; }
    together();
    EACH(i, n) { x2[i] = x[line[i]]; v2[i] = v[line[i]]; }
    together();
    EACH(i, n) { x[i] = x2[i]; v[i] = v2[i]; }
    together();
    const V down = P.gravity*h; const float gone = c.gone;
    auto sums = [&](int i, const short *who, const V *to, int m, unsigned long long hidden, float share) {
        const V u = v3(v[i]);
        float sum = o.volume*bell(0, R), fast = 0, held = 0; V drag = v3(0); int out = 0;
        for (int l = 0; l < m; l += 8) {
            float4 g[8];
#pragma unroll
            for (int q = 0; q < 8; q++) g[q] = v2[who[min(l+q, m-1)]];
#pragma unroll
            for (int q = 0; q < 8; q++) if (const int j = l+q; j < m && !(hidden>>j&1)) {
                const float r = len(to[j]), W = o.volume*bell(r, R); const V G = to[j]*(-o.volume*bend_of(r, R)/o.full), dv = v3(g[q])-u;
                sum += W; fast -= dot(G, dv); held += bond(r, o.d); drag += dv*W;
                side[(out++)*n+i] = packed(G, who[j], R);
            }
        }
        while (out&7) side[(out++)*n+i] = packed(v3(0), i, R);       // by eights, see above
        many[i] = out;
        dense[i] = sum/o.full+share*share/FIRST_LAYER-1; rate[i] = fast;
        star[i] = f4(u+down+drag*o.thick, 0); loose[i] = clamp((1-(.5f*held/o.d+WALL_HELD*share)/HELD-TOP)*(1/(BARE-TOP)), 0, 1);
    };
    for (int i; (i = atomicAdd(&c.next, 1)) < n;) {
        const V p = v3(x[i]); short who[CLOSE]; V to[CLOSE]; int m = 0;
        const int a = floorf(p.x*per), b = floorf(p.y*per), d = floorf(p.z*per);
        auto look = [&](int j, V r) { if (j != i && len2(r) < R*R) { if (m < CLOSE) { who[m] = j; to[m++] = r; } else s.overflow |= 128; } };
        // Three cells in a row lie one after the other in the list, unless the row begins anew between them.
        if (len2(p) < 1e4f) for (int z = -1; z < 2; z++) for (int y = -1; y < 2; y++) for (int xx = -1; xx < 2;) {
            const int k = bucket(a+xx, b+y, d+z), more = min(1-xx, 31-(k&31)), end = start[k+more+1];
            xx += more+1;
            for (int j = start[k]; j < end; j += 4) {
                float4 g[4];
#pragma unroll
                for (int q = 0; q < 4; q++) g[q] = x2[min(j+q, end-1)];
#pragma unroll
                for (int q = 0; q < 4; q++) if (j+q < end) look(j+q, v3(g[q])-p);
            }
        }
        for (int k = 0; k < SIDES; k++) wall[k*n+i].body = -1;
        // What is around it is looked for when it has moved FAR since the last time; in between the list is good.
        const int id = __float_as_int(x[i].w), ns = nseen[id];
        v[i].w -= gone;
        const bool stale = v[i].w < 0 || ns > KEPT;
        if (!stale && !ns) { sums(i, who, to, m, 0, 0); continue; }
        for (int j = 0; j < m; j++) side[j*n+i].x = who[j];
        many[i] = m;
        line[stale ? atomicAdd(&c.next1, 1) : n-1-atomicAdd(&c.next2, 1)] = i;
    }
    together();
    // Those near walls. Apart from the others, and those that look for them first: threads side by side then do the same.
    const int looking = c.next1, all = looking+c.next2;
    together();
    FIRST c.next = 0;
    together();
    for (int k; (k = atomicAdd(&c.next, 1)) < all;) {
        const int i = line[k < looking ? k : n-1-(k-looking)], id = __float_as_int(x[i].w), m = many[i];
        const V p = v3(x[i]); short who[CLOSE]; V to[CLOSE];
        for (int j = 0; j < m; j += 8) {
            int a[8]; float4 g[8];
#pragma unroll
            for (int q = 0; q < 8; q++) a[q] = side[min(j+q, m-1)*n+i].x;
#pragma unroll
            for (int q = 0; q < 8; q++) g[q] = x2[a[q]];
#pragma unroll
            for (int q = 0; q < 8; q++) if (j+q < m) { who[j+q] = a[q]; to[j+q] = v3(g[q])-p; }
        }
        LSeen *kept = seen+id*KEPT, mine[LIST+PLANES], *list = kept;
        unsigned long long hidden = 0; float share = 0;
        int ns = nseen[id];
        if (k < looking) {
            ns = around(s, w, o, p, R+FAR, mine);
            nseen[id] = ns; v[i].w = FAR; list = mine;
            if (ns <= KEPT) for (int k = 0; k < ns; k++) kept[k] = mine[k];
        }
        LWall it[SIDES]; for (LWall &z : it) { z = {}; z.body = -1; }
        if (ns) walls(s, w, o, p, list, ns, to, m, hidden, it);
        for (const LWall &z : it) share += z.share;
        // A wall is as compressed as the liquid before it, so its share counts squared: right at half a spacing, and there with twice the slope.
        for (int k = 0; k < SIDES && it[k].body >= 0; k++) {
            it[k].g = it[k].g*(2*share/FIRST_LAYER); put(wall+k*n+i, it[k]);
            const int b = it[k].body ? carrier(s, P, it[k].body) : 0; if (b) c.mover[b] = 1;
        }
        sums(i, who, to, m, hidden, share);
    }
    together();
    // The surface tension: a particle at the surface costs the bonds it lacks. Inside, where a few more or less cost nothing, nobody attracts: bonds between all make the inside stiff, as they grow and shrink whenever particles pass each other.
    EACH(i, n) x2[i].w = loose[i];
    together();
    EACH(i, n) {
        const float4 me = x2[i]; V f = v3(0);
        eights(side+i, n, many[i], [&](const uint2 *g) {
            float4 a[8];
#pragma unroll
            for (int q = 0; q < 8; q++) a[q] = x2[whose(g[q])];
#pragma unroll
            for (int q = 0; q < 8; q++) { const V to = v3(a[q])-v3(me); const float r = len(to); f += to*((me.w+a[q].w)*tug(r, o.d)/fmaxf(r, 1e-6f)); }
        });
        star[i] = f4(v3(star[i])+f*(.5f*h*o.pull/o.mass), 0);
    }
    together();
    enlisted(s, c, body, e, P, E.push);
    together();
    // Walls attract it, and rub.
    float f[8*MOVERS]; for (float &y : f) y = 0;
    EACH(i, n) {
        float share = 1e-6f;
        for (int k = 0; k < SIDES && wall[k*n+i].body >= 0; k++) share += wall[k*n+i].share;
        const float cling = o.cling+loose[i]*o.pull*o.d*WALL_HELD*FIRST_LAYER/(2*share);
        for (int k = 0; k < SIDES && wall[k*n+i].body >= 0; k++) {
            const LWall z = fetched(wall+k*n+i); const V arm = z.at-s.kin[z.body].x;
            const V j = z.g*(h*cling)+(at_v(s, e, z.body, arm)-v3(v[i]))*(o.mass*fminf(o.slip*z.share, 1));
            star[i] = f4(v3(star[i])+j*(1/o.mass), 0);
            const int m = z.body ? c.mover[carrier(s, P, z.body)] : -1;
            if (m >= 0) { Push y{}; feels(s, e, c.mv[m], z.body, arm, -j, y); float a[8]; fold(y, a); for (int l = 0; l < 8; l++) f[8*m+l] += a[l]; }
        }
    }
    if (c.nmove) { sum_up(c, f, 8*c.nmove); FIRST for (int m = 0; m < c.nmove; m++) alter(s, body, e, c.mv[m], unfold(f+8*m)); }
    together();
}

__device__ __noinline__ void liquid_solve(Shared &s, LiquidShared &c, const Liquid &o, int en, const Body *body, EnvView &e, const Params &P, float h) {
    if (c.done) return;
    const Here H{o, size_t(en)};
    const int n = o.n, nm = c.nmove, sums = 2+8*nm; LEnv &E = H.env();
    const uint2 *side = H.of(o.side, CLOSE); float4 *v = H.of(o.v), *star = H.of(o.star), *left = H.of(o.left), *gone = H.of(o.gone), *q = H.of(o.q), *p = H.of(o.p), *walled = H.of(o.walled);
    LWall *wall = H.of(o.wall, SIDES); float *dense = H.of(o.c), *rate = H.of(o.rate), *press = H.of(o.press), *way = H.of(o.way), *way1 = H.of(o.way1), *pre = H.of(o.pre, 6), *step = H.of((float *)o.x2, 4);
    const int *many = H.of(o.many);
    const float K1 = h*o.firm*o.volume, ahead = h+PULL, K = K1*ahead, mass = o.mass, unit = .9f/32767/o.R;
    float x[2+8*MOVERS]; for (float &y : x) y = 0;
    auto on = [&](const LWall &z) { return z.body ? c.mover[carrier(s, P, z.body)] : -1; };
    auto feel = [&](const LWall &z, V j) { const int m = on(z); if (m < 0) return; Push f{}; feels(s, e, c.mv[m], z.body, z.at-s.kin[z.body].x, j, f); float y[8]; fold(f, y); for (int k = 0; k < 8; k++) x[2+8*m+k] += y[k]; };
    together();
    EACH(i, n) {                                         // the pressure as it will be at these speeds
        float r = rate[i];
        for (int k = 0; k < SIDES && wall[k*n+i].body >= 0; k++) { const LWall z = fetched(wall+k*n+i); r += dot(z.g, v3(v[i])-at_v(s, e, z.body, z.at-s.kin[z.body].x)); }
        step[n+i] = r; press[i] = K1*fmaxf(0, dense[i]+ahead*r);
    }
    together();
    EACH(i, n) {
        const float mine = press[i], a = mine > 0 ? K : 0;
        V f = (v3(star[i])-v3(v[i]))*mass, all = v3(0), front = v3(0); int moving = 0; float A[6] = {mass, 0, 0, mass, 0, mass};
        for (int k = 0, m = many[i]; k < m; k++) {
            const uint2 g = side[k*n+i]; const int j = whose(g);
            const V G = whole(g)*unit; all += G; f -= G*(mine+press[j]);
            if (press[j] > 0) add_outer(A, G, G, K);
        }
        for (int k = 0; k < SIDES && wall[k*n+i].body >= 0; k++) { const LWall z = fetched(wall+k*n+i); front += z.g; if (on(z) >= 0) { moving = 1; feel(z, z.g*-mine); } }
        all += front; f -= front*mine; walled[i] = f4(front, moving);
        add_outer(A, all, all, a);
        float B[6]; inverted(A, B);
        for (int k = 0; k < 6; k++) pre[k*n+i] = B[k];
        const V y = sym(B, f);
        left[i] = f4(f); gone[i] = f4(v3(0)); p[i] = f4(y); way[i] = way1[i] = 0;
        x[0] += dot(f, y); x[1] += mass;
    }
    sum_up(c, x, sums);
    for (int m = 0; m < nm; m++) {
        float a[36]; for (float &y : a) y = 0;
        EACH(i, n) if (press[i] > 0) for (int k = 0; k < SIDES && wall[k*n+i].body >= 0; k++) if (on(wall[k*n+i]) == m) {
            const LWall z = fetched(wall+k*n+i); Push f{}; feels(s, e, c.mv[m], z.body, z.at-s.kin[z.body].x, z.g, f); pressed(a, f, K);
        }
        sum_up(c, a, 36);
        FIRST weighed(c.mv[m], a, c.pre[m]);
    }
    FIRST {
        c.rz = x[0]; c.few = x[1]*1e-8f;                 // a tenth of a millimetre a second
        for (int m = 0; m < nm; m++) {
            const Push z = unfold(x+2+8*m), b = E.push[c.mv[m].body];
            c.r[m] = {-z.v-b.v, -z.w-b.w, -z.g-b.g, -z.s-b.s};
            c.p[m] = eased(c.pre[m], c.r[m]); c.d[m] = {};
            c.rz += dot(c.r[m], c.p[m]);
        }
        if (c.first < 0) c.first = c.rz;
        c.few = fmaxf(c.few, c.first*1e-3f); c.calm = c.rz <= c.few; c.few = fmaxf(c.few, c.rz*1e-2f);
        c.down = 0; c.go = !c.calm; c.done = !c.go && !nm; c.next = 0;
    }
    together();
    while (c.go) {
        for (int j = 0; j < sums; j++) x[j] = 0;
        EACH(i, n) {
            const V y = v3(p[i]); float r = 0;
            eights(side+i, n, many[i], [&](const uint2 *g) {
                float4 a[8];
#pragma unroll
                for (int q = 0; q < 8; q++) a[q] = p[whose(g[q])];
#pragma unroll
                for (int q = 0; q < 8; q++) r += dot(whole(g[q]), y-v3(a[q]));
            });
            r *= unit;
            const float4 front = walled[i]; float z = r+dot(v3(front), y);
            if (front.w > 0) for (int k = 0; k < SIDES && wall[k*n+i].body >= 0; k++) { const LWall a = fetched(wall+k*n+i); const int m = on(a); if (m >= 0) z -= dot(a.g, moved(s, e, c.mv[m], c.p[m], a.body, a.at-s.kin[a.body].x)); }
            step[i] = z; step[2*n+i] = r;
            step[3*n+i] = press[i] > 0 ? K*z : 0;
        }
        together();
        EACH(i, n) {
            const V y = v3(p[i]); const float *z = step+3*n, mine = z[i]; V f = v3(0);
            eights(side+i, n, many[i], [&](const uint2 *g) {
                float a[8];
#pragma unroll
                for (int q = 0; q < 8; q++) a[q] = z[whose(g[q])];
#pragma unroll
                for (int q = 0; q < 8; q++) f += whole(g[q])*(mine+a[q]);
            });
            f = f*unit+y*mass;
            const float4 front = walled[i]; f += v3(front)*mine;
            if (front.w > 0 && mine) for (int k = 0; k < SIDES && wall[k*n+i].body >= 0; k++) { const LWall a = fetched(wall+k*n+i); feel(a, a.g*-mine); }
            q[i] = f4(f); x[0] += dot(y, f);
        }
        sum_up(c, x, sums);
        FIRST {
            float d = x[0];
            for (int m = 0; m < nm; m++) { c.q[m] = plus(heavy(c.mv[m], c.p[m]), unfold(x+2+8*m), 1); d += dot(c.p[m], c.q[m]); }
            c.alpha = d > 0 ? c.rz/d : 0; c.down += c.alpha*c.rz;
            for (int m = 0; m < nm; m++) { c.d[m] = plus(c.d[m], c.p[m], c.alpha); c.r[m] = plus(c.r[m], c.q[m], -c.alpha); }
        }
        together();
        const float alpha = c.alpha;
        x[0] = 0;
        EACH(i, n) {
            gone[i] = f4(v3(gone[i])+v3(p[i])*alpha); way[i] += step[i]*alpha; way1[i] += step[2*n+i]*alpha;
            const V r = v3(left[i])-v3(q[i])*alpha; float B[6]; for (int k = 0; k < 6; k++) B[k] = pre[k*n+i];
            const V y = sym(B, r);
            left[i] = f4(r); q[i] = f4(y); x[0] += dot(r, y);
        }
        sum_up(c, x, 1);
        FIRST {
            float z = x[0];
            for (int m = 0; m < nm; m++) { c.z[m] = eased(c.pre[m], c.r[m]); z += dot(c.r[m], c.z[m]); }
            const float beta = z/c.rz; c.rz = z; c.alpha = beta; E.rounds++;
            c.go = z > c.few && ++c.next < GROUNDS && alpha > 0;
            for (int m = 0; m < nm; m++) c.p[m] = plus(c.z[m], c.p[m], beta);
        }
        together();
        const float beta = c.alpha;
        EACH(i, n) p[i] = f4(v3(q[i])+v3(p[i])*beta);
        together();
    }
    const float down = c.down;
    together();
    if (down <= 0) return;
    // How far to go: pressure appears and goes away on the way.
    auto slope = [&](int i, float t) { return K1*fmaxf(0, dense[i]+ahead*(step[n+i]+way[i]*t))*way[i]; };
    x[0] = x[1] = x[2] = 0;
    EACH(i, n) { const V g = v3(gone[i]); x[0] += dot(g, v3(v[i])-v3(star[i]))*mass; x[1] += len2(g)*mass; x[2] += slope(i, 1); }
    FIRST for (int m = 0; m < nm; m++) { x[0] += dot(c.d[m], E.push[c.mv[m].body]); x[1] += dot(c.d[m], heavy(c.mv[m], c.d[m])); }
    sum_up(c, x, 3);
    const float a0 = x[0], a1 = x[1];
    float go = 1, up = a0+a1+x[2];
    if (up > .1f*down) {
        float lo = 0, hi = 1, at_lo = -down, at_hi = up; int side = 0;
        for (int k = 0; k < 8 && fabsf(up) > .1f*down; k++) {
            go = clamp((lo*at_hi-hi*at_lo)/(at_hi-at_lo), lo+.05f*(hi-lo), hi-.05f*(hi-lo));
            x[0] = 0;
            EACH(i, n) x[0] += slope(i, go);
            sum_up(c, x, 1);
            up = a0+a1*go+x[0];
            if (up > 0) { hi = go; at_hi = up; if (side == 1) at_lo *= .5f; side = 1; } else { lo = go; at_lo = up; if (side == -1) at_hi *= .5f; side = -1; }
        }
    }
    EACH(i, n) { const V u = v3(v[i])+v3(gone[i])*go; v[i] = f4(u, v[i].w); rate[i] += way1[i]*go; }
    FIRST for (int m = 0; m < nm; m++) {
        const Push j = plus(Push{}, heavy(c.mv[m], c.d[m]), go); Push &b = E.push[c.mv[m].body];
        b = plus(b, j, 1); alter(s, body, e, c.mv[m], j);
    }
    together();
}

// ---- The end of a substep. Nothing goes through a wall: the way is cut off where it meets one.
__device__ __noinline__ void liquid_move(Shared &s, LiquidShared &c, const Liquid &o, int en, const World &w, EnvView &e, const Params &P, float h) {
    const Here H{o, size_t(en)};
    const int n = o.n; LEnv &E = H.env(); float4 *x = H.of(o.x), *v = H.of(o.v); float *dense = H.of(o.c); const int *nseen = H.of(o.nseen);
    float most[2] = {0, 0};
    EACH(i, n) {
        V p = v3(x[i]), u = v3(v[i]), step = u*h; const float l = len(step);
        most[0] = fmaxf(most[0], dense[i]);
        if ((nseen[__float_as_int(x[i].w)] || l > .5f*FAR || c.gone > .5f*FAR) && len2(p) < 1e4f) for (int turn = 0; turn < 3; turn++) {
            float first = 1; V n = v3(0), at = v3(0);
            for (int b = 0; b < w.nb; b++) {
                const BodyMesh &M = w.body[b];
                if (M.root < 0 || s.bkind[b] == CABLE) continue;
                const Pose &T = s.pose[b]; const V vb = b ? at_v(s, e, b, p-s.kin[b].x)*h : v3(0), rel = step-vb, q = b ? inv(T, p) : p;
                const float far = len(rel);
                if (far < 1e-9f || (b && !(len2(q-M.c) < sq(M.r+far+GAP)))) continue;
                V d = rel/far; if (b) d = irot(T.q, d);
                float t = far+4*GAP; Hit k;
                if (!trace<false, 0>(w, M.root, q, d, 0, t, k, b)) continue;
                const Tri &z = w.tri[k.tri]; V N = unit(cross(z.e1, z.e2)); float a = dot(N, d);
                if (a > 0) continue;                     // out of it
                const float free = fmaxf(0, t+GAP/fminf(a, -.05f))/far;
                if (free < first) { first = free; n = b ? rot(T.q, N) : N; at = vb; }
            }
            if (first >= 1) break;
            // Up to there, then along the wall.
            const V rel = step-at; const V past = rel*(1-first);
            step = at+rel*first+past-n*dot(past, n)+n*1e-6f;
            u -= n*fminf(0, dot(u-at/h, n));
            if (turn == 2) step = at+rel*first;
        }
        p += step;
        if (const float low = -3-.01f*(__float_as_int(x[i].w)%200); p.z < low) { p.z = low; u = v3(0); }      // what has left the scene hangs below it, each by itself
        x[i] = f4(p, x[i].w); v[i] = f4(u, v[i].w-len(step));
    }
    for (int o = WARP>>1; o > 0; o >>= 1) most[0] = fmaxf(most[0], __shfl_down_sync(0xffffffff, most[0], o));
    if (!(threadIdx.x&(WARP-1))) c.red[threadIdx.x>>WARP_SHIFT][0] = most[0];
    together();
    FIRST { float y = 0; for (int k = 0; k < CREW_WARPS; k++) y = fmaxf(y, c.red[k][0]); E.dense = y; }
    together();
}
D void loose_part(int job, Shared &s, LiquidShared &c, const Liquid &o, int en, const World &w, const Body *body, EnvView &e, const Params &P, float h, const uint8_t *, const uint8_t *) {
    if (job == BEGIN) liquid_begin(s, c, o, en, w, body, e, P, h);
    else if (job == SOLVE) liquid_solve(s, c, o, en, body, e, P, h);
    else if (job == MOVE) liquid_move(s, c, o, en, w, e, P, h);
}
