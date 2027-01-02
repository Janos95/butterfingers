// Signed nearest-feature distance around a bearing point. At micrometre
// clearances, the two triangles meeting at a ridge can disagree about
// containment. The surface normal at the closest feature determines the
// side, also on the ridge itself. Assumes a consistently oriented solid.
D bool bearing_touch(const World &w, int root, V p, float reach, Touch &out) {
    int stack[STACK], top = 0;
    stack[top++] = root;
    // Outside the entire body's box a gap cannot be negative. Only
    // visit features inside reach. Inside the box keep the full depth.
    const Node &box = w.node[root];
    V lo = v3(1e20f), hi = v3(-1e20f);
    for (int i = 0; i < 4; ++i) if (box.count[i] >= 0) {
        lo = vmin(lo,v3(box.lo[0][i],box.lo[1][i],box.lo[2][i]));
        hi = vmax(hi,v3(box.hi[0][i],box.hi[1][i],box.hi[2][i]));
    }
    float gap = len2(vmax(vmax(lo-p,p-hi),v3(0)));
    if (gap > sq(reach)) { out.sep = 0; return false; }
    float best = sq(gap > 0 ? reach : fmaxf(reach,DEPTH));
    V direction = v3(0), delta = v3(0);
    bool found = false;
    while (top) {
        const Node &k = w.node[stack[--top]];
        for (int g = 0; g < 4; g++) if (k.count[g] >= 0 && outside(k,g,p) < best) {
            if (!k.count[g]) {
                if (top < STACK) stack[top++] = k.child[g];
                continue;
            }
            for (int f = k.child[g], e = f+k.count[g]; f < e; f++) {
                const Tri &t = w.tri[f];
                V n = unit(cross(t.e1,t.e2));
                int region;
                V q = surface_point(t,p,n,region);
                const V d = p-q;
                const float r = len2(d);
                if (r >= best) continue;
                if (region >= 4) {
                    int a = w.feat[f].e[region-4];
                    const Edge &edge = w.edge[a < 0 ? ~a : a];
                    n = unit(edge.n0+edge.n1);
                } else if (region) {
                    n = w.vert[w.feat[f].v[region-1]].n;
                }
                best = r;
                found = true;
                delta = d;
                direction = n;
                out.q = q;
            }
        }
    }
    if (!found) { out.sep = sqrtf(best); return false; }
    float distance = sqrtf(best);
    out.sep = dot(delta,direction) >= 0 ? distance : -distance;
    out.n = distance > 1e-7f ? delta/out.sep : unit(direction);
    return out.sep < reach;
}

// A curved nose moving across a sharp rim must bear on the face where
// the strip actually stops. The nearest face to its free position can
// be on the far side of the edge. Intersect the mode line with the
// surface, taking the first crossing in the opening direction. An
// entering face means that the vertex is still outside.
__device__ __noinline__ bool bearing_exit(const World &w, int root, V p, V mode, float reach, Touch &out) {
    const float size = len(mode);
    if (size < 1e-6f) return bearing_touch(w,root,p,reach,out);
    const V d = mode/size;
    float first = fmaxf(reach, DEPTH);
    const V end = p+d*first;
    const V lo = vmin(p,end)-v3(1e-8f), hi = vmax(p,end)+v3(1e-8f);
    int stack[STACK], top = 0;
    stack[top++] = root;
    bool found = false;
    while (top) {
        const Node &k = w.node[stack[--top]];
        for (int g = 0; g < 4; ++g) if (k.count[g] >= 0) {
            if (k.lo[0][g] > hi.x || k.hi[0][g] < lo.x ||
                k.lo[1][g] > hi.y || k.hi[1][g] < lo.y ||
                k.lo[2][g] > hi.z || k.hi[2][g] < lo.z) continue;
            if (!k.count[g]) {
                if (top < STACK) stack[top++] = k.child[g];
                continue;
            }
            for (int f = k.child[g], e = f+k.count[g]; f < e; ++f) {
                const Tri &t = w.tri[f];
                V a = cross(d,t.e2), r = p-t.a, b = cross(r,t.e1);
                float det = dot(t.e1,a);
                if (fabsf(det) < 1e-20f) continue;
                float u = dot(r,a)/det, v = dot(d,b)/det;
                if (u < -1e-6f || v < -1e-6f || u+v > 1.000001f) continue;
                float dist = dot(t.e2,b)/det;
                if (dist < 0 || dist >= first) continue;
                first = dist;
                found = det < 0;
                if (found) {
                    out.n = unit(cross(t.e1,t.e2));
                    out.q = p+d*dist;
                    out.sep = -dist*dot(d,out.n);
                }
            }
        }
    }
    if (found) return true;
    // A near-tangential hit or a through opening may have no crossing
    // within the local search. Retain the ordinary contact in that case.
    return near(w,root,p,reach) && bearing_touch(w,root,p,reach,out) && out.sep < 0;
}

// One elastic bending coordinate per formed strip. The swept contact
// point moves with the actual local mode, including rotation of the nose.
// Best suited to socket banks with a single bearing patch per finger.
// Subdivide a surface without adding compliance. A sector >= 3
// refers back to the first patch sharing its amplitude. A negative
// sector follows a physical slide between the two ends of the part.
D int amplitude(const Finger &f, int i) { return i-max(0,f.sector-3); }

D float mode_inverse(const Finger &f, float h) {
    return 1/(f.mass+h*(h+f.slow)*f.stiff);
}

__device__ __noinline__ void finger_search(const Shared &s, const Bank &bank, int en,
                                          const World &w, const Body *body, const EnvView &e, float h) {
    // A small bank leaves most of the block unused. Split its vertices
    // over adjacent lanes. Ties still take the earliest body and node.
    const int width = min(WARP, bank.n <= 4 ? 32 : bank.n <= 8 ? 16 : bank.n <= 16 ? 8 :
                      bank.n <= 32 ? 4 : bank.n <= 64 ? 2 : 1);
    const int lane = threadIdx.x%width;
    for (int i = threadIdx.x/width; i < bank.n; i += THREADS/width) {
        const Finger &f = bank.finger[i];
        size_t k = size_t(en)*bank.n+i;
        float2 q = bank.state[k];
        if (f.sector < 0) {
            const Body &end = body[-f.sector];
            q = {e.dyn[-f.sector].angle,joint_speed(s,e.tie[end.tie-1],e.tie+end.root-1)};
        } else q.y = (f.mass*q.y-h*f.stiff*q.x)*mode_inverse(f,h);
        int order = 0x7fffffff;
        const Pose &t = s.pose[f.body];
        Bearing row{};
        row.b = -1;
        float best = 1e30f;
        for (int b = 0; b < w.nb; ++b) {
            if (b == f.body || (f.sector < 0 && b == -f.sector) || body[b].kind == CABLE || w.body[b].root < 0) continue;
            const Pose &other = s.pose[b];
            const BodyMesh &mesh = w.body[b];
            for (int j = f.first+lane; j < f.first+f.count; j += width) {
                const FingerNode &v = bank.point[j];
                const V p = t*(v.p+v.shape*q.x), local = inv(other,p);
                if (len2(local-mesh.c) > sq(mesh.r+.002f)) continue;
                const V mode = rot(t.q,v.shape);
                const V r = p-s.kin[f.body].x, arm = p-s.kin[b].x;
                const V u = at_v(s,e,f.body,r)+mode*q.y-at_v(s,e,b,arm);
                const float far = .00005f+len(u)*h;
                Touch touch[3];
                // A step can cross the whole interference on a short bevel.
                // Linearise at the free end of the step, then translate that
                // plane back to the current point for the impulse solver.
                const V predicted = local+irot(other.q,u*h);
                int count;
                if (f.sector == 1) {
                    // The ball centred on an exterior point with radius its
                    // distance to the mesh is empty. The certificate is in
                    // body coordinates, so neither a moving support nor
                    // resetting the simulation invalidates it.
                    Clearance &c = bank.clear[bank.stride*size_t(en)+j];
                    float free = c.radius-far;
                    if (c.body == b && free > 0 && len2(c.at-predicted) < sq(free)) continue;
                    count = int(bearing_touch(w,mesh.root,predicted,far,touch[0]));
                    if (!count && touch[0].sep > far)
                        c = {predicted, touch[0].sep-1e-7f, b};
                } else if (f.sector == 2) {
                    count = int(bearing_exit(w,mesh.root,predicted,irot(other.q,mode),far,touch[0]));
                } else if (f.sector < 0 || f.sector >= 3) {
                    // A preloaded spring can traverse its seat in a free
                    // predictor. Use the near side of the current surface,
                    // and reserve the velocity bound for the search radius.
                    count = int(bearing_touch(w,mesh.root,local,far,touch[0]));
                } else count = touching<true,true>(w,mesh.root,local,0,far,touch);
                if (!count) continue;
                int z = 0;
                for (int l = 1; l < count; ++l) if (touch[l].sep < touch[z].sep) z = l;
                V n = rot(other.q,touch[z].n);
                const float gap = touch[z].sep-((f.sector == 1 || f.sector == 2) ? h*dot(u,n) : 0.f);
                // Most restrictive predicted gap, in modal metres.
                const float score = (gap+h*dot(u,n))/((f.sector < 0 || f.sector >= 3) ? 1.f : fmaxf(fabsf(dot(n,mode)), .01f));
                if (score >= best) continue;
                order = b*f.count+j-f.first;
                best = score;
                row = {b,gap,sqrtf(f.mu*body[b].mu),n,mode,r,arm,v3(0)};
            }
        }
        const int mine = order;
        const unsigned mask = (0xffffffffu >> (32-width)) << (threadIdx.x%32-lane);
        for (int stride = width/2; stride; stride /= 2) {
            float other = __shfl_xor_sync(mask,best,stride,width);
            int id = __shfl_xor_sync(mask,order,stride,width);
            if (other < best || (other == best && id < order)) {
                best = other;
                order = id;
            }
        }
        if (!lane) bank.state[k] = q;
        if (mine == order && (row.b >= 0 || !lane)) {
            // A thin part between two loaded surfaces needs both sides
            // of the previous equilibrium, including its elastic contacts.
            if (f.sector >= 3 && row.b >= 0) {
                const auto &old = bank.load[k];
                if (old.b == row.b && dot(old.n,row.n) > .98f && row.gap < .00005f)
                    row.j = old.force*h;
            }
            bank.row[k] = row;
        }
    }
    meet();
}

__device__ __noinline__ void finger_move(const Shared &s, const SoftHere H, const EnvView &e, float h) {
    const Bank &b = H.o.bank;
    float2 *q = b.state+H.en*b.n;
    for (int i = threadIdx.x; i < b.n; i += THREADS) {
        const Finger &f = b.finger[i];
        if (f.sector >= 3) {
            const size_t k = size_t(H.en)*b.n+i;
            const Bearing &r = b.row[k];
            b.load[k] = {r.b, r.n, r.j/h};
        }
        if (f.sector < 0) q[i].x = e.dyn[-f.sector].angle;
        else if (amplitude(f,i) == i) q[i].x += h*q[i].y;
    }
    meet();
    for (int i = threadIdx.x; i < b.n; i += THREADS) {
        int j = amplitude(b.finger[i],i);
        if (j != i) q[i] = q[j];
    }
    meet();
    for (int i = threadIdx.x; i < H.o.n; i += THREADS) {
        const FingerNode &p = b.point[i];
        const int j = p.finger;
        V now = s.pose[b.finger[j].body]*(p.p+p.shape*q[j].x);
        H.v()[i] = f4((now-v3(H.x()[i]))/h);
        H.x()[i] = d3(now);
    }
    meet();
}
