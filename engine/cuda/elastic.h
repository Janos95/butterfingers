// Eliminate root velocities. In the linear solve the other nodes use
// velocities relative to the instantaneous rigid motion. This extension
// of the root motion costs no strain for a rigid translation or rotation.
D void place_roots(const Shared &s, const Soft &o, int en) {
    D3 *x = o.x+size_t(en)*o.n;
    for (int i = threadIdx.x; i < o.n; i += THREADS) if (o.parent[i] > 0) {
        const Pose t = s.pose[o.parent[i]];
        x[i] = d3(t.p)+rot(t.q, v3(o.anchor[i]));
    }
}
// The local strain can be orders of magnitude smaller than the rotation.
// Subtract rest edges before the first cast to float.
D D3 difference(D3 a, D3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
D double inner(D3 a, D3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
D D3 wedge(D3 a, D3 b) { return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
D D3 scaled_sum(D3 a, D3 b, double t) { return {a.x+t*b.x, a.y+t*b.y, a.z+t*b.z}; }
D M3 brick_frame(const Brick &b, const D3 *x, V *local) {
    D3 u{}, v{}, w{};
    for (int j = 1; j < 8; j++) {
        D3 e = difference(x[b.v[j]], x[b.v[0]]), g = b.grad[j];
        u = scaled_sum(u, e, g.x); v = scaled_sum(v, e, g.y); w = scaled_sum(w, e, g.z);
    }
    for (int j = 0; j < 8; j++) {
        D3 a = wedge(v, w), d = wedge(w, u), e = wedge(u, v);
        double det = inner(u, a);
        if (det < 1e-10) break;
        u = scaled_sum(u, difference(scaled_sum({}, a, 1/det), u), .5);
        v = scaled_sum(v, difference(scaled_sum({}, d, 1/det), v), .5);
        w = scaled_sum(w, difference(scaled_sum({}, e, 1/det), w), .5);
        if (fabs(det-1) < 1e-12 && fabs(inner(u,u)+inner(v,v)+inner(w,w)-3) < 1e-12) break;
    }
    for (int j = 1; j < 8; j++) {
        D3 e = difference(x[b.v[j]], x[b.v[0]]);
        local[j] = D3{inner(u,e), inner(v,e), inner(w,e)}-b.edge[j];
    }
    return {v3(u), v3(v), v3(w)};
}

// Replace the constant-strain response by P = mu(F-cof F)
// + (lambda+mu)(J-1) cof F in the corotating frame. Retain the
// incompatible modes for bending. The positive tangent follows the
// determinant gradient, matching the original stiffness at rest.
__device__ __noinline__ void rubber_frame(const Brick &b, const Stuff &m, V *local, bool ring) {
    D3 u{1,0,0}, v{0,1,0}, w{0,0,1};
    for (int j = 1; j < 8; j++) {
        const D3 e = d3(local[j]), g = b.grad[j];
        u = scaled_sum(u, e, g.x); v = scaled_sum(v, e, g.y); w = scaled_sum(w, e, g.z);
    }
    const D3 a = wedge(v,w), d = wedge(w,u), e = wedge(u,v);
    const double mu = m.shear, lam = m.both;
    const double pressure = (lam+mu)*(inner(a,u)-1)-mu;
    const float scale = sqrt(lam*b.rubber_volume);
    if (ring) {
        // For a skew increment [w]x of the corotated gradient, the
        // neo-Hookean second variation is 2 w' (mu I + pressure U) w.
        // Bound its positive part by a scalar using the row sums.
        const double stress = fmax(pressure*u.x+fabs(pressure*u.y)+fabs(pressure*u.z),
                              fmax(pressure*v.y+fabs(pressure*v.x)+fabs(pressure*v.z),
                                   pressure*w.z+fabs(pressure*w.x)+fabs(pressure*w.y)));
        local[16] = v3(float(.5*b.rubber_volume*fmax(mu+stress, 0.)), 0, 0);
    }
    V f[8];
    for (int i = 0; i < 8; i++) {
        const D3 g = b.grad[i];
        D3 co = scaled_sum(scaled_sum(scaled_sum({}, a, g.x), d, g.y), e, g.z);
        D3 ug = scaled_sum(scaled_sum(scaled_sum({}, u, g.x), v, g.y), w, g.z);
        // Remove 2 mu (U-I) g already in K, with U symmetric.
        D3 correction = scaled_sum(scaled_sum({}, scaled_sum(ug, g, -2), -mu), co, pressure);
        f[i] = v3(correction)*float(b.rubber_volume);
        for (int j = 1; j < 8; j++) f[i] += b.K[i][j]*local[j];
        local[8+i] = v3(co)*scale;
    }
    for (int i = 0; i < 8; i++) local[i] = f[i];
}

// Sum in incident element order. Differences avoid leaking translation into stiff modes.
template<bool start> D V brick_force(const Soft &o, const M3 *frame, int i, const V *local, const V *p, float h) {
    V force = v3(0);
    const float dt = h+o.stuff[o.node[i].stuff].slow;
    for (int k = o.bf[i]; k < o.bf[i+1]; k++) {
        const int l = o.bo[k]/8, a = o.bo[k]%8;
        const Brick &b = o.brick[l];
        M3 R = frame[l];
        const V *saved = local+o.stride()*l;
        if constexpr (start) if (b.rubber_volume) {
            force += times(R, saved[a])*h;
            continue;
        }
        V f = v3(0);
        float volume = 0; V spin = v3(0);
        for (int j = 1; j < 8; j++) {
            V u;
            if constexpr (start) u = saved[j];
            else u = (R*(p[b.v[j]]-p[b.v[0]]))*dt;
            f += b.K[a][j]*u;
            if constexpr (!start) if (b.rubber_volume) {
                volume += dot(saved[8+j], u);
                if (o.ring) spin += cross(v3(b.grad[j]), u);
            }
        }
        if constexpr (!start) if (b.rubber_volume) {
            f += saved[8+a]*volume;
            if (o.ring) f += cross(spin, v3(b.grad[a]))*saved[16].x;
        }
        force += times(R, f)*h;
    }
    return force;
}

// The rest inverse is shared across copies. Only the preconditioner uses
// it. Products still see current rotations, contacts and moving bodies.
__device__ __noinline__ float precondition(SoftShared &c, const SoftHere &H, const float4 *r, float4 *q) {
    const Soft &o = H.o;
    // Rotate the inverse with the part. Use one common frame per solid
    // so that rigid rotation of a thin beam does not mix bending and stretch.
    V *local = H.of(o.normal, o.n);  // normals are dead after soft_begin
    const M3 *frame = H.of(o.frame, o.nb);
    auto axes = [&](int first) { return frame[o.bo[o.bf[first]]/8]; };
    if (o.parent) for (int i = threadIdx.x; i < o.n; i += THREADS)
        if (o.ranges[i].y && o.parent[i]) local[i] = axes(o.ranges[i].x)*v3(r[i]);
    meet();
    float sum = 0;
    for (int i = threadIdx.x; i < o.n; i += THREADS) {
        int3 row = o.ranges[i];
        if (row.y) {
            V z = v3(0);
            for (int j = 0; j < row.y; j++)
                z += o.inverse[row.z+j*row.y+i-row.x]*(o.parent && o.parent[i] ? local[row.x+j] : v3(r[row.x+j]));
            if (o.parent && o.parent[i]) z = times(axes(row.x), z);
            q[i] = f4(z);
        }
        sum += dot(v3(r[i]), v3(q[i]));
    }
    return sum;
}
