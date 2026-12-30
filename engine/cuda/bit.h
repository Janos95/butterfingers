// Press-to-run screwdriver. The hinge impulse is internal to the driver
// and rotor. Only their ordinary mesh contacts can turn a screw.
__device__ __noinline__ void bit_pressure(const Shared &s, const Body &m, EnvView &e, float h) {
    const Tie &z = e.tie[m.tie-1];
    bool touching = false;
    float pressure = 0;
    for (int i=0; i<s.nrow; ++i) {
        const Row &r = s.row[i];
        if (r.a != z.body && r.b != z.body) continue;
        touching |= r.jn > 0;
        V j = r.n*r.jn+r.t*r.jt+cross(r.n,r.t)*r.js;
        pressure += (r.a == z.body ? 1.f : -1.f)*dot(z.sw,j);
    }
    // Average over the pressure switch response time, not each
    // intermediate impulse in a solver sweep. Open when separated.
    float &load = e.motor[m.tie-1];
    load = touching ? load+(pressure/(h*m.trigger)-load)*h/(.002f+h) : 0;
}
