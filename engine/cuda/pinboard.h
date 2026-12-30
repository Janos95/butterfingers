// Penetration of a stationary foam block through its top face. Only the
// exposed shaft uses this contact. The hub and the sides remain rigid.
struct InBoard {
    V tip, axis, normal;
    float depth, cosine, length;
    bool over;
};

D InBoard insertion(const Shared &s, const Needle &p) {
    const Pose T = s.pose[p.board], B = s.pose[p.body];
    V shaft = p.base-p.tip;
    V tip = B*p.tip, a = rot(B.q, unit(shaft)), n = rot(T.q, v3(0, 0, 1));
    const float d = p.half.z-dot(tip-T.p, n), c = dot(n, a);
    V entry = inv(T, tip+a*(d/fmaxf(c, 1e-6f)));
    bool over = c > 0 && d <= 2*p.half.z+1e-5f && fabsf(entry.x) < p.half.x && fabsf(entry.y) < p.half.y;
    return {tip, a, n, d, c, len(shaft), over};
}

__device__ __noinline__ void shaft_contacts(Shared &s, const Soft &o, Raw *raw, const Params &P) {
    int keep = 0;
    for (int j = 0; j < s.nraw; j++) {
        const Raw r = raw[j];
        const Pair &pair = PAIR(r.pair);
        bool shaft = false;
        for (int i = 0; i < o.npin; i++) {
            const Needle &p = o.pin[i];
            bool first = pair.a == p.body;
            if (!(first && pair.b == p.board) && !(pair.b == p.body && pair.a == p.board)) continue;
            const InBoard q = insertion(s, p);
            V x = first ? r.p : r.q;
            // An embedded shaft can be closer to the back face. The
            // backing constraint below acts on the point, from inside.
            V w = inv(s.pose[p.board], first ? r.q : r.p);
            shaft = q.over && dot(x-q.tip, q.axis) < q.length &&
                    fabsf(w.z) > p.half.z-1e-6f;
            break;
        }
        if (!shaft) raw[keep++] = r;
    }
    s.nraw = keep;
}

// Backward Euler springs and Coulomb insertion/extraction at the shaft.
// The board is static. Each needle is a free body with six coordinates.
D void needle_rows(WholeCtx &c, int i) {
    const Soft &o = *c.soft;
    const Needle &p = o.pin[i];
    Hole &hole = o.holes[c.en*o.npin+i];
    const InBoard q = insertion(*c.s,p);
    auto &rows = c.s->whole->mech.needle[i];
    for (auto &r : rows) r = {};
    if (!q.over || q.depth <= 0) hole = {};
    if (!q.over) return;
    if (!hole.open && q.depth >= p.pierce) {
        hole.open = 1;
        hole.slope = q.axis/q.cosine;
        hole.entry = q.tip+hole.slope*q.depth;
    }
    ext_add_edge(c.s->ext,p.body,p.body);
    const Kin &k = c.s->kin[p.body];
    const V arm = q.tip-k.x;
    auto row = [&](int slot, V r, V n, float offset, float stiffness, float lo, float hi) {
        const V t = cross(r,n);
        const float R = stiffness > 0 ? 1/(sq(c.h)*stiffness) : k.invm+dot(t,k.I*t);
        rows[slot] = {uint8_t(p.body),0,false,stiffness > 0,n,t,{},offset/c.h,R,lo,hi};
    };
    if (!hole.open) {
        row(0,arm,q.normal,-q.depth,p.film/p.pierce,0,INFINITY);
        return;
    }
    const float length = fminf(q.length,q.depth/q.cosine);
    V u,v;
    basis(q.axis,u,v);
    for (int a = 0; a < 2; ++a) {
        const float t = length*(a ? .788675135f : .211324865f);
        const V r = arm+q.axis*t;
        const V off = q.tip+q.axis*t-(hole.entry-hole.slope*(q.depth-q.cosine*t));
        const float stiffness = .5f*length*p.lateral;
        row(1+2*a,r,u,dot(off,u),stiffness,-INFINITY,INFINITY);
        row(2+2*a,r,v,dot(off,v),stiffness,-INFINITY,INFINITY);
    }
    row(0,arm,q.axis,0,0,-c.h*length*p.pull,c.h*length*p.insert);
    row(5,arm,q.normal,2*p.half.z-q.depth,0,0,INFINITY);
}
