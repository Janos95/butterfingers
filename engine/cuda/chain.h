// The five hinge constraints are three point velocities and two angular
// velocities. The common application point preserves angular momentum,
// even when the two pin positions have drifted apart.
D void chain_rows(WholeCtx &c, int i) {
    const Params &P = *c.p;
    const int a = P.chain+i, b = P.chain+(i+1)%P.nchain;
    const Pose x = c.s->pose[a], y = c.s->pose[b];
    const Kin &A = c.s->kin[a], &B = c.s->kin[b];
    const V end = v3(P.half_link,0,0);
    const V u = x*end, v = y*(-end), mid = (u+v)*.5f;
    const V za = rot(x.q,v3(0,0,1)), zb = rot(y.q,v3(0,0,1));
    V t, s;
    basis(len2(za+zb) < 1e-6f ? za : unit(za+zb),t,s);
    for (int k = 0; k < 5; ++k) {
        const V n = v3(k == 0,k == 1,k == 2), w = k == 3 ? t : k == 4 ? s : v3(0);
        const V ta = cross(mid-A.x,n)+w, tb = -cross(mid-B.x,n)-w;
        const float R = (A.invm+B.invm)*len2(n)+dot(ta,A.I*ta)+dot(tb,B.I*tb);
        const float bias = .2f*(dot(u-v,n)-dot(cross(za,zb),w))/c.h;
        c.s->whole->mech.pins[i][k] = {uint8_t(a),uint8_t(b),false,false,n,ta,tb,bias,R,-INFINITY,INFINITY};
    }
    ext_add_edge(c.s->ext,a,b);
}
