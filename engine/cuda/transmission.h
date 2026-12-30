// A gear links the reduced joint coordinates, not world spins. The
// coupled mass matrix already carries their shared parent inertia.
D void gear_rows(WholeCtx &c) {
    MechanismState &m = c.s->whole->mech;
    m.gears = 0;
    auto give = [&](const Body &b) { return b.tie ? c.e->tie[b.tie-1].free : b.invI.a.x; };
    for (int b = 1; b < c.nb; ++b) if (c.body[b].driver > 0) {
        const int a = c.body[b].driver;
        const Body &A = c.body[a], &B = c.body[b];
        const float r = B.ratio;
        const float error = (c.e->dyn[b].angle-B.rest)-r*(c.e->dyn[a].angle-A.rest);
        m.gear[m.gears++] = {uint8_t(a),uint8_t(b),true,false,v3(-r,1,0),{}, {},
                             .2f*error/c.h,give(B)+sq(r)*give(A),-INFINITY,INFINITY};
        ext_add_edge(c.s->ext,a,b);
    }
}
