int physics_nodes(Sim &s, float *x, bool set) {
    Physics &f = *s.phys;
    if (s.soft && !f.cord) return set ? int(cudaErrorInvalidValue) : soft_nodes(s, x, 0, s.batch);
    if (!f.cord) return 0;
    const int n = f.cable.n;
    std::vector<CableEnv> host(1);
    const int stride = n+(!set && s.soft ? soft_count(s) : 0);
    for (int e = 0; e < s.batch; e++) {
        CableEnv &c = host[0];
        if (set) {
            memset(&c, 0, sizeof c);
            for (int i = 0; i < n; i++) { const float *y = x+6*(size_t(e)*n+i); c.x[i] = v3(y[0], y[1], y[2]); c.v[i] = v3(y[3], y[4], y[5]); }
            CHECK(cudaMemcpy(f.cables+e, &c, sizeof c, cudaMemcpyHostToDevice));
        } else {
            CHECK(cudaMemcpy(&c, f.cables+e, offsetof(CableEnv, lam), cudaMemcpyDeviceToHost));
            for (int i = 0; i < n; i++) { float *y = x+6*(size_t(e)*stride+i); y[0] = c.x[i].x; y[1] = c.x[i].y; y[2] = c.x[i].z; y[3] = c.v[i].x; y[4] = c.v[i].y; y[5] = c.v[i].z; }
            if (s.soft) CHECK(soft_nodes(s, x+6*(size_t(e)*stride+n), e, e+1));
        }
    }
    return 0;
}
static int set_environment(Sim &s, const float *x, int env, Crowd &v) {
    Physics &f = *s.phys;
    std::vector<Pose> poses(s.w.nb);
    memset(&v, 0, sizeof v);
    for (List &l : v.list) l.n = -1;
    for (int b = 0; b < s.w.nb; b++) {
        const float *y = x+14*b;
        const Body &m = f.host[b];
        Pose p = {v3(y[0], y[1], y[2]), unit(Q{y[3], y[4], y[5], y[6]})};
        Dyn &d = v.dyn[b];
        d = {}; d.q = p.q; d.x = p*m.com; d.v = v3(y[7], y[8], y[9]); d.w = v3(y[10], y[11], y[12]);
        if (m.key < 0) v.dyn[0].angle = x[13];
        if (m.kind == HINGE) { d.angle = y[13]; d.x = m.pivot; d.q = turn(m.axis, d.angle-m.rest)*m.base; p = {m.pivot, d.q}; }
        if (m.kind == SLIDE) { d.angle = y[13]; d.x = m.pivot; d.q = m.base; p = {m.pivot+m.axis*d.angle, d.q}; }
        if (m.on) {
            const Pose &o = poses[m.on];
            if (m.tooth) v.click[m.tie-1] = ceilf((y[13]-m.rest)/m.tooth);
            d.angle = y[13]; p.q = m.slides ? o.q*m.base : o.q*turn(m.axis, d.angle-m.rest)*m.base; p.p = o*(m.pivot+(m.slides ? m.axis*d.angle : v3(0)));
            d.q = p.q; d.x = p*m.com;
        }
        if (m.kind == GRIPPER) {
            Grip &z = v.grip[m.hand];
            if (b == f.p.hand[m.hand]) { z.gap = y[13]; z.cmd = {p, y[13]}; } else p = {z.cmd.pose*(m.axis*z.gap), z.cmd.pose.q};
        }
        poses[b] = p;
    }
    return cudaMemcpy(s.poses+size_t(env)*s.w.nb, poses.data(), sizeof(Pose)*poses.size(), cudaMemcpyHostToDevice);
}

int physics_set(Sim &s, const float *x) {
    Physics &f = *s.phys;
    auto v = std::make_unique<Crowd>();
    for (int e = 0; e < s.batch; e++) {
        CHECK(set_environment(s, x+14*size_t(e)*s.w.nb, e, *v));
        CHECK(cudaMemset(f.env[e].owe, 0, sizeof(f.env[e].owe)));
        CHECK(cudaMemset(&f.env[e].whole.n, 0, sizeof(int)));
        CHECK(cudaMemcpy(f.env+e, v.get(), sizeof(Crowd), cudaMemcpyHostToDevice));
    }
    return 0;
}

static void unpack_state(const Physics &f, int nb, const char *head, const Pose *poses, float *x, float *diag) {
    const Crowd &v = *(const Crowd *)head;
    for (int b = 0; b < nb; b++) {
        float *y = x+14*b;
        const Body &m = f.host[b];
        const Dyn &d = v.dyn[m.kind == GRIPPER ? f.p.hand[m.hand] : b];
        const Pose &p = poses[b];
        const float z[14] = {p.p.x, p.p.y, p.p.z, p.q.x, p.q.y, p.q.z, p.q.w, d.v.x, d.v.y, d.v.z, d.w.x, d.w.y, d.w.z,
                             m.kind == GRIPPER ? v.grip[m.hand].gap : d.angle};
        for (int i = 0; i < 14; i++) y[i] = z[i];
    }
    for (int i = 0; i < 8; i++) diag[i] = v.diag.v[i];
}

extern "C" int mesh_residuals(Sim *s, float *out) {
    Work work;
    const size_t row = sizeof(Diag::peak);
    return fail(cudaMemcpy2D(out, row, s->phys->env[0].diag.peak, sizeof(CrowdEnv), row, s->batch, cudaMemcpyDeviceToHost));
}

int physics_get(Sim &s, float *x, float *diag) {
    Physics &f = *s.phys;
    std::vector<Pose> poses(size_t(s.batch)*s.w.nb);
    std::vector<char> head(HEAD*s.batch);
    CHECK(cudaMemcpy2D(head.data(), HEAD, f.env, sizeof(CrowdEnv), HEAD, s.batch, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(poses.data(), s.poses, sizeof(Pose)*poses.size(), cudaMemcpyDeviceToHost));
    for (int e = 0; e < s.batch; e++) {
        const Pose *p = &poses[size_t(e)*s.w.nb]; float *y = x+14*size_t(s.w.nb)*e;
        unpack_state(f, s.w.nb, head.data()+HEAD*e, p, y, diag+8*e);
    }
    return 0;
}

int physics_contacts(Sim &s, int env, float *out, int *count) {
    Physics &f = *s.phys;
    std::vector<Pose> poses(s.w.nb);
    CHECK(cudaMemcpy(poses.data(), s.poses+size_t(env)*s.w.nb, sizeof(Pose)*s.w.nb, cudaMemcpyDeviceToHost));
    auto tell = [&](const auto &v) {
        *count = v.nrow;
        for (int i = 0; i < v.nrow; i++) {
            const Warm &w = v.warm[i];
            const Pair &p = f.pairs[w.pair];
            V x = poses[p.a]*w.la;
            const float z[13] = {float(p.a), float(p.b), x.x, x.y, x.z, w.n.x, w.n.y, w.n.z, w.jn, w.t.x, w.t.y, w.t.z, w.sep};
            for (int k = 0; k < 13; k++) out[13*i+k] = z[k];
        }
        return 0;
    };
    auto v = std::make_unique<Crowd>();
    CHECK(cudaMemcpy(v.get(), f.env+env, sizeof *v, cudaMemcpyDeviceToHost));
    return tell(*v);
}

int physics_crowd(Sim &s, int env, float *out, float *at, int *count, int *places) {
    Physics &f = *s.phys;
    std::vector<List> list(std::max(f.npass, 1));
    CHECK(cudaMemcpy(list.data(), f.env[env].list, sizeof(List)*f.npass, cudaMemcpyDeviceToHost));
    std::vector<Pass> pass(f.npass);
    CHECK(cudaMemcpy(pass.data(), f.pass, sizeof(Pass)*f.npass, cudaMemcpyDeviceToHost));
    int most = -1;
    *count = f.npass; *places = 0;
    for (int p = 0; p < f.npass; p++) {
        out[3*p] = pass[p].a; out[3*p+1] = pass[p].b; out[3*p+2] = max(list[p].n, 0);
        if (list[p].n > 0 && (most < 0 || list[p].n > list[most].n)) most = p;
    }
    if (most < 0) return 0;
    const int n = list[most].n;
    std::vector<Item> item(n);
    CHECK(cudaMemcpy(item.data(), f.items+size_t(env)*f.nitem+pass[most].item0, sizeof(Item)*n, cudaMemcpyDeviceToHost));
    Pose pose;
    CHECK(cudaMemcpy(&pose, s.poses+size_t(env)*s.w.nb+pass[most].a, sizeof(Pose), cudaMemcpyDeviceToHost));
    for (int k = 0; k < min(n, 64); k++) {
        const int id = item[size_t(k)*n/min(n, 64)].id;
        V x;
        if (id >= 0) { Vert y; CHECK(cudaMemcpy(&y, s.w.vert+id, sizeof y, cudaMemcpyDeviceToHost)); x = y.p; }
        else { Edge y; CHECK(cudaMemcpy(&y, s.w.edge+~id, sizeof y, cudaMemcpyDeviceToHost)); x = (y.a+y.b)*.5f; }
        x = pose*x;
        at[3*k] = x.x; at[3*k+1] = x.y; at[3*k+2] = x.z; ++*places;
    }
    return 0;
}
