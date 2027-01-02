namespace {
D void refresh_bodies(Shared &s, const Body *body, const EnvView &e, const Params &P, int nb) {
    for (int b = threadIdx.x; b < nb; b += THREADS) {
        const Body &m = body[b];
        Kin &k = s.kin[b];
        k.axis = v3(0); k.invg = 0;
        if (m.kind == STATIC || m.kind == CABLE) { k = {}; s.pose[b] = m.kind == STATIC && b ? Pose{e.dyn[b].x, e.dyn[b].q} : Pose{v3(0), {0, 0, 0, 1}}; continue; }
        int d = m.kind == GRIPPER ? P.hand[m.hand] : b;
        const Dyn &x = e.dyn[d];
        k.x = x.x; k.v = x.v; k.w = x.w;
        if (m.kind == SLIDE) { k.invm = 0; k.I = {}; k.axis = m.axis; k.invg = m.invI.a.x; s.pose[b] = {m.pivot+m.axis*x.angle, x.q}; continue; }
        if (m.kind == HINGE) { k.invm = 0; k.I = outer(m.axis, m.invI.a.x); s.pose[b] = {m.pivot, x.q}; continue; }
        k.invm = body[d].invm; k.I = rotated(body[d].invI, x.q);
        s.pose[b] = {x.x-rot(x.q, body[d].com), x.q};
        if (m.kind == GRIPPER && b != d) {
            k.axis = rot(x.q, m.axis); k.invg = P.invm_gap;
            s.pose[b].p += k.axis*e.grip[m.hand].gap;
        }
    }
}

D bool check_broken(Shared &s, int en, const Body *body, EnvView &e, const Pose *poses, const Params &P, int nb, const Cord *cord, const V *cable_x) {
    const int tid = threadIdx.x;
    auto sound = [](V p) { return len2(p) < 1e4f; };
    bool bad = false;
    for (int b = tid; b < nb; b += THREADS) { const Q q = s.pose[b].q; bad |= !(sound(s.pose[b].p) && fabsf(q.x)+fabsf(q.y)+fabsf(q.z)+fabsf(q.w) < 3); }
    if (cord && cable_x) for (int i = tid; i < cord->n; i += THREADS) bad |= !sound(cable_x[i]);
    sync128();
    if (bad) atomicOr(&s.overflow, BROKEN);
    sync128();
    if (!(s.overflow&BROKEN)) return false;
    for (int b = tid; b < nb; b += THREADS) {
        const Pose &t = poses[size_t(en)*nb+b]; Dyn &d = e.dyn[b];
        d.x = t*body[b].com; d.q = t.q; d.v = d.w = v3(0);
        if (!(fabsf(d.angle) < 1e4f)) d.angle = 0;
    }
    ONCE {
        for (int g = 0; g < P.nhand; g++) { Grip &z = e.grip[g]; if (!(fabsf(z.gap) < 1)) z.gap = 0; z.gapv = 0; }
        for (float &v : e.diag->v) v = 0;
        e.diag->v[OVERFLOW_] = s.overflow&~(1<<30); *e.broken = 1;
    }
    sync128();
    return true;
}

D void carried_links(Shared &s, const Body *body, const EnvView &e, const Params &P) {
    const Servo *servo = s.u.turn.servo;
    for (int g = 0; g < P.nhand; g++) {
        float l = len(s.hv[g]), cap = RUSH+len(servo[g].goalv); if (l > cap) s.hv[g] = s.hv[g]*(cap/l);
        l = len(s.hw[g]); cap = WHIRL+len(servo[g].goalw); if (l > cap) s.hw[g] = s.hw[g]*(cap/l);
    }
    for (int g = 0; g < P.nlink/LINKS; g++) {
        float most = 0;
        for (int i = LINKS*g+1; i < LINKS*(g+1); i++) if (body[P.link[i]].hand) {
            const Ride &z = e.arm[g].ride[body[P.link[i]].hand-1-g*8]; Kin &k = s.kin[P.link[i]];
            k.v = z.vv*s.hv[g]+z.vw*s.hw[g]+z.sv*s.swing[g]; k.w = z.wv*s.hv[g]+z.ww*s.hw[g]+z.sw*s.swing[g];
            most = fmaxf(most, len(k.v));
        }
        const float cap = WHIP+len(servo[g].goalv);
        if (P.nlink && most > cap) {
            s.hv[g] = s.hv[g]*(cap/most); s.hw[g] = s.hw[g]*(cap/most); s.swing[g] *= cap/most;
            for (int i = LINKS*g+1; i < LINKS*(g+1); i++) if (body[P.link[i]].hand) { Kin &k = s.kin[P.link[i]]; k.v = k.v*(cap/most); k.w = k.w*(cap/most); }
        }
    }
}
}

__device__ __noinline__ TickCtx tick_begin_dev(Shared &s, int en, const World &w, const Body *body, EnvView &e, const Target *goals, const Params &P, const Cord *cord, CableEnv *cables, int refinement) {
    TickCtx ctx{};
    if (goals[0].gap < -1 || *e.broken) return ctx;
    const int tid = threadIdx.x, nb = w.nb;
    ctx.substeps = P.substeps*refinement;
    ctx.searches = *e.fine ? ctx.substeps : P.searches*refinement;
    ctx.every = ctx.substeps/ctx.searches;
    ctx.h = P.dt/ctx.substeps;
    ctx.ok = true;
    for (int b = tid; b < nb; b += THREADS) { s.bkind[b] = uint8_t(body[b].kind); s.bhand[b] = uint8_t(body[b].hand); }
    ONCE {
        s.overflow = 0; s.deep = *e.deep > 0;
        s.nrow = *e.nrow;
        for (float &v : s.aim) v = 0;
        for (int i = 0; i < 8; i++) e.diag->v[i] = 0;
        for (int g = 0; g < P.nhand; g++) {
            const Target from_ = e.grip[g].cmd; Target to_ = goals[g];
            V d = to_.pose.p-from_.pose.p; float l = len(d), m = P.max_lin*P.dt;
            if (l > m) to_.pose.p = from_.pose.p+d*(m/l);
            Q r = to_.pose.q*conj(from_.pose.q);
            if (r.w < 0) r = {-r.x, -r.y, -r.z, -r.w};
            float a = 2*atan2f(len(v3(r.x, r.y, r.z)), r.w); m = P.max_ang*P.dt;
            if (a > m) to_.pose.q = unit(turn(unit(v3(r.x, r.y, r.z)), m)*from_.pose.q);
            to_.gap = clamp(to_.gap, 0, P.max_gap);
            to_.gap = from_.gap+clamp(to_.gap-from_.gap, -P.max_jaw*P.dt, P.max_jaw*P.dt);
            s.from[g] = from_; s.to[g] = to_;
            Q dq = to_.pose.q*conj(from_.pose.q);
            if (dq.w < 0) dq = {-dq.x, -dq.y, -dq.z, -dq.w};
            float da = 2*atan2f(len(v3(dq.x, dq.y, dq.z)), dq.w);
            s.hand_da[g] = da;
            s.hand_ax[g] = da > 1e-7f ? unit(v3(dq.x, dq.y, dq.z)) : v3(0, 0, 1);
        }
        auto soft0 = [&](float hz, float zeta, float &bias, float &ms, float &is) {
            float o = 6.2831853f*hz, a = 2*zeta+ctx.h*o, c = ctx.h*o*a;
            bias = o/a; is = 1/(1+c); ms = c*is;
        };
        soft0(P.servo_hz, 1, s.bs, s.ms, s.is);
        s.bw = s.bs; s.mw = s.ms; s.iw = s.is;
        soft0(sqrtf(P.gap_k*P.invm_gap)/6.2831853f, 1, s.bg, s.mg, s.ig);
        soft0(P.contact_hz, P.contact_zeta, s.bc, s.mc, s.ic);
        for (int g = 0; g < P.nlink/LINKS; g++) arm_setup(s, body, e, goals, P, g);
    }
    sync128();
    refresh_bodies(s, body, e, P, nb);
    sync128();
    return ctx;
}

__device__ __noinline__ bool tick_search_dev(Shared &s, int en, const World &w, const Body *body, const Pass *pass, int npass, EnvView &e, Pose *poses, Raw *raw, Job *work, Item *items,
                                             const Params &P, const uint8_t *tri_cmask, const uint8_t *node_cmask, const Soft *soft_all, int sub, int searches, bool roll, const Cord *cord, const V *cable_x, float &reach) {
    const int tid = threadIdx.x, nb = w.nb;
    sync128();
    if (check_broken(s, en, body, e, poses, P, nb, cord, cable_x)) return false;
    {
        float fast = 0, hand[MAX_HAND];
        for (int g = 0; g < P.nhand; g++) {
            float v = fmaxf(len(e.dyn[P.hand[g]].v), len(s.to[g].pose.p-s.from[g].pose.p)/P.dt);
            float jaw = fmaxf(fabsf(e.grip[g].gapv), fabsf(s.to[g].gap-s.from[g].gap)/P.dt);
            hand[g] = v+len(e.dyn[P.hand[g]].w)*.25f+.5f*jaw;
            if (cord) fast = fmaxf(fast, hand[g]);
        }
        for (int b = tid; b < nb; b += THREADS) {
            const uint8_t bk = s.bkind[b];
            s.quick[b] = bk == STATIC || bk == CABLE ? 0.f : bk == GRIPPER ? hand[s.bhand[b]] : len(e.dyn[b].v)+len(e.dyn[b].w)*w.body[b].r;
        }
        if (cord) {
            sync128();
            float other = 0;
            for (int b = 0; b < nb; b++) if (s.bkind[b] == FREE) other = fmaxf(other, s.quick[b]);
            reach = fminf(.0005f+1.2f*P.dt/searches*(fast+other), .95f*SKIN);
        }
    }
    rigid_search_phase(s, w, body, pass, npass, e, poses+size_t(en)*nb, raw, work, items, P, tri_cmask, node_cmask, soft_all, sub, searches, roll);
    return true;
}

__device__ __noinline__ void tick_substep_prep_dev(Shared &s, const World &w, const Body *body, EnvView &e, const Params &P, int sub, int substeps, float h, bool tied) {
    const int tid = threadIdx.x, nb = w.nb;
    Servo *servo = s.u.turn.servo;
    if (tied) { sync128(); tie_setup(s, body, e, nb); }
    auto soft_coeff = [&](float hz, float zeta, float &bias, float &ms, float &is) {
        float o = 6.2831853f*hz, a = 2*zeta+h*o, c = h*o*a;
        bias = o/a; is = 1/(1+c); ms = c*is;
    };
    sync128();
    for (int i = tid; i < s.nrow; i += THREADS) {
        Row &r = s.row[i]; const RowMeta &m = e.meta[i];
        const Kin &A = s.kin[r.a], &B = s.kin[r.b];
        V pa = s.pose[r.a]*m.la, pb = s.pose[r.b]*m.lb;
        V mid = (pa+pb)*.5f;
        float sep = dot(pa-pb, r.n);
        r.ra = mid-A.x; r.rb = mid-B.x; e.meta[i].sep = sep;
        auto k = [&](V n) {
            if (tied && (body[r.a].tie || body[r.b].tie)) {
                auto own = [&](int b, const Kin &K, V p) { const V x = cross(p, n); return body[b].tie ? ease(e.tie[body[b].tie-1], n, x) : K.invm+dot(x, K.I*x)+sq(dot(K.axis, n))*K.invg+yields_v(s, e, P, b, p, n); };
                return 1/fmaxf(own(r.a, A, r.ra)+own(r.b, B, r.rb), 1e-9f);
            }
            return mass(A, B, r.ra, r.rb, n, yields_v(s, e, P, r.a, r.ra, n)+yields_v(s, e, P, r.b, r.rb, n));
        };
        r.kn = k(r.n); r.kt = k(r.t); r.ks = k(cross(r.n, r.t));
        auto palm = [&](int b) { return s.bkind[b] == GRIPPER && b == P.hand[s.bhand[b]]; };
        const bool pad = !palm(r.a) && !palm(r.b) && (s.bkind[r.a] == GRIPPER || s.bkind[r.b] == GRIPPER);
        float b_rate, rms, ris;
        r.pad = pad;
        const float spring = sqrtf((pad ? PAD : P.contact_k)/fmaxf(r.kn, 1e-6f))/6.2831853f;
        bool stiff = false;
        if (tied) for (int b : {int(r.a), int(r.b)}) if (body[b].on) stiff |= e.tie[body[b].tie-1].held;
        soft_coeff(stiff ? spring : fmaxf(pad ? P.pad_hz : P.contact_hz, spring), P.contact_zeta, b_rate, rms, ris);
        if (!pad) b_rate *= s.deep ? BACK_STACK : BACK;
        r.bias = sep > 0 ? sep/h : fmaxf(b_rate*fminf(0, sep+P.slop), -P.max_push);
        r.ms = sep > 0 ? 1.f : rms;
    }
    for (int b = 1+tid; b < nb; b += THREADS) {
        const Body &m = body[b];
        if (m.kind == FREE) s.kin[b].v += P.gravity*h;
        else if (m.kind == HINGE || m.kind == SLIDE) {
            V weight = P.gravity*(1/m.invm);
            float force = m.kind == SLIDE ? dot(m.axis, weight) : dot(m.axis, cross(rot(e.dyn[b].q, m.com), weight));
            force += m.stiffness*(m.spring-e.dyn[b].angle);
            (m.kind == SLIDE ? s.kin[b].v : s.kin[b].w) += m.axis*(force*m.invI.a.x*h);
            e.dyn[b].jf = e.dyn[b].jl = 0;
        }
    }
    sync128();
    if (tied) tie_go(s, body, e, nb, h);
    ONCE {
        for (int g = 0; g < P.nhand; g++) { s.hv[g] = s.kin[P.hand[g]].v; s.hw[g] = s.kin[P.hand[g]].w; s.gapv[g] = e.grip[g].gapv; }
        float f0 = float(sub)/substeps;
        for (int g = 0; g < P.nhand; g++) {
            const int hand = P.hand[g];
            const Dyn &H = e.dyn[hand]; const Target &A = s.from[g], &B = s.to[g]; Servo &z = servo[g];
            const float da = s.hand_da[g];
            const V ax = s.hand_ax[g];
            Q goalq = turn(ax, da*f0)*A.pose.q;
            z.goalw = ax*(da/P.dt);
            z.goalv = (B.pose.p-A.pose.p)/P.dt+cross(z.goalw, rot(goalq, body[hand].com));
            Q qe = goalq*conj(H.q);
            if (qe.w < 0) qe = {-qe.x, -qe.y, -qe.z, -qe.w};
            z.ex = lerp(A.pose.p, B.pose.p, f0)+rot(goalq, body[hand].com)-H.x; z.ew = v3(qe.x, qe.y, qe.z)*2;
            z.gapgoal = A.gap+(B.gap-A.gap)*f0; z.gapspeed = (B.gap-A.gap)/P.dt;
            z.m = 1/body[hand].invm; z.I = rotated(body[hand].I, H.q);
        }
        auto &u = s.u.turn;
        for (int g = 0; g < MAX_HAND; g++) u.met[g] = 0;
        for (int g = 0; g < P.nlink/LINKS; g++) {
            const ArmEnv &a = e.arm[g]; const Kin &k = s.kin[P.hand[g]];
            for (int i = 0; i < 7; i++) u.arm_iv[g][i] = len2(a.by[i])*k.invm+dot(a.turn[i], k.I*a.turn[i])+sq(a.null[i])/ELBOW;
        }
    }
    sync128();
}

__device__ __noinline__ void tick_substep_warm_dev(Shared &s, const Body *body, EnvView &e, const Params &P, bool roll, bool tied) {
    const int tid = threadIdx.x, nb = s.ctx.nb;
    const Servo *servo = s.u.turn.servo;
    auto give = [&](int b, V r, V j, V m) {
        if (tied && body[b].tie) { shove(s, body, e, b, j, cross(r, j)+m); return; }
        give_v(s, e, P, b, r, j, m);
    };
    auto bend = [&](int g, int i, float j) {
        if (j == 0) return;
        const ArmEnv &a = e.arm[g]; const Kin &k = s.kin[P.hand[g]];
        s.hv[g] += a.by[i]*(j*k.invm); s.hw[g] += k.I*a.turn[i]*j; s.swing[g] += a.null[i]*j/ELBOW;
    };
    ONCE {
        for (int g = 0; g < P.nhand; g++) {
            Grip &z = e.grip[g];
            s.hv[g] += z.js*(1/servo[g].m); s.hw[g] += s.kin[P.hand[g]].I*z.jw; s.gapv[g] += z.jg*P.invm_gap;
        }
        for (int g = 0; g < P.nlink/LINKS; g++) s.swing[g] += e.arm[g].push/ELBOW;
        for (int g = 0; g < P.nlink/LINKS; g++) for (int i = 0; i < 7; i++) bend(g, i, e.arm[g].end[i]);
    }
    if (s.nrow > 0) {
        // Compute per-row impulses in parallel, sum net wrench per body in exact row order (zero float atomics),
        // then apply once per body so tied chains call shove() once per body instead of once per contact.
        Whole &W = *s.whole;
        uint16_t *ab = (uint16_t *)W.ocache;
        for (int i = tid; i < s.nrow; i += THREADS) {
            const Row &r = s.row[i];
            const V m = r.n*r.spin+(roll ? e.turn[i] : v3(0));
            const bool active = r.jn != 0 || r.jt != 0 || r.js != 0 || len2(m) > 0;
            ab[i] = active ? uint16_t(r.a | (r.b << 8)) : 0;
            if (active) { W.other[0][i] = r.n*r.jn+r.t*r.jt+cross(r.n, r.t)*r.js; W.other[1][i] = m; }
        }
        sync128();
        for (int b = 1+tid; b < nb; b += THREADS) {
            V f = v3(0), tau = v3(0);
            if (s.bkind[b] != STATIC) {
                for (int i = 0; i < s.nrow; i++) {
                    const uint16_t p = ab[i];
                    if (!p) continue;
                    const int a = p&255, c = p>>8;
                    if (a == b) { const V j = W.other[0][i]; f += j; tau += cross(s.row[i].ra, j)+W.other[1][i]; }
                    if (c == b) { const V j = W.other[0][i]; f -= j; tau -= cross(s.row[i].rb, j)+W.other[1][i]; }
                }
            }
            const bool own = s.bkind[b] != GRIPPER && s.bkind[b] != LINK && !(tied && body[b].tie);
            if (own) {
                if (len2(f) > 0 || len2(tau) > 0) give_v(s, e, P, b, v3(0), f, tau);
            } else {
                W.r[b][0] = f.x; W.r[b][1] = f.y; W.r[b][2] = f.z;
                W.r[b][3] = tau.x; W.r[b][4] = tau.y; W.r[b][5] = tau.z;
            }
        }
        sync128();
        ONCE for (int b = 1; b < nb; b++) {
            const bool shared = s.bkind[b] == GRIPPER || s.bkind[b] == LINK || (tied && body[b].tie);
            if (!shared) continue;
            const V f = v3(W.r[b][0], W.r[b][1], W.r[b][2]), tau = v3(W.r[b][3], W.r[b][4], W.r[b][5]);
            if (len2(f) > 0 || len2(tau) > 0) give(b, v3(0), f, tau);
        }
    }
    sync128();
}

__device__ __noinline__ void tick_integrate_dev(Shared &s, const World &w, const Body *body, EnvView &e, const Params &P, float h, bool tied) {
    const int tid = threadIdx.x, nb = w.nb;
    auto rate = [&](int g, int i) { const ArmEnv &a = e.arm[g]; return dot(a.by[i], s.hv[g])+dot(a.turn[i], s.hw[g])+a.null[i]*s.swing[g]; };
    auto follow = [&](int b) {
        const Body &m = body[b], &p = body[m.on]; Dyn &d = e.dyn[b]; const Dyn &o = e.dyn[m.on]; const Tie &z = e.tie[m.tie-1];
        const float give = m.slides ? .005f : .05f, to = d.angle+joint_speed(s, z, e.tie+m.root-1)*h;
        d.angle = m.stall ? to : clamp(to, fminf(d.angle, m.lo-give), fmaxf(d.angle, m.hi+give));
        if (d.angle != to) shove(s, body, e, b, v3(0), v3(0), -joint_speed(s, z, e.tie+m.root-1)/z.free);
        const V at = p.kind == HINGE ? p.pivot : p.kind == SLIDE ? p.pivot+p.axis*o.angle : o.x-rot(o.q, p.com);
        d.q = unit(o.q*turn(m.axis, m.slides ? 0 : d.angle-m.rest)*m.base);
        d.x = at+rot(o.q, m.slides ? m.pivot+m.axis*d.angle : m.pivot)+rot(d.q, m.com);
    };
    ONCE {
        carried_links(s, body, e, P);
        for (int g = 0; g < P.nlink/LINKS; g++) e.arm[g].turned += s.swing[g]*h;
        for (int g = 0; g < P.nlink/LINKS; g++) for (int i = 0; i < 7; i++) e.arm[g].gone[i] += rate(g, i)*h;
        for (int g = 0; g < P.nhand; g++) e.grip[g].gap += s.gapv[g]*h;
    }
    sync128();
    for (int b = 1+tid; b < nb; b += THREADS) {
        Dyn &d = e.dyn[b];
        const Body &m = body[b];
        if (tied && m.on) continue;
        if (m.kind == FREE || m.kind == LINK) { d.x += s.kin[b].v*h; d.q = unit(expmap(s.kin[b].w*h)*d.q); }
        else if ((m.kind == HINGE || m.kind == SLIDE) && !m.endless) {
            V &vel = m.kind == HINGE ? s.kin[b].w : s.kin[b].v;
            const float most = m.kind == HINGE ? 8/(len(w.body[b].c)+w.body[b].r) : 8.f, sp = dot(vel, m.axis), give_s = m.kind == HINGE ? .05f : .005f;
            if (fabsf(sp) > most) vel = vel*(most/fabsf(sp));
            const float to = d.angle+dot(vel, m.axis)*h;
            d.angle = clamp(to, fminf(d.angle, m.lo-give_s), fmaxf(d.angle, m.hi+give_s));
            if (d.angle != to) vel = v3(0);
            if (m.kind == HINGE) d.q = turn(m.axis, d.angle-m.rest)*m.base;
        }
        else if (m.kind == GRIPPER && b == P.hand[m.hand]) { d.x += s.hv[m.hand]*h; d.q = unit(expmap(s.hw[m.hand]*h)*d.q); }
    }
    if (tied) {
        sync128();
        for (int r = 1+tid; r < nb; r += THREADS) if (body[r].tie && body[r].tie == body[r].root) {
            const Tie *z = e.tie+body[r].root-1;
            for (int i = 0; i < body[r].many; i++) if (body[z[i].body].on) follow(z[i].body);
        }
        sync128();
        ONCE for (int b = 1; b < nb; b++) if (body[b].key < 0) track_cam_dev(body[b], e, e.dyn[b].angle);
    }
}

__device__ __noinline__ void tick_substep_diag_dev(Shared &s, const World &w, const Body *body, EnvView &e, const Params &P, const Cord *cord, const CableEnv *cables, int en, int substeps, float h, bool tied) {
    const int tid = threadIdx.x, lane = tid&(WARP-1), warp = tid>>WARP_SHIFT, nb = w.nb;
    if (tied) for (int b = 1+tid; b < nb; b += THREADS) if (body[b].on) {
        if (body[b].stall) bit_pressure_dev(s, body[b], e, h);
        else if (b != P.reel && !body[b].driver && !body[b].tooth) hold_on_dev(s, body, e, b, h);
    }
    ONCE {
        carried_links(s, body, e, P);
        for (int g = 0; g < P.nhand; g++) { e.grip[g].gapv = s.gapv[g]; e.diag->v[ARM] = fmaxf(e.diag->v[ARM], len(e.grip[g].js)/h); }
        float cpinch = 0;
        if (cord) {
            const CableEnv &c = cables[en];
            for (int k = 0; k < c.nrow; k++) {
                const CRow &r = c.row[k];
                e.diag->v[CABLE_DEEP] = fminf(e.diag->v[CABLE_DEEP], r.sep);
                if (r.j < 0 && body[r.b].kind == GRIPPER) cpinch += r.jn/h;
            }
        }
        s.said[1][0][0] = cpinch;
    }
    sync128();
    for (int b = 1+tid; b < nb; b += THREADS) { Dyn &d = e.dyn[b]; int g = s.bhand[b]; bool own = s.bkind[b] == GRIPPER; d.v = own ? s.hv[g] : s.kin[b].v; d.w = own ? s.hw[g] : s.kin[b].w; }
    float deep = 1e30f, cnt = 0, pinch = 0, bump = 0;
    const float inv_h = 1/h, inv_sub = 1.f/substeps;
    for (int i = tid; i < s.nrow; i += THREADS) {
        const Row &r = s.row[i];
        deep = fminf(deep, e.meta[i].sep);
        if (r.jn > 0) cnt += inv_sub;
        const bool ga = s.bkind[r.a] == GRIPPER, gb = s.bkind[r.b] == GRIPPER;
        if (ga) { if (s.bkind[r.b] == FREE) pinch += r.jn*inv_h; else bump = fmaxf(bump, r.jn*inv_h); }
        if (gb) { if (s.bkind[r.a] == FREE) pinch += r.jn*inv_h; else bump = fmaxf(bump, r.jn*inv_h); }
    }
    for (int o = WARP>>1; o; o >>= 1) {
        deep = fminf(deep, __shfl_down_sync(~0u, deep, o));
        cnt += __shfl_down_sync(~0u, cnt, o);
        pinch += __shfl_down_sync(~0u, pinch, o);
        bump = fmaxf(bump, __shfl_down_sync(~0u, bump, o));
    }
    if (!lane) { s.said[0][warp][0] = deep; s.said[0][warp][1] = cnt; s.said[0][warp][2] = pinch; s.said[0][warp][3] = bump; }
    sync128();
    ONCE {
        float d0 = e.diag->v[DEEPEST], c0 = e.diag->v[CONTACTS], p0 = s.said[1][0][0], b0 = e.diag->v[BUMP];
        for (int q = 0; q < WARPS; q++) {
            d0 = fminf(d0, s.said[0][q][0]); c0 += s.said[0][q][1]; p0 += s.said[0][q][2]; b0 = fmaxf(b0, s.said[0][q][3]);
        }
        e.diag->v[DEEPEST] = d0; e.diag->v[CONTACTS] = c0; e.diag->v[PINCH] = fmaxf(e.diag->v[PINCH], p0); e.diag->v[BUMP] = b0;
    }
    refresh_bodies(s, body, e, P, nb);
    sync128();
}

__device__ __noinline__ void tick_end_dev(Shared &s, int en, const World &w, const Body *body, EnvView &e, Pose *poses, const Params &P, const Cord *cord, const V *cable_x, CableEnv *cables, const Soft *soft_all) {
    const int tid = threadIdx.x, nb = w.nb;
    sync128();
    if (check_broken(s, en, body, e, poses, P, nb, cord, cable_x)) return;
    for (int i = tid; i < s.nrow; i += THREADS) {
        const Row &r = s.row[i]; const RowMeta &m = e.meta[i];
        e.warm[i] = {m.la, r.n, r.t*r.jt+cross(r.n, r.t)*r.js, r.jn, m.pair, m.key, m.sep, r.spin};
    }
    sync128();
    bool tight = false;
    int goes = 0;
    for (int g = 0; g < P.nhand; g++) if (len2(s.to[g].pose.p-s.from[g].pose.p) > 0 || s.hand_da[g] > 1e-6f || s.to[g].gap != s.from[g].gap) goes |= 1<<g;
    const bool all = goes == (1<<P.nhand)-1;
    auto sent = [&](int x) {
        if (!goes || !s.grip_mask.has(x)) return false;
        for (int j = 0; j < s.nrow && !all; j++) {
            const Row &q = s.row[j]; const int o = q.a == x ? q.b : q.b == x ? q.a : -1;
            if (o < 0 || s.bkind[o] != GRIPPER) continue;
            for (int g = 0; g < P.nhand; g++) if (goes>>g&1 && o >= P.hand[g] && o <= P.hand[g]+2) return true;
        }
        return all;
    };
    for (int i = tid; i < s.nrow && !tight; i += THREADS) {
        const Row &r = s.row[i];
        if (s.bkind[r.a] == GRIPPER || s.bkind[r.b] == GRIPPER) continue;
        if (!sent(r.a) && !sent(r.b) && len2(spin(s.kin[r.a], r.ra)-spin(s.kin[r.b], r.rb)) < 1e-6f) continue;
        for (int j = 0; j < s.nrow; j++) if (e.meta[j].pair == e.meta[i].pair && dot(s.row[j].n, r.n) < -.9f && e.meta[i].sep+e.meta[j].sep < TIGHT) {
            if (soft_all && soft_all->bank.clear && !r.jn && !s.row[j].jn && e.meta[i].sep > 0 && e.meta[j].sep > 0) continue;
            tight = true; break;
        }
    }
    if (tight) atomicOr(&s.overflow, 1<<30);
    sync128();
    for (int b = tid; b < nb; b += THREADS) { e.tick_pose[b] = poses[size_t(en)*nb+b]; poses[size_t(en)*nb+b] = s.pose[b]; }
    ONCE {
        *e.prev_valid = 2;
        for (int g = 0; g < P.nhand; g++) e.grip[g].cmd = s.to[g];
        *e.nrow = s.nrow; *e.time += P.dt; ++e.diag->tick; for (int g = 0; g < P.nlink/LINKS; g++) e.arm[g].swing = s.swing[g];
        *e.fine = P.fixed_steps ? 0 : (s.overflow>>30&1 ? LINGER : max(0, *e.fine-1));
        e.diag->v[OVERFLOW_] = s.overflow&~(1<<30);
    }
    sync128();
}
