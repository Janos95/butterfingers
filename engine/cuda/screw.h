#include "thread_axis.h"
#include "helix.h"

// The nearest integer turn is selected by height only at entry. Once seated,
// unwrap spin relative to the previous nominal height, even under axial impact.
// This also handles q and -q, whose phases differ by exactly one pitch.
D float thread_height(const Body &stud, const Body &nut, Pose rel, const Groove &groove) {
    const float p = stud.pitch;
    float phase = p*.318309886f*atan2f(rel.q.z,rel.q.w);
    if (stud.depth) phase += p*(.5f+.159154943f*(nut.start-stud.start));
    const float ref = groove.engaged ? groove.z : rel.p.z;
    return phase+p*nearbyintf((ref-phase)/p);
}

D float squeeze(const Body &stud, const Body &nut, Pose rel, const Groove &groove) {
    float p = stud.pitch;
    if (fabsf(rel.p.z-stud.seat) > .3f*p || sq(rel.p.x)+sq(rel.p.y) > sq(.4f*p)
        || 2*sqrtf(sq(rel.q.x)+sq(rel.q.y))*stud.radius > .25f*p) return 0;
    const float centre = thread_height(stud,nut,rel,groove);
    return fmaxf(0.f, stud.seat-centre-flank_play(stud,nut));
}

// Interference drag of previously tapped plastic, proportional to engaged
// length. It cannot resist separation at the end: then below 0.
D float drag(const Body &stud, const Body &nut, Pose rel, float h) {
    const V z = rot(rel.q,v3(0,0,1));
    const float lo = fmaxf(0.f,rel.p.z), hi = fminf(stud.span,rel.p.z+z.z*nut.span);
    if (z.z < .985f || hi <= lo) return -1;
    const V center = rel.p+z*((.5f*(lo+hi)-rel.p.z)/z.z);
    if (sq(center.x)+sq(center.y) >= sq(.55f*stud.pitch)) return -1;
    return h*stud.prevailing*(hi-lo)/fminf(stud.span,nut.span);
}
D bool clamps(const Pair &q, const Body *body, int &i, int &j) {   // may this pair hold itself by tension or drag? Nut and stud
    i = body[q.a].pitch < 0 ? q.a : q.b; j = i == q.a ? q.b : q.a;
    return (body[j].prevailing || body[j].bearing > 0) && body[j].pitch == -body[i].pitch;
}

D bool drives(const Pair &q, const Body *body, int &i, int &j) {
    i = body[q.a].bit ? q.a : q.b;
    j = i == q.a ? q.b : q.a;
    return body[i].bit && body[j].recess;
}

// Contact at a recess wall can only drive in compression. The angular
// coordinate is tool relative to screw, with both carried by chain().
D void drive_bounds(const Shared &s, const Body &stud, const Clamp &c,
                    V axis, float &lo, float &hi) {
    const int tool = c.nut;
    const V tip = inv(s.pose[c.stud],s.pose[tool].p);
    if (sq(tip.x)+sq(tip.y) > sq(.3f*stud.radius) || tip.z > stud.recess+stud.radius ||
        tip.z < 0 || fabsf(dot(rot(s.pose[tool].q,v3(0,0,1)),axis)) < .985f) return;
    const Whole &W = *s.whole;
    const Span &z = W.span[c.elem];
    for (int k = z.from; k < z.from+z.n; ++k) {
        const Row &r = s.row[W.mine[k]];
        if (r.bias > 0 || fabsf(dot(axis,r.n)) > .35f) continue;
        const float arm = dot(axis,cross(r.a == tool ? r.rb : -r.ra,r.n));
        if (arm > .35f*stud.radius) hi = INFINITY;
        if (arm < -.35f*stud.radius) lo = -INFINITY;
    }
}

D void prepare_clamp(const Shared &s, const Body *body, const EnvView &e, const Params &P,
                     Clamp &c, float h, bool first) {
    const Body &nut = body[c.nut], &stud = body[c.stud];
    const Span &z = s.whole->span[c.elem];
    const Pose B = thread_pose(s.pose[c.stud],stud,s.pose[c.nut].p);
    const V axis = rot(B.q,v3(0,0,1));
    c.axis = c.nut == z.a ? axis : -axis;
    c.R = c.pull = c.d = c.sink = c.lo = c.hi = c.load = c.drag = 0;
    // A bit can drive a socket without a bearing or prevailing torque.
    if (first) e.twist[c.pair] = 0;
    c.old = e.twist[c.pair];
    if (nut.bit && stud.recess) {
        drive_bounds(s,stud,c,axis,c.lo,c.hi);
    } else {
        const Pose A = facing(thread_pose(s.pose[c.nut],nut,s.pose[c.stud].p),B,nut);
        const Pose rel = {inv(B,A.p),conj(B.q)*A.q};
        if (stud.prevailing) c.drag = fmaxf(0.f,drag(stud,nut,rel,h));
        if (stud.bearing > 0) c.d = squeeze(stud,nut,rel,e.groove[c.pair]);
        if (c.d > 0) {
            const float K = 1/(1/stud.seat_k+1/stud.bolt_k);
            c.sink = h*stud.pitch*.159154943f;
            c.pull = c.sink*K;
            c.load = h*K*(PAIR(c.pair).mu*stud.radius*sqrtf(1+sq(stud.slope))+stud.seat_mu*stud.bearing);
        }
        c.hi = c.drag+c.load*c.d;
        c.lo = -c.hi;
    }
    c.v = dot(c.axis,s.kin[z.a].w-s.kin[z.b].w);
    c.lam = clamp(c.old-c.pull*fmaxf(c.d-c.sink*c.v,0.f),c.lo,c.hi);
    if (c.hi == c.lo && c.pull == 0 && c.old == 0) return;
    for (int m : {int(c.nut),int(c.stud)}) if (body[m].kind != STATIC)
        c.R += dot(axis,(body[m].tie ? e.tie[body[m].tie-1].ww : s.kin[m].I)*axis);
}

// Lag the friction bound during each line search, then update it from
// the same implicit stretch as the lead torque. Drag remains at zero load.
D float clamp_bound(const Clamp &c) {
    return c.drag+c.load*fmaxf(0.f,c.d-c.sink*c.v);
}

D float clamp_update(Clamp &c, float share, bool take, float *revision = nullptr) {
    const float R = c.R*share;
    float hi = c.hi, lo = c.lo;
    if (c.load > 0) {
        hi = clamp_bound(c);
        lo = -hi;
    }
    const float trial = c.lam-c.v/R, next = clamp(trial,lo,hi);
    if (revision) *revision = fabsf(next-clamp(trial,c.lo,c.hi))*c.R;
    const float miss = fabsf(next-c.lam)*R;
    if (take) { c.hi = hi; c.lo = lo; c.lam = next; }
    return miss;
}

// Two matching free fasteners, near coaxial. Sample the finite female
// helix in the stud frame. Only the female pass updates the shared groove.
__device__ __noinline__ bool screw_contacts(Shared &s, Raw *raw, const Pass &q, const Body *body, Groove &groove) {
    const int i = body[q.a].pitch < 0 ? q.a : q.b, j = i == q.a ? q.b : q.a;
    const Body &nut = body[i], &stud = body[j];
    float p = stud.pitch, r = stud.radius, h = p*.159154943f;
    if ((nut.depth > 0) != (stud.depth > 0)) return false;
    const Pose b = thread_pose(s.pose[j],stud,s.pose[i].p), a = facing(thread_pose(s.pose[i],nut,s.pose[j].p),b,nut);
    Pose rel = {inv(b,a.p), conj(b.q)*a.q};
    V axis = rot(rel.q,v3(0,0,1));
    const V centre = rel.p+axis*clamp(.5f*stud.span-rel.p.z,0,nut.span);
    const float overlap = fminf(stud.span,rel.p.z+axis.z*nut.span)-fmaxf(0.f,rel.p.z);
    const float offset2 = sq(centre.x)+sq(centre.y);
    // Alignment gates first entry. Once threaded, a side load cannot
    // switch off the flanks while the stud still passes through the bore.
    const bool through = overlap > 0 && offset2 < sq(nut.radius);
    if (axis.z < .985f || rel.p.z > stud.span+p || rel.p.z < -nut.span-p || offset2 > sq(.55f*p)) {
        const bool keep = through && groove.engaged;
        // The two adjacent passes must read the same groove before the
        // female pass can release it at runout.
        __syncwarp(3u << (threadIdx.x & 30));
        // The round-ridge model measures centre distances in a common
        // radial section. When tilted, use its actual curved mesh (which
        // also includes the rim), still unwrapping the same turn.
        if (!keep || (stud.arc && axis.z < .985f)) {
            if (q.a == i) {
                if (keep) groove.z = thread_height(stud,nut,rel,groove);
                else groove = {};
            }
            return false;
        }
    }
    if (q.a != i || s.still_mask.both(i, j)) return true;
    const float z = thread_height(stud,nut,rel,groove);
    if (overlap <= 0) groove = {};
    const bool entering = !groove.engaged && overlap > .5f*p && fabsf(rel.p.z-z) < .3f*p;
    if (groove.engaged || (entering && stud.depth)) groove = {z,true};
    constexpr float tau = 6.283185307f;
    const float slope = stud.slope;
    float stretch = 0;
    if (stud.bearing > 0) {
        // The two springs are in series in prepare_clamp. Their total
        // deflection is internal to the joint. Keep the rigid head at
        // the seat so a loose cover does not have to yield a second time
        // to the compression already included in the torque.
        stretch = squeeze(stud,nut,rel,groove);
        for (int m=0; m<8; ++m) {
            float sn,cs;
            sincosf(tau*m*.125f,&sn,&cs);
            V point = a*v3(stud.bearing*cs,stud.bearing*sn,nut.face_z);
            float gap = inv(b,point).z-nut.face_z-stud.seat;
            if (gap < .4f*p) {
                V n = rot(b.q,v3(0,0,1));
                add_raw(s,raw,q,point,point-n*gap,n,gap,0xe2000000u+m);
            }
        }
    }
    if (stud.depth) {
        ridge_contacts(s,raw,q,stud,nut,b,rel,stretch,groove);
        return true;
    }
    // A metric tooth fades from the core to the crest over 1/6 turn
    // at either end. Check the stud crest against the cylindrical bore
    // too: near runout the nut crest only guides one side of the stud.
    auto sample = [&](int k, int count, float span, float &sn, float &cs) {
        // Include the exact ends of the full-height ridge, like tooth().
        const float turns = span/p-1;
        const float u = k == 1 ? 1.f/6 : k == count-1 ? turns-1.f/6 : k*(turns/count);
        sincosf(tau*(u-floorf(u)),&sn,&cs);
        return p*(.5f+u);
    };
    const int steps = __float2int_rn(8*(stud.span/p-1));
    for (int k = 1; k < steps; ++k) {
        float sn, cs;
        const float t = sample(k,steps,stud.span,sn,cs), tip = r+.25f*p;
        const V x = v3(tip*cs,tip*sn,t), y = inv(rel,x);
        if (y.z < 0 || y.z > nut.span) continue;
        const float rho = sqrtf(sq(y.x)+sq(y.y));
        const float gap = nut.radius+.25f*p-rho;
        if (gap >= .1f*p) continue;
        const V n = rot(a.q,v3(y.x/rho,y.y/rho,0)), point = b*x;
        add_raw(s,raw,q,point+n*gap,point,n,gap,0xe3000000u+k);
    }
    // Overlap of the cylinders can begin a whole turn before either
    // finite metric flank reaches the other thread's runout. Carrying
    // that empty turn would exclude the first usable flank on entry.
    bool flank = false;
    const int count = __float2int_rn(8*(nut.span/p-1));
    for (int k = 1; k < count; k++) {
        float sn, cs;
        const float t = sample(k,count,nut.span,sn,cs);
        V x = rel*v3(-nut.radius*cs,-nut.radius*sn,t);
        float rho = sqrtf(sq(x.x)+sq(x.y));
        V radial = v3(x.x/rho,x.y/rho,0);
        float z0 = .5f*p+h*atan2f(x.y,x.x);
        const float ref = groove.engaged ? groove.z+t : x.z;
        float below = z0+p*floorf((ref-z0)/p);
        float dr = rho-r;
        float inner = -.25f*p;
        for (int side = 0; side < 2; side++) {
            float z = below+side*p;
            float end = fminf(z,stud.span-z)-.5f*p;
            if (end <= 0) continue;
            float outer = -.25f*p+fminf(.5f*p,3*end);
            if (dr+inner >= outer) continue;
            flank = true;
            float sign = side ? -1.f : 1.f;
            V grad = radial*slope+v3(radial.y*h/r,-radial.x*h/r,1)*sign;
            float gap = (sign*(x.z-z)-.5f*p+dr*slope+(side ? stretch : 0))/len(grad);
            // A reversal can cross the entire clearance in one search.
            // Keep both sides of an engaged groove. Positive gaps only
            // limit closing speed and exert no force at rest.
            if (!groove.engaged && gap > .13f*p) continue;
            V n = rot(b.q,unit(grad));
            V point = b*(x-radial*(.5f*dr)+v3(0,0,.5f*(z-x.z)));
            add_raw(s,raw,q,point,point-n*gap,n,gap,0xe0000000u+2*k+side);
        }
        if (x.z >= 0 && x.z <= stud.span && dr < .1f*p) {
            V n = rot(b.q,radial), point = b*(x-radial*(.25f*p));
            add_raw(s,raw,q,point,point-n*dr,n,dr,0xe1000000u+k);
        }
    }
    // At runout the last two tapered teeth can clear each other before
    // the cylinders separate. There is then no flank to carry this turn.
    // On re-entry search by height again, or every subsequent tooth can
    // be missed by looking for a turn beyond the end of the stud.
    if (!flank) groove = {};
    else if (entering) groove = {z,true};
    return true;
}
