// Finite trapezoidal and circular-arc ridges. The two poses have local
// +Z into the joint, Z=0 at the beginning of each helix. A downward
// stud and its socket are both viewed from the opposite end.
D float flank_play(const Body &m, const Body &n) {
    if (!m.depth) return (n.radius-m.radius)*m.slope;
    float dr = n.radius-m.radius;
    float width = m.crest+n.crest;
    if (m.arc) {
        float r = m.arc+n.arc;
        width = sqrtf(fmaxf(0.f,sq(r)-sq(r+dr)));
    } else width -= m.slope*dr;
    return .5f*m.pitch-width;
}

__device__ __noinline__ void ridge_contacts(Shared &s, Raw *raw, const Pass &q, const Body &m,
                                          const Body &n, Pose b, Pose rel, float stretch, const Groove &groove) {
    constexpr float tau = 6.283185307f;
    float p = m.pitch, h = p/tau;
    // Check the male crest and the core rim against the counterbore. A
    // sharp crest only sees the cylindrical wall after it enters the bore.
    // A round crest can touch the edge before its centre crosses the face.
    const bool lip = n.face_z < 0;
    if (lip) {
        auto wall = [&](float t, float centre, float angle, float arc, unsigned key) {
            float sn, cs;
            sincosf(angle,&sn,&cs);
            const V x = v3(centre*cs,centre*sn,t), y = inv(rel,x);
            if (y.z > n.span || y.z < n.face_z-(arc > 0 ? arc+.08f*p : 0)) return;
            const float rho = sqrtf(sq(y.x)+sq(y.y));
            float gap = n.radius+n.depth-rho;
            V local = rho > 0 ? v3(y.x/rho,y.y/rho,0) : v3(cs,sn,0);
            if (arc > 0) {
                float radial = gap, axial = n.face_z-y.z;
                if (radial > 0 || axial > 0) {
                    radial = fmaxf(radial,0.f);
                    axial = fmaxf(axial,0.f);
                } else if (radial >= axial) axial = 0;
                else radial = 0;
                const float dist = sqrtf(sq(radial)+sq(axial));
                gap = (radial < 0 || axial < 0 ? -dist : dist)-arc;
                if (dist > 0) local = (local*fabsf(radial)+v3(0,0,fabsf(axial)))/dist;
            }
            if (gap > .08f*p) return;
            V normal = rot(b.q,rot(rel.q,local));
            V point = b*x+normal*arc;
            add_raw(s,raw,q,point+normal*gap,point,normal,gap,key);
        };
        const int steps = __float2int_ru(16*m.span/p);
        for (int k=0; k<steps; ++k) {
            const float t = (k+.5f)*m.span/steps;
            const float centre = m.radius-m.arc-m.depth*(1-clamp(min(t,m.span-t)/m.fade,0,1));
            wall(t,centre,m.start+t/h,m.arc,0xe3000000u+k);
        }
        if (!m.arc) for (int k=0; k<8; ++k)
            wall(m.span,m.radius-m.depth,tau*(k+.5f)*.125f,0,0xe4000000u+k);
    }
    const int count = __float2int_ru((lip ? 16 : 8)*n.span/p);
    for (int k = 0; k < count; ++k) {
        float sn,cs, t = (k+.5f)*n.span/count;
        sincosf(n.start+t/h,&sn,&cs);
        float tip = n.radius+n.depth*(1-clamp(min(t,n.span-t)/n.fade,0,1));
        V x = rel*v3((tip+n.arc)*cs,(tip+n.arc)*sn,t);
        float rho = sqrtf(sq(x.x)+sq(x.y));
        V r = v3(x.x/rho,x.y/rho,0);
        float base = h*(atan2f(x.y,x.x)-m.start);
        const float ref = groove.engaged ? groove.z+t : x.z;
        float below = base+p*floorf((ref-base)/p);
        // Each crest must clear the opposite cylindrical wall.
        if (x.z >= 0 && x.z <= m.span+m.pilot) {
            float gap = rho-n.arc-m.radius+(lip && m.arc ? m.depth : min(m.depth,n.depth));
            if (gap < .08f*p) {
                V normal = rot(b.q,r), point = b*(x-r*n.arc);
                add_raw(s,raw,q,point,point-normal*gap,normal,gap,0xe1000000u+k);
            }
        }
        for (int side = 0; side < 2; ++side) {
            float z = below+side*p;
            if (z < 0 || z > m.span) continue;
            float fade = m.depth*(1-clamp(min(z,m.span-z)/m.fade,0,1));
            float dr = rho-(m.radius-m.arc-fade);
            float dz = x.z-z-(side ? stretch : 0);
            V axial = v3(r.y*h/rho,-r.x*h/rho,1);
            float gap;
            V grad;
            if (m.arc) {
                float distance = sqrtf(sq(dr)+sq(dz));
                gap = distance-m.arc-n.arc;
                grad = r*dr+axial*dz;
            } else {
                if (dr >= 0) continue;
                grad = r*m.slope+axial*(side ? -1.f : 1.f);
                gap = ((side ? -dz : dz)-m.crest-n.crest+m.slope*dr)/len(grad);
            }
            if (gap > .1f*p) continue;
            V normal = rot(b.q,unit(grad));
            V point = b*(x-r*(.5f*dr)+v3(0,0,-.5f*dz));
            add_raw(s,raw,q,point,point-normal*gap,normal,gap,0xe0000000u+2*k+side);
        }
    }
}
