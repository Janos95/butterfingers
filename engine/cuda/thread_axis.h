#pragma once
// Thread axes are parallel or antiparallel to the local z direction.
D V thread_site(const Pose &x, const Body &b, V mate) {
    V site = v3(b.dx,b.dy,b.zthread);
    if (b.grid_x || b.grid_y) {
        const V d = inv(x,mate)-site;
        site.x += copysignf(b.grid_x,d.x);
        site.y += copysignf(b.grid_y,d.y);
    }
    return site;
}

D Pose thread_pose(const Pose &x, const Body &b, V mate) {
    const V site = thread_site(x,b,mate);
    return {x*site,b.down ? x.q*Q{1,0,0,0} : x.q};
}

// A plain nut goes on with either face first, and a stud with either end. A right handed helix turned over
// is right handed still, so look at the nut from its other end: origin at the far face, turned by 180 degrees
// about x. Its crest there starts at the angle that the length beyond whole pitches leaves.
// Moulded ridges keep their one way, their caps are closed at the end.
D Pose facing(Pose a, const Pose &b, const Body &nut) {
    if (nut.depth || rot(conj(b.q)*a.q,v3(0,0,1)).z >= 0) return a;
    const float n = nut.span/-nut.pitch, half = -3.14159265f*(n-nearbyintf(n));
    return {a*v3(0,0,nut.span), a.q*Q{1,0,0,0}*Q{0,0,sinf(half),cosf(half)}};
}

// Only the interpenetrating helical band inside the root of the bore or the
// crests of the male thread belongs to the analytic model. Outside it, smooth
// bores, straight shanks, counterbore walls and shoulders use mesh contacts.
D bool in_thread(const Shared &s, const Body *body, int a, int b, V local, float pad = 0.f) {
    const Body &m = body[a], &o = body[b];
    const V r = local-thread_site(s.pose[a],m,s.pose[b].p);
    // The metric loft extends .28 pitch into its root and .25 to its tip.
    const float extent = m.depth ? (m.pitch < 0 ? m.depth : 0) : fmaxf(.25f*m.pitch,-.28f*m.pitch);
    if (sq(r.x)+sq(r.y) > sq(m.radius+extent+1.e-7f)) return false;
    const Body &nut = m.pitch < 0 ? m : o;
    if (nut.face_z >= 0 || m.depth) return true;
    const float za = m.down ? -r.z : r.z;
    if (za < -1.e-4f || za > m.span+1.e-4f) return false;
    const float zb = inv(thread_pose(s.pose[b],o,s.pose[a].p), s.pose[a]*local).z;
    return zb >= -pad && zb <= o.span+pad;
}

// Explicit bearings supply the axial contact ring analytically in screw_contacts.
// Exclude only mesh contacts whose two endpoints lie on the mating bearing
// planes with normal opposing separation along the thread axis, preserving
// counterbore walls, chamfers, lips and smooth-bore guidance.
D bool on_bearing_seat(const Shared &s, const Body *body, Pass q, V pa_w, V pb_w, V n_world) {
    const int nut_i = body[q.a].pitch < 0 ? q.a : q.b, stud_j = nut_i == q.a ? q.b : q.a;
    const Body &nut = body[nut_i], &stud = body[stud_j];
    if (stud.bearing <= 0) return false;
    const Pose B = thread_pose(s.pose[stud_j],stud,s.pose[nut_i].p);
    const Pose A = facing(thread_pose(s.pose[nut_i],nut,s.pose[stud_j].p),B,nut);
    const V axis = rot(B.q,v3(0,0,1));
    if (dot(n_world, q.a == nut_i ? axis : -axis) <= .5f) return false;
    const V p_nut = q.a == nut_i ? pa_w : pb_w;
    const V p_stud = q.a == stud_j ? pa_w : pb_w;
    const float tol = .35f*stud.pitch;
    return fabsf(inv(A,p_nut).z-nut.face_z) < tol && fabsf(inv(B,p_stud).z-(stud.seat+nut.face_z)) < tol;
}
