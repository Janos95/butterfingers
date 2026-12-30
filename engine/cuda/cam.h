// A push-push slide. Negative key encodes the bit pair in the room's
// unused joint coordinate (an exact integer in both Env and state logs).
// Low bit: follower bypasses the seat. High bit: already hit bottom.
D int cam_phase(const Body &m, const EnvView &e) {
    return (int(e.dyn[0].angle) >> (-1-m.key)) & 3;
}

D float upper_stop(const Body &m, const EnvView &e) {
    return m.key < 0 && !(cam_phase(m, e)&1) ? m.at : m.hi;
}

D void track_cam(const Body &m, EnvView &e, float position) {
    const int old = cam_phase(m, e);
    int phase = old;
    if (position <= m.keyed+1.e-7f && !(old&2)) phase = (old^1)|2;
    else if (position >= m.at-1.e-7f) phase = old&1;
    e.dyn[0].angle += (phase-old)*(1 << (-1-m.key));
}
