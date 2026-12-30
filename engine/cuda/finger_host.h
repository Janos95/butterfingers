// Condensed strips reuse the soft mesh and its state API. Only nodal
// positions, velocities, contact loads and modal coordinates persist across substeps.
extern "C" int mesh_fingers(Sim *s, int nf, int n, const D3 *start, const Finger *finger,
                            const FingerNode *point, const SkinCorner *skin) {
    Work work;
    auto make = [&]() -> int {
        if (!s->w.dbody || nf < 1 || n < 1) return cudaErrorInvalidValue;
        SoftHost &h = made[s] = {}; Soft &o = h.o; h.batch = s->batch;
        s->fingers = true;
        o.n = n;
        o.bank.n = nf;
        for (int i = 0; i < nf; i++) {
            const Finger &f = finger[i];
            if (f.body < 0 || f.body >= s->w.nb || f.first < 0 || f.count <= 0 ||
                f.first+f.count > n || !(f.stiff > 0) || !(f.mass > 0)) return cudaErrorInvalidValue;
        }
        h.start.assign(start, start+n);
        std::vector<Tri> own;
        CHECK(fetch(own, s->w.tri+s->w.dsrc+s->cable_faces, s->w.dtris-s->cable_faces));
        h.source = 1<<30;
        for (const Tri &t : own) h.source = std::min(h.source, t.id);
        CHECK(put(h, o.skin, skin, own.size()*3));
        CHECK(put(h, o.bank.finger, finger, nf));
        CHECK(put(h, o.bank.point, point, n));
        CHECK(apiece(h, o.x, size_t(s->batch)*n)); CHECK(apiece(h, o.v, size_t(s->batch)*n));
        CHECK(apiece(h, o.bank.state, size_t(s->batch)*nf));
        CHECK(room(h, o.bank.row, size_t(s->batch)*nf));
        for (int i = 0; i < nf; i++) if (finger[i].sector >= 3) {
            CHECK(apiece(h, o.bank.load, size_t(s->batch)*nf));
            break;
        }
        for (int i = 0; i < nf; i++) if (finger[i].sector == 1) {
            o.bank.stride = n;
            CHECK(room(h, o.bank.clear, size_t(s->batch)*n));
            break;
        }
        CHECK(room(h, o.full, 3)); CHECK(cudaMemset(o.full, 0, 3*sizeof(int)));
        CHECK(reserve_history(h));
        const Soft *card; CHECK(put(h, card, &o, 1)); s->soft = h.card = const_cast<Soft *>(card);
        return 0;
    };
    return fail(make());
}

int bank_state(Sim &s, SoftHost &h, int env, int set, void *blob, long long *bytes) {
    const Soft &o = h.o;
    if ((env < 0 && set != 2) || env >= s.batch) return cudaErrorInvalidValue;
    const size_t xlen = sizeof(D3)*o.n, vlen = sizeof(float4)*o.n, slen = sizeof(float2)*o.bank.n;
    const size_t loads = o.bank.load ? sizeof(BearingLoad)*o.bank.n : 0;
    if (bytes) *bytes = xlen+vlen+loads+slen;
    for (int i = env < 0 ? 0 : env; i < (env < 0 ? s.batch : env+1); ++i) {
        auto x = o.x+size_t(i)*o.n;
        auto v = o.v+size_t(i)*o.n;
        auto q = o.bank.state+size_t(i)*o.bank.n;
        auto load = loads ? o.bank.load+size_t(i)*o.bank.n : nullptr;
        if (set == 2) {
            if (loads) CHECK(cudaMemset(load, 0, loads));
            CHECK(cudaMemcpy(x, h.start.data(), xlen, cudaMemcpyHostToDevice));
            CHECK(cudaMemset(v, 0, vlen)); CHECK(cudaMemset(q, 0, slen));
        } else if (blob) {
            auto speeds = (char *)blob+xlen; auto saved = speeds+vlen; auto state = saved+loads;
            if (loads && set) CHECK(cudaMemcpy(load, saved, loads, cudaMemcpyHostToDevice));
            if (loads && !set) CHECK(cudaMemcpy(saved, load, loads, cudaMemcpyDeviceToHost));
            if (set) {
                CHECK(cudaMemcpy(x, blob, xlen, cudaMemcpyHostToDevice));
                CHECK(cudaMemcpy(v, speeds, vlen, cudaMemcpyHostToDevice));
                CHECK(cudaMemcpy(q, state, slen, cudaMemcpyHostToDevice));
            } else {
                CHECK(cudaMemcpy(blob, x, xlen, cudaMemcpyDeviceToHost));
                CHECK(cudaMemcpy(speeds, v, vlen, cudaMemcpyDeviceToHost));
                CHECK(cudaMemcpy(state, q, slen, cudaMemcpyDeviceToHost));
            }
        }
    }
    return 0;
}
