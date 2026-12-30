#pragma once

// The allocator and the device copy walk the same layout. Keep only the
// active contact list, with room for whichever list is live at tick start.
// Glue and pins are optional attachments installed after mesh creation.
template<class Visit>
HD void soft_history(const Soft &o, size_t en, int flip, int rows, int pairs, Visit copy) {
    copy(o.x, en, o.n, o.n);
    copy(o.v, en, o.n, o.n);
    if (o.bank.n) {
        const Bank &b = o.bank;
        copy(b.state, en, b.n, b.n);
        if (b.load) copy(b.load, en, b.n, b.n);
        if (b.clear) copy(b.clear, en, b.stride, b.stride);
        return;
    }
    copy(o.env, en, 1, 1);
    copy(o.imp, en, o.n, o.n);
    copy(o.was, en, o.n, o.n);
    copy(o.rest, en, o.nhinge, o.nhinge);
    copy(o.rub, en, o.ntri, o.ntri);
    copy(o.first, en, o.nspot+2, o.nspot+2);
    copy(o.seen, en, o.nspot, o.nspot);
    copy(o.link, en, o.n+1, o.n+1);
    copy(o.row, 2*en+flip, o.rows, rows);
    copy(o.links, en, 6*o.rows, 6*rows);
    if (o.nwall) {
        copy(o.wall_now, en, o.nwall, o.nwall);
        copy(o.kept, en, o.n, o.n);
    }
    if (o.ccd_cap) copy(o.ccd_pairs, en, o.ccd_cap, pairs);
}
