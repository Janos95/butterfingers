D void magnet(PairForce &pair, const Magnet &p) {
    const V x = pair.a.p, y = pair.b*v3(0,0,p.armature);
    const float gap = len(y-x);
    if (gap >= .003f || gap < 1e-10f) return;
    const float f = p.magnet*sq((1-gap/.003f)/(1+gap/.0007f));
    pair.pull(x,y,f,0,0,.00006f);
}
