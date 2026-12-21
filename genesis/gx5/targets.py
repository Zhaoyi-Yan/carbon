_X5_X, _X5_Y, _X5_SCALE, _X5_PICK = (np.asarray(x, dtype=np.float64) for x in __PROTOTYPES__)


def _x5_target(ctx):
    st = ctx.st
    v = [min(90, st.step), min(160., ctx.cash), len(ctx.carts), len(ctx.plants),
         len(ctx.trees), ctx.total, len(ctx.foes), sum(t.owner != ctx.side for t in st.trees)]
    d = ((_X5_X - v)/_X5_SCALE)**2
    def smooth(distance):
        w = np.exp(-.5*(distance-distance.min()))
        return (w @ _X5_Y)/w.sum()
    phase = smooth(d[:, 0])
    return phase+.75*_X5_PICK*(smooth(d.sum(axis=1))-phase)
