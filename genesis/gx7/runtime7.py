# Private-to-this-module worker scores. Only invoked at our observed root.
def _x7_load(payload):
    import io
    import torch
    with np.load(io.BytesIO(base64.b85decode(payload)),allow_pickle=False) as data:
        return {k:torch.from_numpy(data[k].astype(np.float32)) for k in data.files}


def _x7_delta(xt, h, raw):
    import torch
    import torch.nn.functional as F
    w=_X7_PARAMS
    b,r,c=torch.where((xt[:,5]+xt[:,8])>.5)
    out=torch.zeros_like(raw)
    if b.numel():
        q=_X7_NEIGHBORS[r*15+c]
        idx=b[:,None],q//15,q%15
        hidden=h.permute(0,2,3,1)[idx]
        state=xt.permute(0,2,3,1)[idx]
        f=torch.cat([hidden,state],2).flatten(1)
        z=raw[b,:,r,c]
        x=torch.cat([((f-w['mean'])*w['inv']).clamp(-5,5),
                     (z-z.mean(1,keepdim=True)).clamp(-6,6)],1)
        x=F.silu(F.linear(x,w['0.weight'],w['0.bias']))
        x=F.silu(F.linear(x,w['3.weight'],w['3.bias']))
        out[b,:,r,c]=F.linear(x,w['5.weight'],w['5.bias']).clamp(-4,4)
    return out.numpy()


def _x7_preference(st, pid, original, delta):
    # Log odds of this joint proposal relative to the original suggestion.
    # Bound its influence so the rollout and hostile replies retain precedence.
    cells=[(w.wid,delta[:,w.pos//15,w.pos%15]) for w in st.workers if w.owner==pid]
    def score(act):
        change=sum(float(v[STR_TO_DIR[act.get(k)]])-float(v[STR_TO_DIR[original.get(k)]])
                   for k,v in cells)
        return .060*math.tanh(.52*change)
    return score
