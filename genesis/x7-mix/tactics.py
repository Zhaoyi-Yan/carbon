"""Direction preferences, a causal switching filter and deterministic stratified exploration."""
import hashlib
from foundation import *
MODES=('neutral','neutral2','return','harvest','intercept','block','forest','protect')
PRIOR=np.array([.16,.16,.14,.12,.11,.11,.10,.10])
HISTORY=16
SWITCH=.12
EVIDENCE=.35
FLOOR=.35
TAIL=.25
RISK=.25


def distance(q,sites):
    return min((D[q][a] for a in sites),default=16)


def preferences(st,side):
    """Per-worker adjustment for each of the eight possible plans. No access to future commands."""
    M=frozen.M
    own=[u for u in st.workers if u.owner==side]
    foes=[u for u in st.workers if u.owner!=side and u.is_collector]
    home=[x for _,x in st.bases[side]]
    away=[x for _,x in st.bases[1-side]]
    target=[z.pos for z in st.trees if z.owner!=side and z.age<46]
    assets=[z.pos for z in st.trees if z.owner==side and z.age<45]
    forest={z.pos for z in st.trees}
    loaded=[u.pos for u in own if u.is_collector and u.cargo>=60]
    vacant=[v.pos for v in foes if v.cargo<=10]
    blockers=[q for q in vacant if distance(q,home)<=2 or distance(q,loaded)<=2]
    out={}
    for u in own:
        x,c=u.pos,u.cargo
        dirs=M.MOVE_TUP[x]
        bias=np.zeros((8,5))
        to_home=distance(x,home)
        to_away=distance(x,away)
        mytrees=distance(x,assets)
        orchard=distance(x,target)
        prey=[v.pos for v in foes if v.cargo>=max(35,c+20)]
        nearest=distance(x,prey)
        defender=distance(x,blockers)
        threats=[v.pos for v in foes if not u.is_collector or v.cargo<=c]
        for d,z in enumerate(dirs):
            q=int(z)
            back=to_home-distance(q,home)
            safe=distance(q,threats)
            risk=1. if safe<=1 else .25 if safe==2 else 0.
            if u.is_collector:
                # Prefer deposits, versus staying to extract one more load.
                if c>0:
                    bias[2,d]=min(1.,.28+c/85)*(1.50*back+.7*(q in home)-.58*risk)
                potential=min(1.,st.carbon[q]/70.)
                bias[3,d]=(.85*potential+(.50+.85*potential)*(d==0)) * max(0.,1.-c/160)
                if nearest<=5:
                    bias[4,d]=1.30*(nearest-distance(q,prey))+.80*(q in prey)
                if c<=10 and to_away<=7:
                    bias[5,d]=1.25*(to_away-distance(q,away))+.88*(distance(q,away)==1)
                if c<=10 and defender<=5:
                    bias[7,d]=1.40*(defender-distance(q,blockers))+.7*(q in blockers)
                elif c>10:
                    bias[7,d]=.48*back-1.8*risk if q not in home else 1.
                if c<=10 and mytrees<=2:
                    bias[6,d]=.7*(mytrees-distance(q,assets))
            else:
                if orchard<=4:
                    bias[6,d]=1.35*(orchard-distance(q,target))+1.35*(q in target and d==0)
                elif q not in forest:
                    bias[6,d]=min(1.,sum(st.carbon[a] for a in ADJ[q])/180.)*(.8+.8*(d==0))
                bias[7,d]=-1.5*risk
        out[u.wid]=(x,bias)
    return out


def log_normalizer(x):
    high=x.max(axis=-1)
    return high+np.log(np.exp(x-high[...,None]).sum(axis=-1))


class StyleFilter:
    """Stateful update from the previously predicted choices and the newly visible public frame."""
    def __init__(self):
        self.p=PRIOR.copy()

    def observe(self,meta,logits,new_workers):
        change=np.zeros(len(MODES))
        seen=0
        for uid,(q,bias) in meta.items():
            if uid not in new_workers:
                continue  # A disappearance does not identify its last action.
            pos=new_workers[uid][0]
            assert pos in frozen.M.MOVE_TUP[q]
            d=frozen.M.MOVE_TUP[q].index(pos)
            raw=logits[:,q//15,q%15].astype(float)
            values=raw[None]+bias
            likelihood=values[:,d]-log_normalizer(values)
            change+=np.clip(likelihood-likelihood[0],-2.,2.)
            seen+=1
        prior=(1-SWITCH)*self.p+SWITCH*PRIOR
        z=np.log(prior)+EVIDENCE*change
        v=np.exp(z-z.max())
        self.p=v/v.sum()
        return seen

    def weights(self):
        return (1-FLOOR)*self.p+FLOOR*PRIOR


def belief(history):
    """Rebuild only from the actor's past and present. Reusable per step, no parameter updates."""
    M=frozen.M
    i=history[-1]['player']
    assert all(v['player']==i and k==v['step'] and 'full_carbon' not in v for k,v in enumerate(history))
    track=M.ExactMapTracker(i,{})
    states,planes=[],[]
    t=len(history)-1
    for j,obs in enumerate(history):
        soil=track.update(obs)
        if j<max(0,t-HISTORY):
            continue
        st=M.SimState.from_obs(obs,carbon_override=soil.tolist(),prev_obs=history[j-1] if j else None)
        if j<t:
            states.append(st)
            planes.append(M.fast_encode_state_v10(st,1-i,track.known,{}))
    filt=StyleFilter()
    n=0
    if planes:
        # One frozen policy per historical position. Never ask for the current opponent command.
        for prior,(w,_) in zip(states,logits_for(planes,[0]*len(planes),1)):
            workers=history[prior.step+1]['players'][1-i][2]
            n+=filt.observe(preferences(prior,1-i),w,workers)
    return st,track.known,filt.weights(),n


def explore(uid,t):
    # Common random numbers for both candidate arms. Six evenly spaced strata per direction.
    key=hashlib.sha256((str(t)+'|'+uid).encode()).digest()
    phase=np.frombuffer(key[:20],dtype='<u4')/4294967296.
    offsets=np.array([1,-1,1,-1,1])
    u=(phase[None]+np.arange(6)[:,None]*offsets[None]/6.)%1.
    return -np.log(-np.log(np.clip(u,1.e-6,1-1.e-6)))


def orders_for(states,syms,step,known,side,diverse):
    M=frozen.M
    logits=raw(states,syms,step,known)
    out=[]
    for n,st in enumerate(states):
        pair=[]
        for seat in (0,1):
            w,b=logits[n+seat*len(states)]
            mode=syms[n]
            if diverse and side!=seat and mode>=2 and not st.done:
                w=w.copy()
                for uid,(q,bias) in preferences(st,seat).items():
                    noise=explore(uid,st.step)[mode-2]
                    # The visible first ply gets less dispersion than later uncertain states.
                    w[:,q//15,q%15]+=bias[mode]+(.46 if not step else .84)*noise
            pair.append(M.fast_rollout_decode_v10(st,seat,w,b,{}))
        out.append(pair)
    return out


def lower_tail(values,prob,alpha=TAIL):
    """Exact expectation of the worst alpha mass, splitting the quantile atom."""
    z=np.argsort(values)
    p=prob[z]
    used=np.minimum(p,np.maximum(0.,alpha-(np.cumsum(p)-p)))
    assert abs(used.sum()-alpha)<1.e-7
    return float(values[z]@used/alpha)


def rank(values,prob,risk):
    mean=float(values@prob)
    return mean+RISK*(lower_tail(values,prob)-mean) if risk else mean
