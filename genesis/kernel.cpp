// Offline simulator for the standard league rules. No game library required.
// State is a dense block of doubles, action slots follow public dict order.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
using std::min;
using std::max;

namespace {
constexpr int N = 225;
struct Unit { double q, planter, cargo; };
struct Tree { double q, signed_age; }; // positive for seat 0
struct State {
    double turn, done, cash[2], home[2][2], count[2];
    Unit units[2][10];
    double nt;
    Tree trees[N+20];
    double carbon[N];
};
struct Order { int8_t a[2][12]; }; // workers 0..9, bases 10..11
struct Map {
    int dest[N][5], ring[N][8];
    Map() {
        constexpr int dx[] = {-1,0,1,1,1,0,-1,-1};
        constexpr int dy[] = {-1,-1,-1,0,1,1,1,0};
        for (int p=0;p<N;++p) {
            dest[p][0]=p;
            for (int d=0;d<8;++d) {
                int q = (15+p/15+dy[d])%15*15+(15+p%15+dx[d])%15;
                ring[p][d]=q;
                if (d%2) dest[p][d/2+1]=q;
            }
        }
    }
};
const Map grid;

// The rounded product can land exactly on .5 even if the original double
// was just above/below the decimal halfway point. Resolve with the exact
// multiply residual, matching Python round(x, digits) for game-sized x.
inline double decimal(double x, double scale) {
    double z=x*scale, n=std::nearbyint(z);
    if (std::abs(z-n)==.5) {
        double err=std::fma(x,scale,-z);
        if ((z>n && err>0) || (z<n && err<0)) n=2*z-n;
    }
    return n/scale;
}

struct PlayerUnit {
    Unit u;
    int side, move, next;
    double tax;
    bool alive;
};
void step(State& b, const Order& order) {
    if (b.done || b.turn>=299) return;
    int hub[N]={}, occupied[N]={}, head[N]={}, tree[N]={};
    bool blocked[N]={};
    PlayerUnit all[21];
    int n=0, old_trees[2]={}, alive=0;
    for (int i=0;i<b.nt;++i) {
        auto &t=b.trees[i];
        int p=t.q;
        old_trees[t.signed_age<0]++;
        if (std::abs(t.signed_age)>=50) {
            blocked[p]=true;
            b.carbon[p]=30;
        } else {
            t.signed_age+=t.signed_age>0 ? 1 : -1;
            tree[p]=t.signed_age;
            b.trees[alive++]=t;
        }
    }
    const double price=20+5*std::pow(1.235, alive);
    auto add = [&](Unit u,int side,int move) {
        int p=grid.dest[int(u.q)][move];
        u.q=p;
        all[++n]={u,side,move,head[p],0,true};
        head[p]=n;
    };
    // Newly recruited workers come after the old ones, including for collisions.
    for (int s=0;s<2;s++)
        for (int j=0;j<b.count[s];j++) add(b.units[s][j],s,order.a[s][j]);
    for (int s=0;s<2;s++)
        for (int h=0;h<2;h++) {
            int p=b.home[s][h], rec=order.a[s][10+h];
            hub[p]=s+1;
            if (rec && b.cash[s]>=30 && b.count[s]<10) {
                b.cash[s]-=30;
                ++b.count[s];
                add({double(p),double(rec==2),0},s,0);
            }
        }
    for (int i=1;i<=n;i++) {
        int p=all[i].u.q;
        if (all[i].next) continue;
        int group[20], k=0, win=0;
        double low=1e30;
        for (int j=head[p];j;j=all[j].next) {
            group[k++]=j;
            const auto &u=all[j].u;
            if (!u.planter && u.cargo<=low) {
                win=u.cargo==low ? 0 : j;
                low=u.cargo;
            }
        }
        if (k==1) win=i;
        else blocked[p]=true;
        occupied[p]=win;
        while(k) {
            int j=group[--k];
            if (j==win) continue;
            all[j].alive=false;
            double c=all[j].u.cargo;
            if (win) all[win].u.cargo+=c;
            else if (tree[p]) b.cash[tree[p]<0]+=c;
            else if (hub[p]) b.cash[hub[p]-1]+=c;
            else b.carbon[p]=min(100.,b.carbon[p]+c);
        }
    }
    for (auto &homes : b.home) for(double raw : homes) {
        int p=raw, j=occupied[p];
        if (!j || all[j].u.planter) continue;
        auto &u=all[j];
        if (u.side!=hub[p]-1 && !u.u.cargo) {
            occupied[p]=0;
            u.alive=false;
        } else {
            b.cash[hub[p]-1]+=u.u.cargo;
            u.u.cargo=0;
        }
    }
    int nt=alive;
    for (int j=1;j<=n;++j) {
        auto &w=all[j];
        if (!w.alive || w.move) continue;
        int p=w.u.q, s=w.side, sign=1-2*s;
        blocked[p]=true;
        if (hub[p]) continue;
        if (w.u.planter) {
            double cost=old_trees[s] ? price : 20;
            if (!tree[p] && b.cash[s]>=cost) {
                b.cash[s]-=cost;
                tree[p]=sign;
                b.carbon[p]=0;
                b.trees[nt++]={double(p),double(sign)};
            } else if (tree[p]*sign<0 && b.cash[s]>=20) {
                b.cash[s]-=20;
                tree[p]*=-1;
                b.trees[nt++]={double(p),double(tree[p])};
            }
        } else if (!tree[p]) {
            double mined=b.carbon[p]*.3;
            b.carbon[p]-=mined;
            w.u.cargo+=mined;
        }
    }
    double drain[N]={};
    Tree ordered[N];
    int valid=0;
    for(int i=0;i<nt;++i) {
        auto t=b.trees[i];
        int p=t.q, s=t.signed_age<0;
        if (t.signed_age!=tree[p]) continue; // replaced on seizure
        ordered[valid++]=t;
        blocked[p]=true;
        double income=0;
        for(int d=-1;d<8;d++) {
            int q=d==-1?p:grid.ring[p][d], j=occupied[q];
            bool quad=d>=0 && (d%2);
            if (quad) blocked[q]=true;
            if (std::abs(tree[p])==1) continue;
            if (j && all[j].side!=s && !all[j].u.planter) {
                double c=all[j].u.cargo*.1;
                income+=c;
                all[j].tax+=c;
            }
            if (quad && !tree[q] && (!j || all[j].u.planter || all[j].move)) {
                double c=b.carbon[q]*.0375;
                income+=c;
                drain[q]+=c;
            }
        }
        b.cash[s]+=income;
    }
    for (int p=0;p<N;p++) {
        double c=blocked[p]?max(0.,b.carbon[p]-drain[p]):min(100.,b.carbon[p]*1.03);
        b.carbon[p]=decimal(c,1000);
    }
    b.nt=0;
    for(int s=0;s<2;s++) {
        int trees=0;
        for(int i=0;i<valid;++i) if ((ordered[i].signed_age<0)==s) {
            b.trees[int(b.nt++)]=ordered[i];
            ++trees;
        }
        int m=0;
        for(int j=1;j<=n;++j) if (all[j].side==s && all[j].alive) {
            Unit u=all[j].u;
            u.cargo=max(0.,u.cargo-all[j].tax);
            b.units[s][m++]=u;
        }
        b.count[s]=m;
        b.cash[s]=decimal(b.cash[s],100);
        if (!trees && !m && b.cash[s]<30) b.done+=1<<s;
    }
    ++b.turn;
}
} // namespace

extern "C" int state_size() { return sizeof(State); }
extern "C" void advance(State* batch, const Order* a, int n) {
    for(int i=0;i<n;++i) step(batch[i],a[i]);
}

// Cheap continuation for offline labels. Decisions read public pieces, cash
// and a collector's current square, never hidden carbon along proposed routes.
namespace {
inline int dist(int a,int b) {
    int x=std::abs(a%15-b%15), y=std::abs(a/15-b/15);
    return min(x,15-x)+min(y,15-y);
}
inline int home(const State &b,int s,int p) {
    return min(dist(b.home[s][0],p),dist(b.home[s][1],p));
}
inline uint32_t mix(uint32_t x) {
    x^=x>>16; x*=0x7feb352dU; x^=x>>15; x*=0x846ca68bU;
    return x^(x>>16);
}
Order reply(const State &b,uint32_t seed) {
    Order out{};
    int trees[N]={}, base[N]={};
    for (int t=0;t<b.nt;t++) {
        auto &r=b.trees[t];
        trees[int(r.q)]=r.signed_age;
    }
    for(int i=0;i<2;i++) for(double p:b.home[i]) base[int(p)]=i+1;
    int left=299-b.turn;
    for (int i=0;i<2;i++) {
        int other=1-i;
        int reserved[N]={}, planters=0;
        double budget=b.cash[i];
        for (int j=0;j<b.count[i];j++) {
            auto u=b.units[i][j];
            int p=u.q, d0=home(b,i,p), best=0;
            uint32_t key=mix(seed+int(b.turn)*4567+31*p+i);
            double high=-1e20;
            planters+=int(u.planter);
            bool back=u.cargo>=(45+seed%56) || (u.cargo>0 && left<=d0+3);
            for(int a=0;a<5;a++) {
                int q=grid.dest[p][a], d=home(b,i,q);
                double v=double(mix(key+a)%1000)*.001;
                if (reserved[q]) v-=1000;
                if (u.planter) {
                    if (trees[q]*(1-2*i)<0 && budget>=20 && left>3)
                        v+=a?3.:7.;
                    else if (!a && (trees[q] || base[q] || left<9 || budget<20)) v-=3.;
                    else if (!a && b.nt<10) v+=.25;
                    for(int k=0;k<b.nt;++k) {
                        auto r=b.trees[k];
                        if ((r.signed_age<0)==other) v+=1./(1+dist(q,r.q));
                    }
                } else {
                    v+=(back?3.:u.cargo*.009)*(d0-d);
                    if (!a && !back) v+=b.carbon[p]*.06-.45;
                    if (base[q]==i+1 && u.cargo>0) v+=2.;
                    if (base[q]==other+1) v-=100;
                    if (trees[q]*(1-2*i)<0) v-=.6;
                }
                for (int k=0;k<b.count[other];k++) {
                    auto en=b.units[other][k];
                    int r=dist(q,en.q);
                    if (r>1) continue;
                    if (!en.planter && (u.planter || u.cargo>=en.cargo))
                        v-=(r?.7:1.)*(u.cargo>en.cargo?4.:1.);
                    else if (!u.planter) v+=r?.25:1.5;
                }
                if (v>high) { high=v; best=a; }
            }
            out.a[i][j]=best;
            reserved[grid.dest[p][best]]=1;
        }
        int n=b.count[i];
        for (int h=0;h<2 && n<10 && left>20 && budget>=30;h++) {
            if (reserved[int(b.home[i][h])]) continue;
            bool plant=left>50 && !planters && n>=3 && budget>=50;
            out.a[i][10+h]=plant ? 2 : 1;
            planters+=plant;
            budget-=30;
            n++;
        }
    }
    return out;
}

void ledger(const State& b, float* dst) {
    double transport=0, trees=0;
    for (int i=0;i<2;i++) for(int j=0;j<b.count[i];j++) {
        auto &u=b.units[i][j];
        if (home(b,i,u.q)<=299-b.turn) transport+=(1-2*i)*u.cargo;
    }
    for (int j=0;j<b.nt;j++) {
        double age=b.trees[j].signed_age;
        trees+=(age>0?1:-1)*min(1.,(51-std::abs(age))/15.);
    }
    dst[0]=b.cash[0]-b.cash[1];
    dst[1]=transport;
    dst[2]=b.count[0]-b.count[1];
    dst[3]=trees;
}
} // namespace

extern "C" void forks(const State* root, const Order* actions, const uint32_t* seeds,
                      int n, float* results) {
    for (int i=0;i<n;++i) {
        State b=*root;
        step(b,actions[i]);
        for(int h=1;h<=20;h++) {
            if (h==10 || h==20) ledger(b, results+i*8+(h==10?0:4));
            if (h==20) break;
            if (!b.done && b.turn<299) step(b,reply(b,seeds[i]));
        }
    }
}
