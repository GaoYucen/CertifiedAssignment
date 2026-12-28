// Aligned scenario vectors. Immutable shared input index, not a query result cache.
struct RiskRecord {
    std::vector<double> values;
    double left=0, right=0, mean=0, upper=0;
};
static double tail_mean(std::vector<double>& v) {
    const int h=int(v.size()/8);
    auto first=v.end()-h;
    std::nth_element(v.begin(),first,v.end());
    double sum=0;
    for(auto it=first;it!=v.end();++it) sum+=*it;
    return sum/h;
}
struct RiskIndex {
    std::vector<RiskRecord> rows;
    int K;
    bool ev;
    RiskIndex(const WindField& field,bool road,uint32_t seed):K(field.K),ev(road){
        assert(K%16==0);
        rows.resize(ev?320:3840*3);
        Rng init(seed);
        const auto phase=init.next()*2*M_PI;
        for(int id=0;id<int(rows.size());++id){
            auto& z=rows[id]; z.values.resize(K);
            if(ev){
                Rng rng((id+1)*61987u ^ seed);
                int x=id%20,y=id/20;
                double base=8.5+2.2*sin(.35*x+phase)+1.8*cos(.4*y-phase);
                for(int k=0;k<K;++k){
                    double v=base+2.4*sin(2*M_PI*k/K+.25*x)+2.6*(rng.next()-.5);
                    z.values[k]=1/std::clamp(v,3.5,16.);
                }
            } else {
                auto& t=field.tiles[id/3];
                double speed=8+2*(id%3);
                const auto &a=t.d%2?t.v:t.u, &b=t.d%2?t.u:t.v;
                double sign=t.d<2?1:-1;
                for(int k=0;k<K;++k) z.values[k]=1/(sign*a[k]+sqrt(speed*speed-b[k]*b[k]));
            }
            for(int k=0;k<K;++k){
                z.mean+=z.values[k];
                if(k>=3*K/16 && k<5*K/16) z.left+=z.values[k];
                if(k>=11*K/16 && k<13*K/16) z.right+=z.values[k];
            }
            z.mean/=K; z.left*=8./K; z.right*=8./K;
            auto copy=z.values; z.upper=tail_mean(copy);
        }
    }
    const RiskRecord& at(int tile,int v)const{return rows[ev?tile:3*tile+(v-8)/2];}
    void eval(Atom& a,bool coarse,std::vector<double>& work)const{
        auto& rm=*a.meta;
        auto energy=[&](double t){return ev?rm.fixed+rm.f*t:rm.f*(rm.fixed+t);};
        if(coarse){
            double mean=0,l=0,r=0,h=0;
            for(auto [id,d]:rm.groups){
                auto& z=at(id,rm.speed);
                mean+=d*z.mean; l+=d*z.left; r+=d*z.right; h+=d*z.upper;
            }
            a.lo=std::max(a.lo,floor(energy(std::max({mean,l,r}))-1e-6));
            a.hi=std::min(a.hi,ceil(energy(h)+1e-6));
        }else{
            work.assign(K,0.);
            for(auto [id,d]:rm.groups){
                const auto& z=at(id,rm.speed).values;
                for(int k=0;k<K;++k) work[k]+=d*z[k];
            }
            double exact=round(energy(tail_mean(work)));
            assert(a.lo<=exact && exact<=a.hi);
            a.lo=a.hi=exact;
        }
        assert(a.lo<=a.hi);
    }
};
static RouteMeta road_meta(const std::vector<int>& path,bool shared){
    // Single EV class, 0.175 Wh/m and 2400 W.
    double length=100.*(path.size()-1);
    RouteMeta rm{2400./3600.,.175*length,length,10,shared,{}};
    for(size_t k=1;k<path.size();++k){
        int u=path[k-1],zone=(u%80)/4+20*(u/320);
        auto it=std::find_if(rm.groups.begin(),rm.groups.end(),[&](auto t){return t.first==zone;});
        if(it==rm.groups.end()) rm.groups.emplace_back(zone,100);
        else it->second+=100;
    }
    return rm;
}
