// Exact rectangular adaptations, written from the papers.
// IKM (Abeywickrama et al., PVLDB 2021, Algs. 1-3) and
// OTC (Aakash & Saha, ICAPS 2022, Alg. 1). Nonnegative integral costs.
// Each row has one extra private column. Only occupied columns can
// acquire a positive price. Edge queries share a row's service cache.
static RunResult external_km(QueryEnv& q, bool otc) {
    const double start=now_ms();
    const int m=q.m,n=q.n,N=n+m;
    std::vector<double> u(m),p(N),c(m*n);
    std::vector<int> owner(N,-1),mate(m,-1),parent(N),tree;
    std::vector<unsigned char> reached(m),known(m*n);
    std::vector<std::vector<int>> order(m);
    auto lower=[&](int j,int i){
        double v=q.a[j*n+i].lo+q.r[j].lo;
        return v<=q.b[i]?v:INF;
    };
    // Each selected minimum may progress through L1 before buying L2.
    // On return, c is a valid key, even if other keys for this row
    // still contain older (weaker) service bounds.
    auto advance=[&](int j,int i){
        int k=j*n+i;
        Atom &a=q.a[k],&r=q.r[j];
        double fresh=lower(j,i);
        if(fresh==c[k] && fresh!=INF){
            if(!a.level && a.lo<a.hi) q.refine(a);
            else if(r.lo<r.hi) q.refine(r);
            else if(a.lo<a.hi) q.refine(a);
            fresh=lower(j,i);
        }
        c[k]=fresh;
        known[k]=(fresh==INF || (a.lo==a.hi && r.lo==r.hi));
    };
    for(int j=0;j<m;++j){
        if(!q.r[j].level) q.refine(q.r[j]);
        for(int i=0;i<n;++i){
            int k=j*n+i;
            c[k]=lower(j,i);
            known[k]=c[k]==INF;
            if(!known[k]) order[j].push_back(i);
        }
        auto less=[&](int x,int y){
            double a=c[j*n+x],b=c[j*n+y];
            return a==b?x<y:a<b;
        };
        if(!otc) std::sort(order[j].begin(),order[j].end(),less);
        else {
            // Explore minimum actual cost for each row, including ties.
            auto gt=[&](int x,int y){return less(y,x);};
            auto& h=order[j]; std::make_heap(h.begin(),h.end(),gt);
            u[j]=q.p[j];
            while(!h.empty() && c[j*n+h.front()]<=u[j]){
                std::pop_heap(h.begin(),h.end(),gt);
                int i=h.back(),k=j*n+i;
                advance(j,i);
                if(known[k]){u[j]=std::min(u[j],c[k]);h.pop_back();}
                else std::push_heap(h.begin(),h.end(),gt);
            }
        }
    }
    const std::vector<double> initial=otc?std::vector<double>{}:c;
    for(int size=0;size<m;){
        std::fill(parent.begin(),parent.end(),-1);
        std::fill(reached.begin(),reached.end(),0);
        tree.clear();
        int end=-1;
        auto visit=[&](int j,int i){
            parent[i]=j;
            int t=owner[i];
            if(t<0) end=i;
            else if(!reached[t]){reached[t]=1;tree.push_back(t);}
        };
        for(int root=0;root<m&&end<0;root++){
            if(mate[root]>=0)continue;
            size_t pos=tree.size();
            tree.push_back(root);reached[root]=1;
            while(pos<tree.size() && end<0){
                int j=tree[pos++];
                for(int i=0;i<n&&end<0;++i){
                    if(parent[i]>=0 || mate[j]==i)continue;
                    int k=j*n+i;
                    while(!known[k] && c[k]+p[i]<=u[j])advance(j,i);
                    if(c[k]+p[i]==u[j])visit(j,i);
                }
                if(end<0 && mate[j]!=n+j && q.p[j]+p[n+j]==u[j])visit(j,n+j);
            }
        }
        if(end>=0){
            for(int i=end;i>=0;){
                int j=parent[i],old=mate[j];
                owner[i]=j;mate[j]=i;i=old;
            }
            ++size;continue;
        }
        double delta=INF;
        for(int j:tree){
            if(parent[n+j]<0)delta=std::min(delta,q.p[j]+p[n+j]-u[j]);
            for(int i=0;i<n;i++){
                int k=j*n+i;
                if(parent[i]<0 && known[k])delta=std::min(delta,c[k]+p[i]-u[j]);
            }
        }
        if(!otc){
            // The initial sorted key remains a lower bound even after refresh.
            for(int j:tree)for(int i:order[j]){
                int k=j*n+i;
                if(initial[k]-u[j]>=delta)break;
                if(parent[i]>=0)continue;
                while(!known[k] && c[k]+p[i]-u[j]<delta)advance(j,i);
                if(known[k])delta=std::min(delta,c[k]+p[i]-u[j]);
            }
        }else{
            // Only slacks able to reach the best already exact cut edge
            // can determine the update. Reinsert after a bound increases.
            using Item=std::pair<double,int>;
            std::priority_queue<Item,std::vector<Item>,std::greater<Item>> heap;
            for(int j:tree)for(int i=0;i<n;++i){
                int k=j*n+i;
                if(parent[i]>=0 || known[k])continue;
                double d=c[k]+p[i]-u[j];
                if(d<=delta)heap.emplace(d,k);
            }
            while(!heap.empty() && heap.top().first<=delta){
                int k=heap.top().second,j=k/n,i=k%n;heap.pop();
                advance(j,i);
                double d=c[k]+p[i]-u[j];
                if(known[k])delta=std::min(delta,d);
                else if(d<=delta)heap.emplace(d,k);
            }
        }
        assert(delta>0 && delta<INF);
        for(int j:tree)u[j]+=delta;
        for(int i=0;i<N;++i)if(parent[i]>=0)p[i]+=delta;
    }
    for(int j=0;j<m;++j){
        if(mate[j]>=n){assert(mate[j]==n+j);mate[j]=-1;}
        else assert(mate[j]>=0 && known[j*n+mate[j]]);
    }
    double ms=now_ms()-start;
    return {std::move(mate),ms,q.stats.tEvalL1,q.stats.tEvalL2,
        ms-q.stats.tEvalL1-q.stats.tEvalL2,0.,1,q.stats.coarse,q.stats.fine,q.stats.returns};
}
