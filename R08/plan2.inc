    if(requested=="plan2"){
        // Probe the same dispersed edges as Plan. Estimate the unit work of
        // plausible contenders separately from a uniformly sampled route.
        const int samples=std::min(8,m);
        int groups=0, local=0;
        for(int h=0;h<samples;++h){
            int j=(h*m+m/2)/samples, i=((h*5)%samples*n+n/2)/samples;
            auto& a=Q.a[j*n+i];
            groups+=int(a.meta->groups.size());
            if(!Q.risk){
                int best[4]={-1,-1,-1,-1};
                for(int k=0;k<n;k++){
                    auto& x=Q.a[j*n+k];
                    if(x.lo+Q.r[j].lo>std::min(Q.p[j],Q.b[k]))continue;
                    int r=3;
                    if(best[r]>=0 && Q.a[j*n+best[r]].lo<=x.lo)continue;
                    while(r>0&&(best[r-1]<0||Q.a[j*n+best[r-1]].lo>x.lo)){
                        best[r]=best[r-1];--r;
                    }
                    best[r]=k;
                }
                int cnt=0,sum=0;
                for(int k:best)if(k>=0){cnt++;sum+=Q.a[j*n+k].meta->groups.size();}
                local+=cnt?(sum+cnt-1)/cnt:int(a.meta->groups.size());
            }
            Q.refine(a);Q.refine(a);
        }
        double t2=Q.stats.tEvalL2/samples;
        double rows=double(m)*n;
        double tile=t2*samples/std::max(groups,1);
        bool scalar=!Q.risk&&(!Q.gust||Q.cachedGust);
        double dense=scalar? (rows*(0.000095+0.00000006*m)+tile*Q.has_ex.size())
                           : rows*t2+rows*0.00004;
        double contender=Q.risk?t2:t2*std::min(1.,double(local)/std::max(1,groups));
        double lazy=rows*(0.00008+0.00000018*m)+1.5*m*contender;
        double verify=rows*(0.000035+0.00000010*m);
        // Small margin for branch/queue overhead in the cheap scalar regime.
        // If the entire scalar cache costs <=32 scenario terms per pair,
        // prefer full evaluation even on a noisy probe.
        bool smallCache=scalar&&double(Q.has_ex.size())*Q.F->K<=32.*rows;
        if(smallCache||dense<=(scalar?1.15:1.)*lazy)Q.selected="dense";
        else if((Q.risk?1.:.45)*m*contender>verify)Q.selected="adapt+";
        else if(m*t2<.04*lazy)Q.selected="queue+";
        else Q.selected="shift";
        Q.direct=Q.selected=="dense";
        Q.probe=t2;Q.decision=now_ms()-tStart;
    }
