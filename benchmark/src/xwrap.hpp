#include <atomic>
#include <climits>
#include <thread>
#include <list>
#include <set>
#include <random>
#include <unordered_set>
#include "xw/utils.cpp"
#include "xw/x_wim.cpp"

// One invocation in the authors' public executable occupies a process.
// Reset all mutable cross-call state to its original initial values.
static void reset_xw(){
    duration=old_duration=std::chrono::microseconds(0);
    start_time={};end_time={};
    old_matching_size=matching_size=delta_matching_size=useful_search=useless_search=0;
    change_num_of_threads=not_change_side=old_exposed=0;
    flag_left=max_thread=turn_on_mode=1;
    in_mode=change_mode=perfect=false;
    average_time=time_flag=L_average_time=R_average_time=L_average_time_mode=R_average_time_mode=0;
    time_flag_x=3;
}
static RunResult xw_run(QueryEnv& q){
    const double start=now_ms();
    q.direct=true;
    for(auto& r:q.r)q.refine(r);
    for(auto& a:q.a)q.refine(a);
    double b=now_ms();
    const int m=q.m,n=q.n,h=std::max(m,n);
    // Weight equals saving over deferral. Zero-weight filler edges
    // complete every partial matching, including when m != n.
    Graph g(2*h);
    std::vector<int> left(h),right(h),label(2*h),M(2*h,-1);
    g.rowOffsets.resize(2*h+1);
    g.columnIndices.resize(2*h*h);
    g.weights.resize(2*h*h);
    for(int i=0;i<=2*h;i++)g.rowOffsets[i]=h*i;
    for(int j=0;j<h;++j){
        left[j]=j;right[j]=h+j;
        for(int i=0;i<h;++i){
            int w=0;
            if(j<m && i<n){
                double c=q.a[j*n+i].lo+q.r[j].lo;
                if(c<=q.b[i] && c<q.p[j]){
                    double saving=q.p[j]-c;
                    assert(saving<INT_MAX/8 && saving==std::floor(saving));
                    w=int(saving);
                }
            }
            int a=j*h+i,d=(h+i)*h+j;
            g.columnIndices[a]=h+i;g.columnIndices[d]=j;
            g.weights[a]=g.weights[d]=w;
        }
    }
    reset_xw();
    double t=now_ms();
    initialize_label(g,left,label);
    x_wim_find_biparatite_MWPM(g,M,left,label,right);
    double opt=now_ms()-t;
    std::vector<int> match(m,-1);
    for(int j=0;j<h;++j){
        int i=M[j]-h;
        assert(i>=0&&i<h&&M[h+i]==j);
        if(j<m && i<n && g.weights[j*h+i]>0)match[j]=i;
    }
    q.graph_ms=t-b;
    return {std::move(match),now_ms()-start,q.stats.tEvalL1,q.stats.tEvalL2,opt,0.,1,
        q.stats.coarse,q.stats.fine,q.stats.returns};
}
