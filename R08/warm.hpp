#include "so.hpp"
static SO::Real pred23;
static RunResult warm_run(QueryEnv& q,bool learned){
 const double start=now_ms();
 q.direct=true;
 for(auto& r:q.r)q.refine(r);
 for(auto& a:q.a)q.refine(a);
 const int n=q.n;assert(n==q.m&&n==256);
 const double after_eval=now_ms();
 SO::Vec w(n*n);
 for(int i=0;i<n;i++)for(int j=0;j<n;j++){
  const double c=q.a[i*n+j].lo+q.r[i].lo;
  w[i*n+j]=c<=q.b[j]?int(std::max(0.,q.p[i]-c)):0;
 }
 q.graph_ms=now_ms()-after_eval;
 double clock=now_ms();
 auto d=SO::project(w,learned?pred23:SO::Real(2*n,0.),n);
 q.decision=now_ms()-clock;
 clock=now_ms();
 auto res=SO::solve(w,std::move(d),n);
 double opt=now_ms()-clock;
 for(int i=0;i<n;i++)if(!w[i*n+res.M[i]])res.M[i]=-1;
 return {std::move(res.M),now_ms()-start,q.stats.tEvalL1,q.stats.tEvalL2,opt,0,res.rounds,q.stats.coarse,q.stats.fine,q.stats.returns};
}
