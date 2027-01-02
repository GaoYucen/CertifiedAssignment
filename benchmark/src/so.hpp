// Adapted from Sakaue & Oki, ICML 2023 (see ICML23_LICENSE.md).
// Dual variables satisfy d[i]-d[n+j]>=weight(i,j). All weights integral.
namespace SO {
using Vec=std::vector<int>;
using Real=std::vector<double>;
struct Solution {Vec M,d; int rounds;};
static Vec project(const Vec&w,const Real&p,int n){
 double eps=-1e60;
 for(int i=0;i<n;i++)for(int j=0;j<n;j++) eps=std::max(eps,w[i*n+j]-p[i]+p[n+j]);
 Vec d(2*n);
 for(int i=0;i<2*n;i++)d[i]=int(std::nearbyint(p[i]+(i<n?.5:-.5)*eps));
 // Ties to even in the reference can leave an integer slack of -1.
 int fix=0;
 for(int i=0;i<n;i++)for(int j=0;j<n;j++)fix=std::max(fix,w[i*n+j]-d[i]+d[n+j]);
 for(int i=0;i<n;i++) d[i]+=fix;
 return d;
}
static Solution solve(const Vec&w,Vec d,int n){
 Vec M(n,-1),N(n,-1),Q(n),par(n),seen(n),slack(n),arg(n);
 int rounds=1,size=0;
 // Retain tight matches after each minimum-cover update. Continue
 // from the alternating forest until a free right vertex appears.
 while(size<n){
  int a=0,b=0;
  for(int i=0;i<n;i++){seen[i]=M[i]<0;if(seen[i])Q[b++]=i;}
  std::fill(par.begin(),par.end(),-1);
  std::fill(slack.begin(),slack.end(),1000000000);
  int end=-1;
  auto reach=[&](int j){
   par[j]=arg[j];
   if(N[j]<0)end=j;
   else if(!seen[N[j]]){seen[N[j]]=1;Q[b++]=N[j];}
  };
  for(;;){
   while(a<b&&end<0){
    int i=Q[a++];
    for(int j=0;j<n;j++)if(par[j]<0){
     int v=d[i]-d[n+j]-w[i*n+j];assert(v>=0);
     if(v<slack[j]){slack[j]=v;arg[j]=i;}
     if(!v){reach(j);if(end>=0)break;}
    }
   }
   if(end>=0)break;
   int delta=1000000000;
   for(int j=0;j<n;j++)if(par[j]<0)delta=std::min(delta,slack[j]);
   assert(delta>0&&delta<1000000000);
   ++rounds;
   for(int i=0;i<n;i++)if(!seen[i])d[i]+=delta;
   for(int j=0;j<n;j++)if(par[j]<0){d[n+j]+=delta;slack[j]-=delta;}
   for(int j=0;j<n&&end<0;j++)if(par[j]<0&&!slack[j])reach(j);
  }
  while(end>=0){int i=par[end],old=M[i];M[i]=end;N[end]=i;end=old;}
  ++size;
 }
 return {M,d,rounds};
}
// Same optimal-set distance gradient via shortest paths reweighted
// by an optimal dual. Reverse matched arcs have reduced length zero.
static std::pair<int,int> endpoints(const Vec&w,const Solution&s,const Real&p,int n){
 Real h(2*n),dist(2*n);
 Vec src(2*n),used(2*n),N(n);
 for(int i=0;i<n;i++)N[s.M[i]]=i;
 for(int i=0;i<2*n;i++){h[i]=s.d[i]-p[i];dist[i]=-h[i];src[i]=i;}
 for(int t=0;t<2*n;t++){
  int u=-1;
  for(int k=0;k<2*n;k++)if(!used[k]&&(u<0||dist[k]<dist[u]))u=k;
  used[u]=1;
  auto relax=[&](int v,int z){
   assert(z>=0);
   if(dist[v]>dist[u]+z+1e-10){dist[v]=dist[u]+z+1e-10;src[v]=src[u];}
  };
  if(u<n)for(int j=0;j<n;j++)relax(n+j,s.d[u]-s.d[n+j]-w[u*n+j]);
  else relax(N[u-n],0);
 }
 int v=0;
 for(int j=1;j<2*n;j++)if(dist[j]+h[j]<dist[v]+h[v])v=j;
 return {src[v],v};
}
}
