// Expose gatagat/lap column duals. Neural seed replaces the initial
// column-reduction heuristic by tight-edge matching on feasible labels.
#include <algorithm>
#include <cassert>
#include <vector>
#include <cmath>
#include "lapjv.cpp"
extern "C" int runJV(int n,double* costs,int* x,double* u,const double* seed,double tau,double* metrics){
 std::vector<double*> a(n);
 std::vector<int> freeRows(n),y(n,-1);
 std::vector<double> v(n);
 for(int i=0;i<n;i++)a[i]=costs+n*i;
 int nf=0,nt=0;
 if(seed){
  for(int j=0;j<n;j++){
   double best=1e90;
   for(int i=0;i<n;i++)best=std::min(best,a[i][j]-seed[i]);
   v[j]=best;
  }
  for(int i=0;i<n;i++){
   x[i]=-1;
   for(int j=0;j<n;j++)if(a[i][j]-seed[i]==v[j]){
    ++nt;
    if(x[i]<0&&y[j]<0){x[i]=j;y[j]=i;}
   }
   if(x[i]<0)freeRows[nf++]=i;
  }
 }
 metrics[0]=double(nt)/n;
 metrics[1]=seed&&metrics[0]<tau;
 if(!seed||metrics[1]){
  nf=_ccrrt_dense(n,a.data(),freeRows.data(),x,y.data(),v.data());assert(nf>=0);
 }
 metrics[2]=n-nf;
 for(int i=0;nf>0&&i<2;i++){
  nf=_carr_dense(n,a.data(),nf,freeRows.data(),x,y.data(),v.data());assert(nf>=0);
 }
 metrics[3]=nf;
 if(nf>0){int rc=_ca_dense(n,a.data(),nf,freeRows.data(),x,y.data(),v.data());assert(!rc);}
 for(int i=0;i<n;i++){assert(x[i]>=0&&x[i]<n);u[i]=a[i][x[i]]-v[x[i]];}
 return 0;
}
