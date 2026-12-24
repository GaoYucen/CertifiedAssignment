'use strict'
class Heap{
  constructor(){this.a=[]}
  push(x){
    const a=this.a
    let k=a.length
    while(k>0&&a[(k-1)>>1]>x){a[k]=a[(k-1)>>1];k=(k-1)>>1}
    a[k]=x
  }
  pop(){
    const a=this.a,y=a[0],x=a.pop()
    if(a.length){
      let i=0
      for(let j=1;j<a.length;j=2*i+1){
        if(j+1<a.length&&a[j+1]<a[j])j++
        if(x<=a[j])break
        a[i]=a[j];i=j
      }
      a[i]=x
    }
    return y
  }
}
module.exports={Heap}
