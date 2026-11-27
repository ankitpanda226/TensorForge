#pragma once
#include "common.hpp"
inline std::vector<float> gemm_reference(const std::vector<float>& a,const std::vector<float>& b,int m,int n,int k) {
    require(m>0&&n>0&&k>0,"dimensions must be positive");
    require(a.size()==std::size_t(m)*k && b.size()==std::size_t(k)*n,"input size");
    std::vector<float> c(std::size_t(m)*n);
    for(int i=0;i<m;++i) for(int j=0;j<n;++j) {
        double sum=0; for(int t=0;t<k;++t) sum+=double(a[i*k+t])*b[t*n+j]; c[i*n+j]=float(sum);
    }
    return c;
}
