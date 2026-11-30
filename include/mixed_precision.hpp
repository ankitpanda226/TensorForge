#pragma once
#include "common.hpp"
struct WmmaOptions {
    int m=256,n=256,k=256,seed=1,iterations=20,order=1;
    std::string input_case="random",kernel="all";
};
inline WmmaOptions parse_wmma_options(const std::vector<std::string>& args,int candidates=3){
    WmmaOptions o;std::size_t i=0;
    if(!args.empty() && args[0].rfind("--",0)!=0){
        require(args.size()>=3,"expected M N K");
        o.m=positive(args[0].c_str(),4096);o.n=positive(args[1].c_str(),4096);o.k=positive(args[2].c_str(),4096);i=3;
    }
    std::vector<std::string> seen;
    while(i<args.size()){
        std::string flag=args[i++];require(i<args.size(),"missing value for "+flag);
        require(std::find(seen.begin(),seen.end(),flag)==seen.end(),"duplicate option "+flag);seen.push_back(flag);
        if(flag=="--seed")o.seed=positive(args[i].c_str(),1000000);
        else if(flag=="--iterations")o.iterations=positive(args[i].c_str(),10000);
        else if(flag=="--order")o.order=positive(args[i].c_str(),candidates);
        else if(flag=="--kernel"){
            o.kernel=args[i];require(o.kernel=="all"||o.kernel=="auto","unknown WMMA kernel mode");
        }
        else if(flag=="--case"){
            o.input_case=args[i];require(o.input_case=="random"||o.input_case=="identity"||o.input_case=="cancellation","unknown input case");
        }else throw std::runtime_error("unknown option "+flag);
        ++i;
    }return o;
}
inline int pad16(int n){require(n>0 && n<=4096,"dimension outside supported range");return ((n+15)/16)*16;}
// mixed-shape-v1: frozen from job 3752 before fresh-shape evaluation.
// Select custom kernels only; logical dimensions decide before any timing.
inline int select_wmma_kernel(int m,int n,int k){
    require(m>0 && n>0 && k>0 && m<=4096 && n<=4096 && k<=4096,"invalid selection shape");
    return m>=128 && n>=128 && k>=256 && std::size_t(m)*n>=512*512 ? 1 : 0;
}
inline double wmma_work_factor(bool shared64,int mp,int np,int kp){
    require(mp>0 && np>0 && kp>0,"invalid WMMA work shape");
    if(!shared64)return 1;
    double scheduled_m=((mp+63)/64)*64,scheduled_n=((np+63)/64)*64,scheduled_k=((kp+31)/32)*32;
    return scheduled_m*scheduled_n*scheduled_k/(double(mp)*np*kp);
}
template<class T> std::vector<T> pad_matrix(const std::vector<T>& dense,int rows,int cols,int padded_rows,int padded_cols,T zero){
    require(rows>0 && cols>0 && padded_rows>=rows && padded_cols>=cols,"invalid padding shape");
    require(dense.size()==std::size_t(rows)*cols,"padding input size");
    std::vector<T> result(std::size_t(padded_rows)*padded_cols,zero);
    for(int r=0;r<rows;++r)std::copy_n(dense.begin()+std::size_t(r)*cols,cols,result.begin()+std::size_t(r)*padded_cols);
    return result;
}
inline std::vector<float> trim_matrix(const std::vector<float>& padded,int rows,int cols,int padded_rows,int padded_cols){
    require(rows>0 && cols>0 && padded_rows>=rows && padded_cols>=cols,"invalid trim shape");
    require(padded.size()==std::size_t(padded_rows)*padded_cols,"trim input size");
    std::vector<float> dense(std::size_t(rows)*cols);
    for(int r=0;r<rows;++r)std::copy_n(padded.begin()+std::size_t(r)*padded_cols,cols,dense.begin()+std::size_t(r)*cols);
    return dense;
}
inline float max_absolute_difference(const std::vector<float>& a,const std::vector<float>& b){
    require(a.size()==b.size(),"error metric size mismatch");float error=0;
    for(std::size_t i=0;i<a.size();++i){require(std::isfinite(a[i])&&std::isfinite(b[i]),"nonfinite reference/input");error=std::max(error,std::abs(a[i]-b[i]));}return error;
}
inline void fill_input_case(std::vector<float>& a,std::vector<float>& b,const WmmaOptions& o){
    require(a.size()==std::size_t(o.m)*o.k && b.size()==std::size_t(o.k)*o.n,"input case shape");
    if(o.input_case=="identity"){
        std::fill(a.begin(),a.end(),0);
        for(int i=0;i<std::min(o.m,o.k);++i)a[std::size_t(i)*o.k+i]=1;
    }else if(o.input_case=="cancellation"){
        for(int row=0;row<o.m;++row)for(int t=0;t<o.k;++t)a[std::size_t(row)*o.k+t]=(t%2)?-.25f:.25f;
        std::fill(b.begin(),b.end(),.125f);
    }
}
