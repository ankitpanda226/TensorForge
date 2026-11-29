#pragma once
#include "common.hpp"
struct BenchmarkOptions {
    int m=256,n=256,k=256,seed=1,iterations=20,order=1;
};
inline BenchmarkOptions parse_benchmark_options(const std::vector<std::string>& args){
    BenchmarkOptions options;std::size_t i=0;
    if(!args.empty() && args[0].rfind("--",0)!=0){
        require(args.size()>=3,"expected M N K");
        options.m=positive(args[0].c_str(),4096);
        options.n=positive(args[1].c_str(),4096);
        options.k=positive(args[2].c_str(),4096);i=3;
    }
    std::vector<std::string> seen;
    while(i<args.size()){
        const auto flag=args[i++];require(i<args.size(),"missing value for "+flag);
        require(std::find(seen.begin(),seen.end(),flag)==seen.end(),"duplicate option "+flag);
        seen.push_back(flag);
        if(flag=="--seed")options.seed=positive(args[i].c_str(),1000000);
        else if(flag=="--iterations")options.iterations=positive(args[i].c_str(),10000);
        else if(flag=="--order")options.order=positive(args[i].c_str(),4);
        else throw std::runtime_error("unknown option "+flag);
        ++i;
    }
    return options;
}
