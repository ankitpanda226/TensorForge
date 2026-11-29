#include "reference.hpp"
#include "benchmark_options.hpp"
int main() { try {
    compare(gemm_reference({1,2,3,4,5,6},{7,8,9,10,11,12},2,2,3),{58,64,139,154},0,0);
    compare(gemm_reference({-2},{3},1,1,1),{-6},0,0);
    bool rejected=false; try { gemm_reference({}, {}, 0,2,3); } catch(const std::exception&) {rejected=true;}
    require(rejected,"invalid shape accepted");
    auto options=parse_benchmark_options({"31","17","65","--seed","19","--iterations","50","--order","4"});
    require(options.m==31 && options.n==17 && options.k==65 && options.seed==19 && options.iterations==50 && options.order==4,"benchmark option parsing");
    for(const auto& args:std::vector<std::vector<std::string>>{{"1"},{"--seed"},{"--iterations","0"},{"--order","7"},{"--seed","1","--seed","2"},{"--unknown","1"},{"--kernel","missing"}}){
        bool bad=false;try{parse_benchmark_options(args);}catch(const std::exception&){bad=true;}require(bad,"invalid benchmark args accepted");
    }
    require(parse_benchmark_options({"--kernel","auto"}).kernel=="auto","auto option");
    // Representative cases are from measured job-3749 behavior, not new timings.
    require(select_custom_kernel(1024,1024,1024)==3,"large output policy");
    require(select_custom_kernel(64,64,1024)==0,"small long-K output policy");
    require(select_custom_kernel(128,128,128)==1,"small square policy");
    for(int m:{1,63,64,65,255,256,4096})for(int n:{1,63,65,256})for(int k:{1,33,64,128,1024}){
        int choice=select_custom_kernel(m,n,k);require(choice>=0 && choice<4,"selection must name a custom kernel");
    }
    std::cout<<"TensorForge reference tests passed\n";
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;} }
