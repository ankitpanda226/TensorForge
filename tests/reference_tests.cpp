#include "reference.hpp"
#include "benchmark_options.hpp"
int main() { try {
    compare(gemm_reference({1,2,3,4,5,6},{7,8,9,10,11,12},2,2,3),{58,64,139,154},0,0);
    compare(gemm_reference({-2},{3},1,1,1),{-6},0,0);
    bool rejected=false; try { gemm_reference({}, {}, 0,2,3); } catch(const std::exception&) {rejected=true;}
    require(rejected,"invalid shape accepted");
    auto options=parse_benchmark_options({"31","17","65","--seed","19","--iterations","50","--order","4"});
    require(options.m==31 && options.n==17 && options.k==65 && options.seed==19 && options.iterations==50 && options.order==4,"benchmark option parsing");
    for(const auto& args:std::vector<std::vector<std::string>>{{"1"},{"--seed"},{"--iterations","0"},{"--order","5"},{"--seed","1","--seed","2"},{"--unknown","1"}}){
        bool bad=false;try{parse_benchmark_options(args);}catch(const std::exception&){bad=true;}require(bad,"invalid benchmark args accepted");
    }
    std::cout<<"TensorForge reference tests passed\n";
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;} }
