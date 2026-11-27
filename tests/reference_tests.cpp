#include "reference.hpp"
int main() { try {
    compare(gemm_reference({1,2,3,4,5,6},{7,8,9,10,11,12},2,2,3),{58,64,139,154},0,0);
    compare(gemm_reference({-2},{3},1,1,1),{-6},0,0);
    bool rejected=false; try { gemm_reference({}, {}, 0,2,3); } catch(const std::exception&) {rejected=true;}
    require(rejected,"invalid shape accepted");
    std::cout<<"TensorForge reference tests passed\n";
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;} }
