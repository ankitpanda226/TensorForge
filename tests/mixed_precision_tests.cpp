#include "mixed_precision.hpp"
#include "reference.hpp"
int main(){try{
    for(int n:{1,15,16,17,31,32,4096}){int p=pad16(n);require(p>=n && p%16==0 && p-n<16,"tile padding");}
    auto padded=pad_matrix<float>({1,2,3,4,5,6},2,3,16,16,0);
    compare(trim_matrix(padded,2,3,16,16),{1,2,3,4,5,6},0,0);
    for(int r=0;r<16;++r)for(int c=0;c<16;++c)if(r>=2||c>=3)require(padded[r*16+c]==0,"zero padding");
    WmmaOptions o;o.m=2;o.n=3;o.k=3;o.input_case="identity";
    std::vector<float> a(6),b={1,2,3,4,5,6,7,8,9};fill_input_case(a,b,o);
    compare(gemm_reference(a,b,2,3,3),{1,2,3,4,5,6},0,0);
    o.input_case="cancellation";fill_input_case(a,b,o);
    compare(gemm_reference(a,b,2,3,3),std::vector<float>(6,.03125f),0,0);
    auto options=parse_wmma_options({"17","19","33","--seed","9","--iterations","7","--order","2","--case","identity"});
    require(options.m==17 && options.n==19 && options.k==33 && options.seed==9 && options.iterations==7 && options.order==2 && options.input_case=="identity","WMMA options");
    for(const auto& args:std::vector<std::vector<std::string>>{{"1"},{"--order","4"},{"--case","bad"},{"--iterations","0"},{"--seed","1","--seed","2"}}){
        bool rejected=false;try{parse_wmma_options(args);}catch(const std::exception&){rejected=true;}require(rejected,"bad WMMA args accepted");}
    require(parse_wmma_options({"--order","4"},4).order==4,"vector four-candidate rotation");
    bool rejected=false;try{pad16(0);}catch(const std::exception&){rejected=true;}require(rejected,"zero dimension accepted");
    rejected=false;try{trim_matrix({1},2,3,16,16);}catch(const std::exception&){rejected=true;}require(rejected,"bad trim size accepted");
    require(wmma_work_factor(false,16,16,16)==1,"direct WMMA factor");
    require(parse_wmma_options({"--kernel","auto"}).kernel=="auto","auto mode options");
    require(select_wmma_kernel(512,512,256)==1,"shared threshold");
    require(select_wmma_kernel(511,513,256)==0,"output area below threshold");
    require(select_wmma_kernel(512,513,255)==0,"reduction below threshold");
    require(select_wmma_kernel(128,2048,256)==1,"rectangular shared candidate");
    require(select_wmma_kernel(127,4096,256)==0,"narrow output direct");
    require(select_wmma_kernel(4096,64,1024)==0,"narrow transposed output direct");
    require(wmma_work_factor(true,16,16,16)==32,"partial WMMA block work");
    require(wmma_work_factor(true,64,64,32)==1,"full shared block work");
    require(std::abs(wmma_work_factor(true,128,144,48)-(128.0*192*64/(128*144*48)))<1e-12,"ragged WMMA work factor");
    // Every 16-byte staging chunk must be aligned and cover each tile element once.
    std::vector<int> seen_a(64*32,0),seen_b(32*64,0);
    for(int index=0;index<256;++index){int ar=index/4,ak=(index%4)*8,bk=index/8,bc=(index%8)*8;
        require(((ar*48+ak)*2)%16==0 && ((bk*80+bc)*2)%16==0,"vector shared alignment");
        for(int j=0;j<8;++j){++seen_a[ar*32+ak+j];++seen_b[bk*64+bc+j];}}
    require(std::all_of(seen_a.begin(),seen_a.end(),[](int n){return n==1;})&&std::all_of(seen_b.begin(),seen_b.end(),[](int n){return n==1;}),"vector tile coverage");
    std::cout<<"Mixed precision layout/options tests passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
