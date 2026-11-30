#include "gpu.cuh"
#include "reference.hpp"
#include "mixed_precision.hpp"
#include <cuda_fp16.h>
#include <mma.h>
#include <cublas_v2.h>
#include <iomanip>
namespace wmma=nvcuda::wmma;
inline void blas_check(cublasStatus_t s){require(s==CUBLAS_STATUS_SUCCESS,"cuBLAS status "+std::to_string(int(s)));}
// Four independent warps per block. Each computes one complete 16x16 tile.
// All padded dimensions are multiples of 16; tile base pointers are 32-byte
// aligned, and every active warp executes identical WMMA collective operations.
__global__ void wmma16(const __half* a,const __half* b,float* c,int mp,int np,int kp){
    int tile=blockIdx.x*4+threadIdx.x/32;
    int tile_columns=np/16,total_tiles=(mp/16)*tile_columns;
    if(tile>=total_tiles)return; // Uniform across each warp; no block barriers.
    int row=(tile/tile_columns)*16,col=(tile%tile_columns)*16;
    wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> af;
    wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::row_major> bf;
    wmma::fragment<wmma::accumulator,16,16,16,float> cf;
    wmma::fill_fragment(cf,0.0f);
    for(int base=0;base<kp;base+=16){
        wmma::load_matrix_sync(af,a+std::size_t(row)*kp+base,kp);
        wmma::load_matrix_sync(bf,b+std::size_t(base)*np+col,np);
        wmma::mma_sync(cf,af,bf,cf);
    }
    wmma::store_matrix_sync(c+std::size_t(row)*np+col,cf,np,wmma::mem_row_major);
}
// Four warps compute a 64x64 block; each warp owns four 16x16 accumulators.
// Shared strides have a 16-half skew, preserving 32-byte row/tile alignment.
// No warp exits before a block barrier, including warps beyond padded M/N.
__global__ void wmma_shared64(const __half* a,const __half* b,float* c,int mp,int np,int kp){
    __shared__ __align__(32) __half as[64][48];
    __shared__ __align__(32) __half bs[32][80];
    int tid=threadIdx.x,warp=tid/32,warp_row=(warp/2)*32,warp_col=(warp%2)*32;
    int row_base=blockIdx.y*64,col_base=blockIdx.x*64;
    wmma::fragment<wmma::accumulator,16,16,16,float> accum[2][2];
    #pragma unroll
    for(int i=0;i<2;++i){
        #pragma unroll
        for(int j=0;j<2;++j)wmma::fill_fragment(accum[i][j],0.0f);
    }
    for(int base=0;base<kp;base+=32){
        for(int index=tid;index<64*32;index+=128){
            int ar=index/32,ak=index%32,bk=index/64,bc=index%64;
            as[ar][ak]=(row_base+ar<mp && base+ak<kp)?a[std::size_t(row_base+ar)*kp+base+ak]:__float2half_rn(0);
            bs[bk][bc]=(base+bk<kp && col_base+bc<np)?b[std::size_t(base+bk)*np+col_base+bc]:__float2half_rn(0);
        }
        __syncthreads();
        #pragma unroll
        for(int stage=0;stage<32;stage+=16){
            wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> af[2];
            wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::row_major> bf[2];
            #pragma unroll
            for(int i=0;i<2;++i){
                wmma::load_matrix_sync(af[i],&as[warp_row+i*16][stage],48);
                wmma::load_matrix_sync(bf[i],&bs[stage][warp_col+i*16],80);
            }
            #pragma unroll
            for(int i=0;i<2;++i){
                #pragma unroll
                for(int j=0;j<2;++j)wmma::mma_sync(accum[i][j],af[i],bf[j],accum[i][j]);
            }
        }
        __syncthreads(); // All consumers finish before the next cooperative load.
    }
    #pragma unroll
    for(int i=0;i<2;++i){
        #pragma unroll
        for(int j=0;j<2;++j){
            int row=row_base+warp_row+i*16,col=col_base+warp_col+j*16;
            // Uniform per warp; padded dimensions are multiples of 16.
            if(row<mp && col<np)wmma::store_matrix_sync(c+std::size_t(row)*np+col,accum[i][j],np,wmma::mem_row_major);
        }
    }
}
#ifdef TENSORFORGE_VECTOR_EXPERIMENT
#include "wmma_vector.cuh"
#endif

struct MixedBlas {
    cublasHandle_t handle{};
    MixedBlas(){blas_check(cublasCreate(&handle));
        blas_check(cublasSetMathMode(handle,CUBLAS_DEFAULT_MATH));}
    ~MixedBlas(){cublasDestroy(handle);}
};
int main(int argc,char** argv){try{
#ifdef TENSORFORGE_VECTOR_EXPERIMENT
    constexpr int candidates=4;
    const char* names[]={"wmma16","wmma_shared64","wmma_vector64","cublas_fp16_fp32"};
#else
    constexpr int candidates=3;
    const char* names[]={"wmma16","wmma_shared64","cublas_fp16_fp32"};
#endif
    const auto o=parse_wmma_options(std::vector<std::string>(argv+1,argv+argc),candidates);
    int device=0;CUDA(cudaGetDevice(&device));cudaDeviceProp prop{};CUDA(cudaGetDeviceProperties(&prop,device));
    require(prop.major>=7,"WMMA requires a Tensor Core-capable GPU (use the T4 allocation)");
    print_device();int mp=pad16(o.m),np=pad16(o.n),kp=pad16(o.k);
    std::cerr<<"input=fp16 accumulation=fp32 seed="<<o.seed<<" iterations="<<o.iterations
             <<" order="<<o.order<<" case="<<o.input_case<<" padded="<<mp<<"x"<<np<<"x"<<kp<<"\n";
    auto a=random_values(std::size_t(o.m)*o.k,o.seed),b=random_values(std::size_t(o.k)*o.n,o.seed+1);
    fill_input_case(a,b,o);
    std::vector<__half> ah(a.size()),bh(b.size());std::vector<float> aq(a.size()),bq(b.size());
    for(std::size_t i=0;i<a.size();++i){ah[i]=__float2half_rn(a[i]);aq[i]=__half2float(ah[i]);}
    for(std::size_t i=0;i<b.size();++i){bh[i]=__float2half_rn(b[i]);bq[i]=__half2float(bh[i]);}
    // The correctness oracle uses the exact values stored in the FP16 inputs.
    auto reference=gemm_reference(aq,bq,o.m,o.n,o.k);
    auto original_reference=gemm_reference(a,b,o.m,o.n,o.k);
    float input_error=std::max(max_absolute_difference(a,aq),max_absolute_difference(b,bq));
    float reference_error=max_absolute_difference(reference,original_reference);
    auto ap=pad_matrix(ah,o.m,o.k,mp,kp,__float2half_rn(0));
    auto bp=pad_matrix(bh,o.k,o.n,kp,np,__float2half_rn(0));
    DeviceBuffer<__half> da(ap.size()),db(bp.size());DeviceBuffer<float> dc(std::size_t(mp)*np);
    da.upload(ap);db.upload(bp);Events events;MixedBlas blas;float alpha=1,beta=0;
    const int selected=select_wmma_kernel(o.m,o.n,o.k);
    if(o.kernel=="auto")std::cerr<<"selection_policy=mixed-shape-v1 implementation="<<names[selected]<<"\n";
    auto launch=[&](int id){if(id==0){int tiles=(mp/16)*(np/16);
        wmma16<<<(tiles+3)/4,128>>>(da.data,db.data,dc.data,mp,np,kp);
    }else if(id==1){
        wmma_shared64<<<dim3((np+63)/64,(mp+63)/64),128>>>(da.data,db.data,dc.data,mp,np,kp);
#ifdef TENSORFORGE_VECTOR_EXPERIMENT
    }else if(id==2){
        wmma_vector64<<<dim3((np+63)/64,(mp+63)/64),128>>>(da.data,db.data,dc.data,mp,np,kp);
#endif
    }else{
        // Row-major AB is column-major B^T A^T with M and N swapped.
        blas_check(cublasGemmEx(blas.handle,CUBLAS_OP_N,CUBLAS_OP_N,np,mp,kp,&alpha,
            db.data,CUDA_R_16F,np,da.data,CUDA_R_16F,kp,&beta,dc.data,CUDA_R_32F,np,
            CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    }};
    std::cout<<std::setprecision(9)<<"kernel,m,n,k,padded_m,padded_n,padded_k,ms,useful_gflops,padded_gflops,max_abs_error,input_quantization_max_abs,reference_quantization_max_abs,wmma_work_factor\n";
    for(int position=0;position<candidates;++position){int id=(position+o.order-1)%candidates;
        if(o.kernel=="auto" && id!=selected)continue;
        // Poison the output so missing writes (including padded tiles) are visible.
        CUDA(cudaMemset(dc.data,0xff,dc.size*sizeof(float)));
        launch(id);CUDA(cudaGetLastError());CUDA(cudaDeviceSynchronize());auto full=dc.download();
        auto output=trim_matrix(full,o.m,o.n,mp,np);
        float error=compare(output,reference,5e-4f,3e-3f);
        for(int row=0;row<mp;++row)for(int col=0;col<np;++col)
            if(row>=o.m || col>=o.n)require(std::isfinite(full[std::size_t(row)*np+col])&&std::abs(full[std::size_t(row)*np+col])<=5e-4f,"nonzero/unwritten padded output");
        float ms=events.measure([&]{launch(id);},o.iterations);
        std::cout<<names[id]<<","<<o.m<<","<<o.n<<","<<o.k<<","<<mp<<","<<np<<","<<kp<<","<<ms
                 <<","<<2.0*o.m*o.n*o.k/(ms*1e6)<<","<<2.0*mp*np*kp/(ms*1e6)<<","<<error
                 <<","<<input_error<<","<<reference_error<<",";
        // Estimate scheduled custom WMMA work relative to padded-problem work.
        // cuBLAS's internal scheduling is unknown, so its field is left empty.
        if(id!=candidates-1)std::cout<<wmma_work_factor(id!=0,mp,np,kp);
        std::cout<<"\n";
    }
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
