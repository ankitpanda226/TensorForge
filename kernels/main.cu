#include "gpu.cuh"
#include "reference.hpp"
#include "benchmark_options.hpp"
#include <array>
#include <iomanip>
#include <cublas_v2.h>
inline void blas(cublasStatus_t s){ require(s==CUBLAS_STATUS_SUCCESS,"cuBLAS failure "+std::to_string(int(s))); }
__global__ void naive(const float* a,const float* b,float* c,int m,int n,int k){
    int row=blockIdx.y*blockDim.y+threadIdx.y,col=blockIdx.x*blockDim.x+threadIdx.x;
    if(row<m&&col<n){ float sum=0;for(int t=0;t<k;++t) sum=fmaf(a[row*k+t],b[t*n+col],sum);c[row*n+col]=sum; }
}
template<int T> __global__ void tiled(const float* a,const float* b,float* c,int m,int n,int k){
    __shared__ float as[T][T],bs[T][T];
    int x=threadIdx.x,y=threadIdx.y,row=blockIdx.y*T+y,col=blockIdx.x*T+x;float sum=0;
    for(int base=0;base<k;base+=T){
        as[y][x]=(row<m&&base+x<k)?a[row*k+base+x]:0;
        bs[y][x]=(base+y<k&&col<n)?b[(base+y)*n+col]:0;
        __syncthreads();
        #pragma unroll
        for(int t=0;t<T;++t) sum=fmaf(as[y][t],bs[t][x],sum);
        __syncthreads();
    }
    if(row<m&&col<n)c[row*n+col]=sum;
}
// 64x64 outputs per block; every thread owns 4x4 strided accumulators.
// A is padded to avoid bank conflicts between thread rows. B accesses broadcast
// across thread rows while adjacent thread columns read adjacent banks.
__global__ void register_tiled64(const float* a,const float* b,float* c,int m,int n,int k){
    __shared__ float as[64][17],bs[16][64];
    int x=threadIdx.x,y=threadIdx.y,tid=y*16+x;
    int row_base=blockIdx.y*64,col_base=blockIdx.x*64;
    float accum[4][4]={};
    for(int base=0;base<k;base+=16){
        for(int index=tid;index<64*16;index+=256){
            int ar=index/16,ak=index%16,bk=index/64,bc=index%64;
            as[ar][ak]=(row_base+ar<m && base+ak<k)?a[(row_base+ar)*k+base+ak]:0;
            bs[bk][bc]=(base+bk<k && col_base+bc<n)?b[(base+bk)*n+col_base+bc]:0;
        }
        __syncthreads();
        #pragma unroll
        for(int t=0;t<16;++t){
            float av[4],bv[4];
            #pragma unroll
            for(int i=0;i<4;++i){av[i]=as[y+i*16][t];bv[i]=bs[t][x+i*16];}
            #pragma unroll
            for(int i=0;i<4;++i){
                #pragma unroll
                for(int j=0;j<4;++j)accum[i][j]=fmaf(av[i],bv[j],accum[i][j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<4;++i){
        #pragma unroll
        for(int j=0;j<4;++j){int row=row_base+y+i*16,col=col_base+x+j*16;
            if(row<m && col<n)c[row*n+col]=accum[i][j];}
    }
}
struct BlasHandle { cublasHandle_t h{}; BlasHandle(){blas(cublasCreate(&h));blas(cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH));} ~BlasHandle(){cublasDestroy(h);} };
int main(int argc,char** argv){try{
    const auto options=parse_benchmark_options(std::vector<std::string>(argv+1,argv+argc));
    int m=options.m,n=options.n,k=options.k;
    print_device();
    std::cerr<<"seed="<<options.seed<<" iterations="<<options.iterations<<" order="<<options.order<<"\n";
    auto a=random_values(std::size_t(m)*k,options.seed),b=random_values(std::size_t(k)*n,options.seed+1);
    const int selected=select_custom_kernel(m,n,k);
    std::cerr<<"selection_policy="<<selection_version<<" selected="<<kernel_names[selected]<<"\n";
    auto ref=gemm_reference(a,b,m,n,k); DeviceBuffer<float> da(a.size()),db(b.size()),dc(ref.size()); da.upload(a);db.upload(b);
    Events timer; BlasHandle handle;float alpha=1,beta=0,best=std::numeric_limits<float>::max();std::string winner;
    std::cout<<std::setprecision(9)<<"kernel,m,n,k,ms,gflops,max_abs_error,implementation\n";
    auto run=[&](const char* name,const char* implementation,auto launch){
        launch();CUDA(cudaGetLastError());CUDA(cudaDeviceSynchronize());float error=compare(dc.download(),ref,3e-4f,2e-3f);
        float ms=timer.measure(launch,options.iterations); if(std::string(name)!="cublas"&&std::string(name)!="auto"&&ms<best){best=ms;winner=name;}
        std::cout<<name<<","<<m<<","<<n<<","<<k<<","<<ms<<","<<(2.0*m*n*k/(ms*1e6))<<","<<error<<","<<implementation<<"\n";
    };
    // Rotate the execution order across trials to reduce fixed-order bias.
    auto launch=[&](int id){switch(id){
      case 0: naive<<<dim3((n+15)/16,(m+15)/16),dim3(16,16)>>>(da.data,db.data,dc.data,m,n,k);break;
      case 1: tiled<16><<<dim3((n+15)/16,(m+15)/16),dim3(16,16)>>>(da.data,db.data,dc.data,m,n,k);break;
      case 2: tiled<32><<<dim3((n+31)/32,(m+31)/32),dim3(32,32)>>>(da.data,db.data,dc.data,m,n,k);break;
      case 3: register_tiled64<<<dim3((n+63)/64,(m+63)/64),dim3(16,16)>>>(da.data,db.data,dc.data,m,n,k);break;
      case 4:
        // Row-major C = A B is column-major C^T = B^T A^T.
        blas(cublasSgemm(handle.h,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,&alpha,db.data,n,da.data,k,&beta,dc.data,n));break;
    }};
    for(int position=0;position<int(kernel_names.size());++position){
        int id=(position+options.order-1)%int(kernel_names.size());
        if(options.kernel!="all" && options.kernel!=kernel_names[id])continue;
        const int implementation=id==5?selected:id;
        run(kernel_names[id],kernel_names[implementation],[&,implementation]{launch(implementation);});
    }
    if(!winner.empty())std::cerr<<"fastest_custom="<<winner<<" ms="<<best<<" (per invocation search; no persistent cache)\n";
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;} }
