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
struct BlasHandle { cublasHandle_t h{}; BlasHandle(){blas(cublasCreate(&h));blas(cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH));} ~BlasHandle(){cublasDestroy(h);} };
int main(int argc,char** argv){try{
    const auto options=parse_benchmark_options(std::vector<std::string>(argv+1,argv+argc));
    int m=options.m,n=options.n,k=options.k;
    print_device();
    std::cerr<<"seed="<<options.seed<<" iterations="<<options.iterations<<" order="<<options.order<<"\n";
    auto a=random_values(std::size_t(m)*k,options.seed),b=random_values(std::size_t(k)*n,options.seed+1);
    auto ref=gemm_reference(a,b,m,n,k); DeviceBuffer<float> da(a.size()),db(b.size()),dc(ref.size()); da.upload(a);db.upload(b);
    Events timer; BlasHandle handle;float alpha=1,beta=0,best=std::numeric_limits<float>::max();std::string winner;
    std::cout<<std::setprecision(9)<<"kernel,m,n,k,ms,gflops,max_abs_error\n";
    auto run=[&](const char* name,auto launch){
        launch();CUDA(cudaGetLastError());CUDA(cudaDeviceSynchronize());float error=compare(dc.download(),ref,3e-4f,2e-3f);
        float ms=timer.measure(launch,options.iterations); if(std::string(name)!="cublas"&&ms<best){best=ms;winner=name;}
        std::cout<<name<<","<<m<<","<<n<<","<<k<<","<<ms<<","<<(2.0*m*n*k/(ms*1e6))<<","<<error<<"\n";
    };
    // Rotate the execution order across trials to reduce fixed-order bias.
    const std::array<const char*,4> names={"naive","tiled16","tiled32","cublas"};
    auto launch=[&](int id){switch(id){
      case 0: naive<<<dim3((n+15)/16,(m+15)/16),dim3(16,16)>>>(da.data,db.data,dc.data,m,n,k);break;
      case 1: tiled<16><<<dim3((n+15)/16,(m+15)/16),dim3(16,16)>>>(da.data,db.data,dc.data,m,n,k);break;
      case 2: tiled<32><<<dim3((n+31)/32,(m+31)/32),dim3(32,32)>>>(da.data,db.data,dc.data,m,n,k);break;
      case 3:
        // Row-major C = A B is column-major C^T = B^T A^T.
        blas(cublasSgemm(handle.h,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,&alpha,db.data,n,da.data,k,&beta,dc.data,n));break;
    }};
    for(int position=0;position<4;++position){int id=(position+options.order-1)%4;
        run(names[id],[&,id]{launch(id);});}
    std::cerr<<"fastest_custom="<<winner<<" ms="<<best<<" (per invocation search; no persistent cache)\n";
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;} }
