#pragma once
// Experimental vectorized staging; included after CUDA/WMMA declarations.
__global__ void wmma_vector64(const __half* a,const __half* b,float* c,int mp,int np,int kp){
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
        // Each transfer handles eight FP16 values (16 bytes). Padded leading
        // dimensions and 48/80-half shared strides preserve 16-byte alignment.
        for(int index=tid;index<64*4;index+=128){
            int ar=index/4,ak=(index%4)*8,bk=index/8,bc=(index%8)*8;
            uint4 av=make_uint4(0,0,0,0),bv=make_uint4(0,0,0,0);
            if(row_base+ar<mp && base+ak<kp)
                av=*reinterpret_cast<const uint4*>(a+std::size_t(row_base+ar)*kp+base+ak);
            if(base+bk<kp && col_base+bc<np)
                bv=*reinterpret_cast<const uint4*>(b+std::size_t(base+bk)*np+col_base+bc);
            *reinterpret_cast<uint4*>(&as[ar][ak])=av;
            *reinterpret_cast<uint4*>(&bs[bk][bc])=bv;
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
