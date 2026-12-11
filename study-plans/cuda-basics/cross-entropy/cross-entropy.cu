#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

__global__ void cross_entropy_row_kernel(const float* logits, const int* target, float* partial, int B, int C) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if(row >= B || C <= 0) return;

    __shared__ float sdata[256];
    const float* row_logits = logits + row * C;

    //partial max
    float local_max = -FLT_MAX;
    for(int c = tid; c < C; c += blockDim.x){
        local_max = fmaxf(local_max, row_logits[c]);
    }
    sdata[tid] = local_max;
    __syncthreads();
    //reduction
    for(int s = blockDim.x / 2; s > 0; s >>= 1){
        if(tid < s){
            sdata[tid] = fmaxf(sdata[tid] , sdata[tid + s]);
        }
        __syncthreads();
    }
    float row_max = sdata[0];
    __syncthreads();

    // paritial sum of exp(z-max)
    float local_sum = 0.0f;
    for(int c = tid; c < C; c += blockDim.x){
        local_sum += expf(row_logits[c] - row_max);
    }
    sdata[tid] = local_sum;
    __syncthreads();

    //tree reductions
    for(int s = blockDim.x / 2; s > 0; s>>=1){
        if(tid < s){
            sdata[tid] += sdata[tid + s];       
        }
        __syncthreads();
    }
    if(tid == 0){
        float row_sum = sdata[0];
        int tgt = target[row];
        float log_softmax_tgt = (row_logits[tgt] - row_max) - logf(row_sum);
        atomicAdd(&partial[0], -log_softmax_tgt);
    }
}

__global__ void cross_entropy_finalize_kernel(float* loss, int B) {
    if(B > 0){
        loss[0] /= static_cast<float>(B);
    }else{
        loss[0] = 0.0f;
    }
}

extern "C" void solve(const float* logits, const int* target, float* loss, int B, int C) {
    cudaMemset(loss, 0, sizeof(float));

    int threads = 256;
    dim3 blocks(B);
    cross_entropy_row_kernel<<<blocks, threads>>>(logits, target, loss, B, C);
    cross_entropy_finalize_kernel<<<1, 1>>>(loss, B);
    cudaDeviceSynchronize();
}