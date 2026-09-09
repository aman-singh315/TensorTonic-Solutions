#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

__global__ void scores_kernel(const float* Q, const float* K, float* scores, int N, int D) {
    
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if(row < N && col < N){
        float dot = 0.0f;

        for(int d = 0; d < D; ++d){
            dot += Q[row * D + d] * K[col * D + d];
        }
        scores[row * N + col] = dot / sqrtf(float(D));
    }
}

__global__ void softmax_rows_kernel(float* scores, int N) {
    int row = blockIdx.x;
    if(row >= N) return;

    //calculating the max in the row
    float max_val = -FLT_MAX;
    for(int col = threadIdx.x; col < N; col += blockDim.x){
        float val = scores[row * N + col];
        max_val = fmaxf(max_val, val);
    }

    //reduce the max value accross the threads
    __shared__ float shared_max[256];
    shared_max[threadIdx.x] = max_val;
    __syncthreads();

    for(int stride = blockDim.x /2; stride > 0; stride /= 2){
        if(threadIdx.x < stride){
            shared_max[threadIdx.x] = fmaxf(
                shared_max[threadIdx.x],
                shared_max[threadIdx.x + stride]
            );
        }
        __syncthreads();
    }
    max_val = shared_max[0];
    __syncthreads();

    //computing exp of score - max
    float sum = 0.0f;
    for(int col = threadIdx.x; col < N; col += blockDim.x){
        float val = expf(scores[row * N + col] - max_val);
        scores[row * N + col] = val;
        sum += val;
    }

    // reduce the sum accross the threads 
    __shared__ float shared_sum[256];
    shared_sum[threadIdx.x] = sum;
    __syncthreads();

    for(int stride = blockDim.x / 2; stride > 0; stride /=2){
        if(threadIdx.x < stride){
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }
    sum = shared_sum[0];

    __syncthreads();

    //divide the socre by sum
    for(int col = threadIdx.x; col < N; col += blockDim.x){
        scores[row * N + col] /= sum;
    }
}

__global__ void av_kernel(const float* attn, const float* V, float* output, int N, int D) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;

    if(row < N && d < D){
        float sum = 0.0f;

        for(int j = 0; j < N; ++j){
            sum += attn[row * N + j] * V[j * D + d];
        }
        output[row * D + d] = sum;
    }
}

extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int N, int D) {
    float* scores;
    cudaMalloc(&scores, (size_t)N * N * sizeof(float));

    dim3 sThreads(16, 16);
    dim3 sBlocks((N + 15) / 16, (N + 15) / 16);
    scores_kernel<<<sBlocks, sThreads>>>(Q, K, scores, N, D);

    softmax_rows_kernel<<<N, 256>>>(scores, N);

    dim3 oThreads(16, 16);
    dim3 oBlocks((D + 15) / 16, (N + 15) / 16);
    av_kernel<<<oBlocks, oThreads>>>(scores, V, output, N, D);

    cudaDeviceSynchronize();
    cudaFree(scores);
}