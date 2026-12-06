#include <cuda_runtime.h>
#include <math.h>

__global__ void cosine_partials_kernel(const float* A, const float* B, float* scratch, int N) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;
    __shared__ float s_dot[256];
    __shared__ float s_normA[256];
    __shared__ float s_normB[256];

    float local_dot = 0.0f;
    float local_normA = 0.0f;
    float local_normB = 0.0f;

    for(int i = idx; i < N; i+= stride){
        float a = A[i];
        float b = B[i];
        local_dot += a * b;
        local_normA += a * a;
        local_normB += b * b;
    }
    s_dot[tid] = local_dot;
    s_normA[tid] = local_normA;
    s_normB[tid] = local_normB;
    __syncthreads();
    //tree reduction
    for(int s = blockDim.x / 2; s > 0; s >>= 1){
        if(tid < s){
            s_dot[tid] += s_dot[tid + s];
            s_normA[tid] += s_normA[tid + s];
            s_normB[tid] += s_normB[tid + s];
        }
        __syncthreads();
    }
    if(tid == 0){
        atomicAdd(&scratch[0] , s_dot[0]);
        atomicAdd(&scratch[1] , s_normA[0]);
        atomicAdd(&scratch[2] , s_normB[0]);
    }
    
}

__global__ void cosine_finalize_kernel(const float* scratch, float* result) {
    float dot = scratch[0];
    float normA = scratch[1];
    float normB = scratch[2];

    float denom = sqrtf(normA) * sqrtf(normB);
    if(denom == 0.0f){
        result[0] = 0.0f;
    }else{
        float sim = dot / denom;
        sim = fmaxf(-1.0f, fminf(1.0f, sim));
        result[0] = sim;
    }
}

extern "C" void solve(const float* A, const float* B, float* result, int N) {
    float* scratch;
    cudaMalloc(&scratch, 3 * sizeof(float));
    cudaMemset(scratch, 0, 3 * sizeof(float));

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;

    cosine_partials_kernel<<<blocks, threads>>>(A, B, scratch, N);
    cosine_finalize_kernel<<<1, 1>>>(scratch, result);

    cudaDeviceSynchronize();
    cudaFree(scratch);
}