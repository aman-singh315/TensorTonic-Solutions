#include <cuda_runtime.h>

#define TILE_DIM 16

__global__ void tiled_matmul_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    //thread mapping
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    //shared mem
    __shared__ float SA[TILE_DIM][TILE_DIM];
    __shared__ float SB[TILE_DIM][TILE_DIM];

    float cValue = 0.0f;

    //computing over K-dim to know how much tile i need
    for(int t = 0; t < (K + TILE_DIM - 1) / TILE_DIM; ++t){
        //loading row and col from global to shared thread[row][col]

        // aCol tells us which column of the ORIGINAL A matrix this thread should load.
        int aCol = t * blockDim.x + threadIdx.x;
        if(row < M && aCol < K){
          SA[threadIdx.y][threadIdx.x] = A[row * K + aCol];  
        }else{
            SA[threadIdx.y][threadIdx.x] = 0.0f;
        }

        int bRow = t * blockDim.y + threadIdx.y;
        if(bRow < K && col < N){
            SB[threadIdx.y][threadIdx.x] = B[bRow * N + col];
        }else{
            SB[threadIdx.y][threadIdx.x] = 0.0f;
        }
        
        __syncthreads();

        //accumulate and compute
        #pragma unroll
        for(int k = 0; k < TILE_DIM; ++k){
            cValue += SA[threadIdx.y][k] * SB[k][threadIdx.x];
        }
        __syncthreads();
    }
    if(row < M && col < N){
        C[row * N + col] = cValue;
    }
    

}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threads(TILE_DIM, TILE_DIM);
    dim3 blocks((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM);
    tiled_matmul_kernel<<<blocks, threads>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}