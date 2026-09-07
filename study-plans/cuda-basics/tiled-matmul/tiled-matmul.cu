#include <cuda_runtime.h>

#define TILE_DIM 16

__global__ void tiled_matmul_kernel(const float* A, const float* B, float* C, int M, int N, int K) {

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ float SA[TILE_DIM][TILE_DIM];
    __shared__ float SB[TILE_DIM][TILE_DIM];

    float cValue = 0.0f;
    //how many tiles are needed to compute the dot product
    for(int t = 0; t < (K + blockDim.x - 1) / blockDim.x; ++t){
        //collaborative loading of tile into sharded memory
        int acol = t * blockDim.x + threadIdx.x;
        if(row < M && acol < K){
            SA[threadIdx.y][threadIdx.x] = A[row * K + acol];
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

        //computing the dot product for the current tile
        for(int k = 0; k < blockDim.x; ++k){
            cValue += SA[threadIdx.y][k] * SB[k][threadIdx.x];
        }
        __syncthreads();
    }
    if(row < M && col < N ){
        C[row * N + col] = cValue;
    }
    
}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threads(TILE_DIM, TILE_DIM);
    dim3 blocks((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM);
    tiled_matmul_kernel<<<blocks, threads>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}