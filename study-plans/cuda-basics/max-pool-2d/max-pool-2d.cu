#include <cuda_runtime.h>
#include <float.h>

__global__ void max_pool_2d_kernel(const float* input, float* output, int H, int W, int kH, int kW, int sH, int sW) {
    int out_col = blockIdx.x * blockDim.x + threadIdx.x;
    int out_row = blockIdx.y * blockDim.y + threadIdx.y;

    int outH = (H - kH) / sH + 1;
    int outW = (W - kW) / sW + 1; 

    if(outH <= 0  || outW <= 0 || sH <= 0 || sW <=0) return;

    if(out_row < outH && out_col < outW){
        float max = -FLT_MAX;
        for(int i = 0; i < kH; i++){
            for(int j = 0; j < kW; j++){
                int in_row = out_row * sH + i;
                int in_col = out_col * sW + j;
                max = fmaxf(max, input[in_row * W + in_col]);
            }
        }
        output[out_row * outW + out_col] = max;
    }
    
}

extern "C" void solve(const float* input, float* output, int H, int W, int kH, int kW, int sH, int sW) {
    int outH = (H - kH) / sH + 1;
    int outW = (W - kW) / sW + 1;
    dim3 threads(16, 16);
    dim3 blocks((outW + 15) / 16, (outH + 15) / 16);
    max_pool_2d_kernel<<<blocks, threads>>>(input, output, H, W, kH, kW, sH, sW);
    cudaDeviceSynchronize();
}
