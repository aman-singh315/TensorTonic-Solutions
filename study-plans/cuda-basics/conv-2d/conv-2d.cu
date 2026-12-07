#include <cuda_runtime.h>

__global__ void conv2d_kernel(const float* input, const float* kernel, float* output, int H, int W, int kH, int kW) {
    int out_col = blockIdx.x * blockDim.x + threadIdx.x;
    int out_row = blockIdx.y * blockDim.y + threadIdx.y;
    
    int outH = H - kH + 1;
    int outW = W - kW + 1;
    if(out_row < outH && out_col < outW){
        float sum = 0.0f;
        for(int i = 0; i < kH; ++i){
            for(int j = 0; j < kW; ++j){
                int in_r = out_row + i;
                int in_c = out_col + j;
                sum += input[in_r * W  + in_c] * kernel[i * kW + j];
            }
        }
        output[out_row * outW + out_col] = sum;
    }
}

extern "C" void solve(const float* input, const float* kernel, float* output, int H, int W, int kH, int kW) {
    int outH = H - kH + 1;
    int outW = W - kW + 1;
    dim3 threads(16, 16);
    dim3 blocks((outW + 15) / 16, (outH + 15) / 16);
    conv2d_kernel<<<blocks, threads>>>(input, kernel, output, H, W, kH, kW);
    cudaDeviceSynchronize();
}
