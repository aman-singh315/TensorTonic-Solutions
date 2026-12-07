#include <cuda_runtime.h>

__global__ void conv3d_kernel(const float* input, const float* kernel, float* output, int D, int H, int W, int kD, int kH, int kW) {
    int out_w = blockIdx.x * blockDim.x + threadIdx.x;
    int out_h = blockIdx.y * blockDim.y + threadIdx.y;
    int out_d = blockIdx.z * blockDim.z + threadIdx.z;
    
    int outD = D - kD + 1;
    int outH = H - kH + 1;
    int outW = W - kW + 1;

    if(outD <= 0 || outH <= 0 || outW <= 0) return;
    if(out_d < outD && out_h < outH && out_w < outW){
        float sum = 0.0f;
        for(int i = 0; i  < kD; ++i){
            for(int j = 0; j < kH; ++j){
                for(int z = 0; z < kW; ++z){
                    int in_d = out_d + i;
                    int in_h = out_h + j;
                    int in_w = out_w + z;
                    int in_idx = (in_d * H + in_h) *  W + in_w;
                    int k_idx = (i * kH + j) *  kW + z;
                    sum += input[in_idx] * kernel[k_idx];
                }
            }
        }
        int out_idx = (out_d * outH + out_h) * outW + out_w;
        output[out_idx] = sum;
    }
}

extern "C" void solve(const float* input, const float* kernel, float* output, int D, int H, int W, int kD, int kH, int kW) {
    int outD = D - kD + 1;
    int outH = H - kH + 1;
    int outW = W - kW + 1;
    dim3 threads(8, 8, 8);
    dim3 blocks((outW + 7) / 8, (outH + 7) / 8, (outD + 7) / 8);
    conv3d_kernel<<<blocks, threads>>>(input, kernel, output, D, H, W, kD, kH, kW);
    cudaDeviceSynchronize();
}
