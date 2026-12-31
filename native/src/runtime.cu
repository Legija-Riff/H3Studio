#include "h3_cuda.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

namespace {
thread_local std::string last_error;

int fail_cuda(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) return 0;
    last_error = std::string(operation) + ": " + cudaGetErrorString(status);
    return static_cast<int>(status);
}

int fail_cublas(cublasStatus_t status, const char* operation) {
    if (status == CUBLAS_STATUS_SUCCESS) return 0;
    last_error = std::string(operation) + ": cuBLAS status " + std::to_string(static_cast<int>(status));
    return 10000 + static_cast<int>(status);
}
}

extern "C" {

int h3_cuda_get_device_count(int* count) {
    if (!count) {
        last_error = "count pointer is null";
        return -1;
    }
    const auto status = cudaGetDeviceCount(count);
    if (const int error = fail_cuda(status, "cudaGetDeviceCount")) return error;
    last_error.clear();
    return 0;
}

int h3_cuda_get_device_info(int ordinal, h3_cuda_device_info* info) {
    if (!info || ordinal < 0) {
        last_error = "invalid device info arguments";
        return -1;
    }
    cudaDeviceProp properties{};
    if (const int error = fail_cuda(cudaGetDeviceProperties(&properties, ordinal), "cudaGetDeviceProperties")) return error;

    std::memset(info, 0, sizeof(*info));
    std::snprintf(info->name, sizeof(info->name), "%s", properties.name);
    info->compute_major = properties.major;
    info->compute_minor = properties.minor;
    info->multiprocessor_count = properties.multiProcessorCount;
    info->total_global_memory = properties.totalGlobalMem;

    if (const int error = fail_cuda(cudaRuntimeGetVersion(&info->runtime_version), "cudaRuntimeGetVersion")) return error;
    if (const int error = fail_cuda(cudaDriverGetVersion(&info->driver_version), "cudaDriverGetVersion")) return error;
    last_error.clear();
    return 0;
}

int h3_cuda_cublas_self_test(int ordinal, float* max_absolute_error) {
    if (!max_absolute_error || ordinal < 0) {
        last_error = "invalid self-test arguments";
        return -1;
    }

    int result = 0;
    cublasHandle_t handle = nullptr;
    float *device_a = nullptr, *device_b = nullptr, *device_c = nullptr;
    const float a[4] = {1.f, 2.f, 3.f, 4.f};
    const float b[4] = {5.f, 6.f, 7.f, 8.f};
    const float expected[4] = {23.f, 34.f, 31.f, 46.f};
    float actual[4] = {};

    auto cleanup = [&]() {
        if (device_c) cudaFree(device_c);
        if (device_b) cudaFree(device_b);
        if (device_a) cudaFree(device_a);
        if (handle) cublasDestroy(handle);
    };

    if (const int error = fail_cuda(cudaSetDevice(ordinal), "cudaSetDevice")) { cleanup(); return error; }
    if (const int error = fail_cuda(cudaMalloc(&device_a, sizeof(a)), "cudaMalloc(A)")) { cleanup(); return error; }
    if (const int error = fail_cuda(cudaMalloc(&device_b, sizeof(b)), "cudaMalloc(B)")) { cleanup(); return error; }
    if (const int error = fail_cuda(cudaMalloc(&device_c, sizeof(actual)), "cudaMalloc(C)")) { cleanup(); return error; }
    if (const int error = fail_cuda(cudaMemcpy(device_a, a, sizeof(a), cudaMemcpyHostToDevice), "cudaMemcpy(A)")) { cleanup(); return error; }
    if (const int error = fail_cuda(cudaMemcpy(device_b, b, sizeof(b), cudaMemcpyHostToDevice), "cudaMemcpy(B)")) { cleanup(); return error; }
    if (const int error = fail_cublas(cublasCreate(&handle), "cublasCreate")) { cleanup(); return error; }

    const float alpha = 1.f, beta = 0.f;
    const auto gemm_status = cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
        2, 2, 2, &alpha, device_a, 2, device_b, 2, &beta, device_c, 2);
    if (const int error = fail_cublas(gemm_status, "cublasSgemm")) { cleanup(); return error; }
    if (const int error = fail_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize")) { cleanup(); return error; }
    if (const int error = fail_cuda(cudaMemcpy(actual, device_c, sizeof(actual), cudaMemcpyDeviceToHost), "cudaMemcpy(C)")) { cleanup(); return error; }

    float max_error = 0.f;
    for (int i = 0; i < 4; ++i) max_error = fmaxf(max_error, fabsf(actual[i] - expected[i]));
    *max_absolute_error = max_error;
    cleanup();

    if (max_error > 1e-4f) {
        last_error = "cuBLAS GEMM produced an incorrect result";
        return -2;
    }
    last_error.clear();
    return 0;
}

const char* h3_cuda_last_error(void) {
    return last_error.c_str();
}

uint32_t h3_cuda_abi_version(void) {
    return 0x00010000u;
}

}
