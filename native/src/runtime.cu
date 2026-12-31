#include "h3_cuda.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <new>
#include <limits>

namespace {
thread_local std::string last_error;

struct DeviceBuffer {
    void* data = nullptr;
    size_t bytes = 0;
    int ordinal = -1;
};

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

void* h3_cuda_buffer_create(int ordinal, size_t bytes) {
    if (ordinal < 0 || bytes == 0) {
        last_error = "invalid device buffer allocation arguments";
        return nullptr;
    }
    auto* buffer = new (std::nothrow) DeviceBuffer{};
    if (!buffer) {
        last_error = "host allocation for device buffer handle failed";
        return nullptr;
    }
    if (const int error = fail_cuda(cudaSetDevice(ordinal), "cudaSetDevice")) {
        delete buffer;
        return nullptr;
    }
    if (const int error = fail_cuda(cudaMalloc(&buffer->data, bytes), "cudaMalloc(device tensor)")) {
        delete buffer;
        return nullptr;
    }
    buffer->bytes = bytes;
    buffer->ordinal = ordinal;
    last_error.clear();
    return buffer;
}

int h3_cuda_buffer_upload(void* opaque, const void* source, size_t bytes) {
    auto* buffer = static_cast<DeviceBuffer*>(opaque);
    if (!buffer || !source || bytes == 0 || bytes > buffer->bytes) {
        last_error = "invalid device buffer upload arguments or size";
        return -1;
    }
    if (const int error = fail_cuda(cudaSetDevice(buffer->ordinal), "cudaSetDevice")) return error;
    if (const int error = fail_cuda(cudaMemcpy(buffer->data, source, bytes, cudaMemcpyHostToDevice), "cudaMemcpy(host to device)")) return error;
    last_error.clear();
    return 0;
}

int h3_cuda_buffer_download(void* opaque, void* destination, size_t bytes) {
    auto* buffer = static_cast<DeviceBuffer*>(opaque);
    if (!buffer || !destination || bytes == 0 || bytes > buffer->bytes) {
        last_error = "invalid device buffer download arguments or size";
        return -1;
    }
    if (const int error = fail_cuda(cudaSetDevice(buffer->ordinal), "cudaSetDevice")) return error;
    if (const int error = fail_cuda(cudaMemcpy(destination, buffer->data, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy(device to host)")) return error;
    last_error.clear();
    return 0;
}

int h3_cuda_buffer_destroy(void* opaque) {
    auto* buffer = static_cast<DeviceBuffer*>(opaque);
    if (!buffer) return 0;
    int result = 0;
    if (buffer->data) {
        if (const int error = fail_cuda(cudaSetDevice(buffer->ordinal), "cudaSetDevice")) result = error;
        else result = fail_cuda(cudaFree(buffer->data), "cudaFree(device tensor)");
    }
    delete buffer;
    if (result == 0) last_error.clear();
    return result;
}

int h3_cuda_sgemm_f32(void* opaque_a, void* opaque_b, void* opaque_c, int m, int n, int k) {
    auto* a = static_cast<DeviceBuffer*>(opaque_a);
    auto* b = static_cast<DeviceBuffer*>(opaque_b);
    auto* c = static_cast<DeviceBuffer*>(opaque_c);
    if (!a || !b || !c || m <= 0 || n <= 0 || k <= 0) {
        last_error = "invalid SGEMM arguments";
        return -1;
    }
    const auto required_a = static_cast<size_t>(m) * static_cast<size_t>(k) * sizeof(float);
    const auto required_b = static_cast<size_t>(k) * static_cast<size_t>(n) * sizeof(float);
    const auto required_c = static_cast<size_t>(m) * static_cast<size_t>(n) * sizeof(float);
    if (a->ordinal != b->ordinal || a->ordinal != c->ordinal ||
        a->bytes < required_a || b->bytes < required_b || c->bytes < required_c) {
        last_error = "SGEMM device buffers have mismatched devices or insufficient capacity";
        return -1;
    }
    if (const int error = fail_cuda(cudaSetDevice(a->ordinal), "cudaSetDevice")) return error;

    cublasHandle_t handle = nullptr;
    if (const int error = fail_cublas(cublasCreate(&handle), "cublasCreate")) return error;
    const float alpha = 1.0f, beta = 0.0f;
    const auto status = cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
        m, n, k, &alpha, static_cast<const float*>(a->data), m,
        static_cast<const float*>(b->data), k, &beta, static_cast<float*>(c->data), m);
    int result = fail_cublas(status, "cublasSgemm");
    if (result == 0) result = fail_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    const auto destroy_status = cublasDestroy(handle);
    if (result == 0) result = fail_cublas(destroy_status, "cublasDestroy");
    if (result == 0) last_error.clear();
    return result;
}

int h3_cuda_gemm_bf16(void* opaque_a, void* opaque_b, void* opaque_c, int m, int n, int k) {
    auto* a = static_cast<DeviceBuffer*>(opaque_a);
    auto* b = static_cast<DeviceBuffer*>(opaque_b);
    auto* c = static_cast<DeviceBuffer*>(opaque_c);
    if (!a || !b || !c || m <= 0 || n <= 0 || k <= 0) { last_error = "invalid BF16 GEMM arguments"; return -1; }
    const auto required_a = static_cast<size_t>(m) * static_cast<size_t>(k) * sizeof(uint16_t);
    const auto required_b = static_cast<size_t>(k) * static_cast<size_t>(n) * sizeof(uint16_t);
    const auto required_c = static_cast<size_t>(m) * static_cast<size_t>(n) * sizeof(uint16_t);
    if (a->ordinal != b->ordinal || a->ordinal != c->ordinal || a->bytes < required_a || b->bytes < required_b || c->bytes < required_c) {
        last_error = "BF16 GEMM device buffers have mismatched devices or insufficient capacity"; return -1;
    }
    if (const int error = fail_cuda(cudaSetDevice(a->ordinal), "cudaSetDevice")) return error;
    cublasHandle_t handle = nullptr;
    if (const int error = fail_cublas(cublasCreate(&handle), "cublasCreate")) return error;
    const float alpha = 1.0f, beta = 0.0f;
    const auto status = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
        a->data, CUDA_R_16BF, m, b->data, CUDA_R_16BF, k, &beta, c->data, CUDA_R_16BF, m,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    int result = fail_cublas(status, "cublasGemmEx(BF16)");
    if (result == 0) result = fail_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    const auto destroy_status = cublasDestroy(handle);
    if (result == 0) result = fail_cublas(destroy_status, "cublasDestroy");
    if (result == 0) last_error.clear();
    return result;
}

const char* h3_cuda_last_error(void) {
    return last_error.c_str();
}

uint32_t h3_cuda_abi_version(void) {
    return 0x00010001u;
}

}
