// Stand-ins for the CUDA toolkit, so the CUDA twin can be checked on a machine without nvcc.
// Never used by a real nvcc build: every section is gated on a macro only our check scripts set.
//
//   TK_CUDA_SYNTAX_STUBS  clang -x cuda -nocudainc -fsyntax-only (check_cuda.sh): declarations of the
//                         runtime API subset and warp intrinsics the runner and kernels use.
//   TK_HOST_EMU           plain C++ (host_check.cpp): the kernels become ordinary functions so the
//                         one-thread-per-query variants can run on the CPU, one "thread" at a time.
//                         Warp intrinsics abort: team variants are not runnable this way.
#pragma once

#if defined(TK_CUDA_SYNTAX_STUBS) && !defined(__NVCC__)
#include <cstddef>
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __forceinline__ __attribute__((always_inline)) inline
#include "__clang_cuda_builtin_vars.h"  // threadIdx, blockIdx, blockDim (clang resource dir)

struct uint2 { unsigned x, y; };
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};

__device__ float __shfl_xor_sync(unsigned mask, float v, int laneMask, int width = 32);
__device__ unsigned __shfl_xor_sync(unsigned mask, unsigned v, int laneMask, int width = 32);
__device__ float __shfl_sync(unsigned mask, float v, int src, int width = 32);
__device__ unsigned __shfl_sync(unsigned mask, unsigned v, int src, int width = 32);
__device__ float __shfl_up_sync(unsigned mask, float v, unsigned delta, int width = 32);
__device__ unsigned __shfl_up_sync(unsigned mask, unsigned v, unsigned delta, int width = 32);
__device__ unsigned __ballot_sync(unsigned mask, int pred);
__device__ int __popc(unsigned x);
__device__ int __ffs(int x);

typedef int cudaError_t;
enum { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
typedef struct CUevent_st* cudaEvent_t;
typedef struct CUstream_st* cudaStream_t;
struct cudaFuncAttributes {
    size_t sharedSizeBytes, constSizeBytes, localSizeBytes;
    int maxThreadsPerBlock, numRegs, ptxVersion, binaryVersion;
};
struct cudaDeviceProp {
    char name[256];
    int major, minor, multiProcessorCount, maxThreadsPerMultiProcessor, regsPerMultiprocessor, clockRate, memoryClockRate;
};
const char* cudaGetErrorString(cudaError_t);
cudaError_t cudaGetLastError();
cudaError_t cudaMalloc(void** p, size_t n);
cudaError_t cudaFree(void* p);
cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind kind);
cudaError_t cudaMemset(void* p, int v, size_t n);
cudaError_t cudaDeviceSynchronize();
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int dev);
cudaError_t cudaEventCreate(cudaEvent_t* e);
cudaError_t cudaEventDestroy(cudaEvent_t e);
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s = 0);
cudaError_t cudaEventSynchronize(cudaEvent_t e);
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b);
cudaError_t cudaLaunchKernel(const void* fn, dim3 grid, dim3 block, void** args, size_t shmem, cudaStream_t s);
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* a, const void* fn);
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, const void* fn, int block, size_t shmem);
#endif

#if defined(TK_HOST_EMU)
#include <cstdlib>
#define __global__
#define __device__
#define __forceinline__ inline

struct uint2 { unsigned x, y; };
struct TkDim { unsigned x; };
static TkDim blockIdx = {0}, blockDim = {1}, threadIdx = {0};

template <class T> T __shfl_xor_sync(unsigned, T, int, int = 32) { abort(); }
template <class T> T __shfl_sync(unsigned, T, int, int = 32) { abort(); }
template <class T> T __shfl_up_sync(unsigned, T, unsigned, int = 32) { abort(); }
inline unsigned __ballot_sync(unsigned, int) { abort(); }
inline int __popc(unsigned x) { return __builtin_popcount(x); }
inline int __ffs(int x) { return __builtin_ffs(x); }
#endif
