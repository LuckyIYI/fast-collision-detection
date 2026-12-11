#ifndef FAST_COLLISION_CUDA_H
#define FAST_COLLISION_CUDA_H

#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime_api.h>

#include "fast_collision.h"

#ifdef __cplusplus
extern "C" {
#endif

// Zero-copy GPU-resident detection encoded directly into a caller-provided CUDA stream
// (100% CUDA Graph capturable, zero host copies, zero host synchronization).
//
// All pointer arguments except `det` and `stream` MUST be CUDA device pointers:
//   d_positions : const float[vertex_count * 3]
//   d_vt_v/f    : uint32_t[max_vt]  (max_vt / max_ee from fcd_get_pair_capacity, or your overrides)
//   d_ee_0/1    : uint32_t[max_ee]
//   d_counters  : uint32_t[2]  (d_counters[0] = vt_count, d_counters[1] = ee_count)
//
// `override_max_vt` / `override_max_ee` == 0 uses the detector's configured capacities.
// `query_radius` <= 0 uses the detector's configured query_radius.
//
// Returns:
//   1  if GPU kernels were enqueued into `stream`
//   0  if this step was skipped (amortized BVH8 stride; pair buffers & counters stay valid)
//  <0  on invalid arguments or CUDA launch error.
int32_t fcd_cuda_encode_detect(
    FcdDetector* det,
    const float* d_positions,
    float query_radius,
    uint32_t* d_vt_v,
    uint32_t* d_vt_f,
    uint32_t* d_ee_0,
    uint32_t* d_ee_1,
    uint32_t* d_counters,
    uint32_t override_max_vt,
    uint32_t override_max_ee,
    cudaStream_t stream
);

// Zero-copy GPU-resident Continuous Collision Detection (CCD) encoded directly into `stream`
// (CUDA Graph capturable, zero host copies/sync).
// `d_counters` holds uint32_t[3]:
//   d_counters[0] = total VT pairs detected (unclamped)
//   d_counters[1] = total EE pairs detected (unclamped)
//   d_counters[2] = total active meshlet pairs emitted by mid-phase (unclamped)
// If `d_counters[2] > fcd_ccd_active_pair_capacity(det)`, call `fcd_ccd_reserve_active_pairs`
// and re-run; if `d_counters[0] > max_vt_pairs` or `d_counters[1] > max_ee_pairs`, resize
// output device buffers and re-run. Output pointers may be NULL when the corresponding max_*_pairs == 0.
int32_t fcd_cuda_encode_detect_ccd(
    FcdDetector* det,
    const float* d_positions0,
    const float* d_positions1,
    float query_radius,
    uint32_t* d_vt_v,
    uint32_t* d_vt_f,
    uint32_t* d_ee_0,
    uint32_t* d_ee_1,
    uint32_t* d_counters,
    uint32_t max_vt_pairs,
    uint32_t max_ee_pairs,
    cudaStream_t stream
);

// Query the active CUDA device name (returns 0 on success, -1 on failure).
int32_t fcd_cuda_device_name(char* out_name, size_t max_len);

// Select the CUDA device used by subsequent fcd_create calls (returns 0 on success).
int32_t fcd_cuda_set_device(int32_t device_id);

#ifdef __cplusplus
}
#endif

#endif // FAST_COLLISION_CUDA_H
