// rmsnorm_qkv_f16.metal
// Fused RMSNorm + QKV projection for the SINGLE-TOKEN DECODE path
// (batch=1, seq=1). This is deliberately the simplest correct case:
// no batching, no sequence dim, one token in, one token's worth of
// q/k/v out. Prefill (multi-token) needs a different kernel shape --
// don't reuse this for prefill without re-deriving the threadgroup math.
//
// Pipeline per token:
//   1. Compute RMSNorm(x) over `hidden` elements using a two-pass
//      threadgroup reduction (sum of squares -> rsqrt -> scale).
//   2. Store the normalized vector in threadgroup memory (so every
//      thread computing an output column reads it from fast memory,
//      not global memory, `hidden` times each).
//   3. Each thread computes one output column of the QKV projection:
//      out[col] = dot(normalized, W[:, col]).
//
// UNVERIFIED: threadgroup size below assumes hidden <= 1024 and
// qkv_dim <= 1024 so one threadgroup can cover both reduction and
// projection phases without re-dispatching. For hidden_size > 1024
// (e.g. 4096+ models) this dispatch strategy needs multiple
// threadgroups per token with a separate reduction kernel -- has NOT
// been tested and will likely need Xcode's GPU counters to size
// correctly (simdgroup occupancy, register spill).

#include <metal_stdlib>
using namespace metal;

struct RMSNormQKVParams {
    uint hidden;      // input feature dim
    uint qkv_dim;      // combined q+k+v output dim
    float eps;
};

kernel void rmsnorm_qkv_f16(
    device const half* x            [[buffer(0)]],   // [hidden]
    device const half* rms_weight   [[buffer(1)]],   // [hidden]
    device const half* qkv_weight   [[buffer(2)]],   // [hidden, qkv_dim], row-major
    device half* qkv_out            [[buffer(3)]],   // [qkv_dim]
    constant RMSNormQKVParams& p    [[buffer(4)]],
    threadgroup half* shared_norm   [[threadgroup(0)]], // size >= hidden
    uint tid                        [[thread_index_in_threadgroup]],
    uint tg_size                    [[threads_per_threadgroup]]
) {
    // --- Phase 1: sum of squares, strided across the threadgroup ---
    float local_sum_sq = 0.0f;
    for (uint i = tid; i < p.hidden; i += tg_size) {
        float v = float(x[i]);
        local_sum_sq += v * v;
    }
    // Threadgroup-wide reduction via simd_sum + shared memory combine.
    // simd_sum only reduces within a SIMD group (typically 32 lanes on
    // Apple GPUs); for tg_size > simd width we still need one more pass.
    float simd_total = simd_sum(local_sum_sq);
    threadgroup float partials[32]; // supports up to 32 simdgroups per tg
    uint simd_id = tid / 32;
    uint lane_id = tid % 32;
    if (lane_id == 0) partials[simd_id] = simd_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sum_sq = 0.0f;
    if (tid == 0) {
        uint n_simdgroups = (tg_size + 31) / 32;
        for (uint i = 0; i < n_simdgroups; i++) total_sum_sq += partials[i];
        partials[0] = total_sum_sq; // reuse slot 0 to broadcast
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total_sum_sq = partials[0];

    float mean_sq = total_sum_sq / float(p.hidden);
    float inv_rms = rsqrt(mean_sq + p.eps);

    // --- Phase 2: write normalized+scaled vector to threadgroup memory ---
    for (uint i = tid; i < p.hidden; i += tg_size) {
        float v = float(x[i]) * inv_rms * float(rms_weight[i]);
        shared_norm[i] = half(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // --- Phase 3: each thread computes one (or more, strided) output col ---
    for (uint col = tid; col < p.qkv_dim; col += tg_size) {
        float acc = 0.0f;
        for (uint k = 0; k < p.hidden; k++) {
            acc += float(shared_norm[k]) * float(qkv_weight[k * p.qkv_dim + col]);
        }
        qkv_out[col] = half(acc);
    }
}
