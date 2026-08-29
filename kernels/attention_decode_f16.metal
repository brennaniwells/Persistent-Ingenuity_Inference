// attention_decode_f16.metal
// Single-query decode attention: one new query token attends over a KV
// cache of length T. One threadgroup per attention head, `head_dim`
// threads per threadgroup (thread `d` owns accumulator dimension `d`).
//
// Design choice made for CORRECTNESS over speed: parallelism is only
// across head_dim (each thread owns exactly one output element, so there
// is no write race, ever), and the kv_len loop is serial with a
// barrier-synchronized reduction per step to compute the QK score. An
// earlier draft tried to also parallelize across kv_len with a per-thread
// online-softmax merge and had a real bug (a broadcast buffer slot got
// overwritten before it was read by all threads) -- that's the exact
// "looks right, silently wrong" failure this project keeps flagging.
// This version is simpler specifically so it can be checked by hand
// against the standard online-softmax recurrence:
//   m_t = max(m_{t-1}, s_t)
//   l_t = l_{t-1} * exp(m_{t-1} - m_t) + exp(s_t - m_t)
//   acc_t = acc_{t-1} * exp(m_{t-1} - m_t) + exp(s_t - m_t) * v_t
//   out = acc_T / l_T
//
// UNVERIFIED / cost to revisit once correctness is confirmed on hardware:
//   - One threadgroup_barrier per KV position (kv_len barriers total) is
//     expensive for long contexts. A real optimization pass would batch
//     several KV positions per barrier using simdgroup shuffles.
//   - head_dim assumed <= threadgroup max (typically 1024, usually
//     64/128 in practice) so `tid == d` mapping is 1:1, no striding.
//   - GQA head mapping (kv_head = query_head / group_size) uses the same
//     convention as rmsnorm_qkv_f16.metal's sibling files -- verify
//     against your model's actual head layout before trusting outputs.

#include <metal_stdlib>
using namespace metal;

struct AttentionDecodeParams {
    uint head_dim;
    uint n_heads;
    uint n_kv_heads;
    uint kv_len;
    float scale;
};

kernel void attention_decode_f16(
    device const half* q          [[buffer(0)]],  // [n_heads, head_dim]
    device const half* k_cache    [[buffer(1)]],  // [n_kv_heads, kv_len, head_dim]
    device const half* v_cache    [[buffer(2)]],  // [n_kv_heads, kv_len, head_dim]
    device half* out              [[buffer(3)]],  // [n_heads, head_dim]
    constant AttentionDecodeParams& p [[buffer(4)]],
    threadgroup float* q_shared   [[threadgroup(0)]], // size >= head_dim
    threadgroup float* reduce_buf [[threadgroup(1)]], // size >= head_dim
    threadgroup float* scalar_bc  [[threadgroup(2)]], // size >= 1, broadcast slot
    uint head_idx                 [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    if (head_idx >= p.n_heads) return;
    uint d = tid; // this thread owns accumulator dimension d
    if (d >= p.head_dim) return;

    uint group_size = p.n_heads / max(p.n_kv_heads, 1u);
    uint kv_head_idx = head_idx / group_size;

    q_shared[d] = float(q[head_idx * p.head_dim + d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float acc = 0.0f;

    for (uint t = 0; t < p.kv_len; t++) {
        uint k_offset = (kv_head_idx * p.kv_len + t) * p.head_dim;

        // Cooperative dot product: each thread contributes one term,
        // then reduce to a single scalar score, then broadcast it.
        reduce_buf[d] = q_shared[d] * float(k_cache[k_offset + d]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (d == 0) {
            float score = 0.0f;
            for (uint i = 0; i < p.head_dim; i++) score += reduce_buf[i];
            scalar_bc[0] = score * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = scalar_bc[0];

        float new_max = max(running_max, score);
        float correction = exp(running_max - new_max);
        float weight = exp(score - new_max);

        uint v_offset = (kv_head_idx * p.kv_len + t) * p.head_dim;
        acc = acc * correction + weight * float(v_cache[v_offset + d]);
        running_sum = running_sum * correction + weight;
        running_max = new_max;

        threadgroup_barrier(mem_flags::mem_threadgroup); // keep steps in lockstep
    }

    out[head_idx * p.head_dim + d] = half(acc / running_sum);
}
