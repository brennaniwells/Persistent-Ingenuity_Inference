// mlp_fused_f16.metal
// Fused MLP block for single-token decode: gate = x @ Wgate,
// up = x @ Wup, act = silu(gate) * up, out = act @ Wdown.
// One threadgroup per token. Same safety pattern as rmsnorm_qkv_f16.metal:
// every thread owns a distinct output column in each stage, so there are
// no write races -- the only synchronization needed is the barrier
// between "compute act[]" and "read act[] for the down projection",
// since every thread in stage 2 needs the full act[] vector.
//
// UNVERIFIED: assumes intermediate_size and hidden fit threadgroup memory
// budget (`shared_act` sized to intermediate_size floats/halves) and that
// intermediate_size, hidden are each <= threads_per_threadgroup so no
// striding is needed in the simple version below. For larger MLP widths
// (many 7B+ models have intermediate_size 11008+) this needs striding
// added to both loops -- straightforward but untested here.

#include <metal_stdlib>
using namespace metal;

struct MLPFusedParams {
    uint hidden;
    uint inter;
};

kernel void mlp_fused_f16(
    device const half* x          [[buffer(0)]],  // [hidden], already normalized upstream
    device const half* w_gate     [[buffer(1)]],  // [hidden, inter]
    device const half* w_up       [[buffer(2)]],  // [hidden, inter]
    device const half* w_down     [[buffer(3)]],  // [inter, hidden]
    device half* out              [[buffer(4)]],  // [hidden]
    constant MLPFusedParams& p    [[buffer(5)]],
    threadgroup half* shared_act  [[threadgroup(0)]], // size >= inter
    uint tid                      [[thread_index_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]]
) {
    // Stage 1: gate/up projection + SiLU + elementwise mul, per column.
    for (uint col = tid; col < p.inter; col += tg_size) {
        float gate_acc = 0.0f;
        float up_acc = 0.0f;
        for (uint k = 0; k < p.hidden; k++) {
            float xk = float(x[k]);
            gate_acc += xk * float(w_gate[k * p.inter + col]);
            up_acc += xk * float(w_up[k * p.inter + col]);
        }
        // SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
        float silu_gate = gate_acc / (1.0f + exp(-gate_acc));
        shared_act[col] = half(silu_gate * up_acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: down projection, per output column.
    for (uint col = tid; col < p.hidden; col += tg_size) {
        float acc = 0.0f;
        for (uint k = 0; k < p.inter; k++) {
            acc += float(shared_act[k]) * float(w_down[k * p.hidden + col]);
        }
        out[col] = half(acc);
    }
}
