#pragma once
#include "ir.hpp"
#include <vector>
#include <string>

namespace lattice {

// Phase 2: fusion pass.
//
// What this file DOES implement correctly: the safety analysis that
// decides which ops are LEGAL to fuse without changing the computation's
// meaning. That's a graph-dependency question (does a tensor have exactly
// one consumer, is this node on the model's critical path) and is fully
// checkable by static analysis -- no numerics risk.
//
// What this file DELIBERATELY DOES NOT do: decide whether a legal fusion
// is a GOOD idea for performance (register pressure, threadgroup memory,
// SIMD occupancy), and it does not touch MSL codegen at all. Those require
// profiling real kernels on real hardware, which this pass has no way to
// know. Treat every FusedKernelSpec this produces as "safe to try",
// not "guaranteed fast."
//
// Rules encoded here (matching the original plan):
//   1. RMSNorm -> MatMul fuses ONLY if the RMSNorm output has exactly one
//      consumer (the matmul itself). If anything else reads the
//      normalized tensor, fusing would require recomputing it or keeping
//      an extra buffer alive -- so we refuse and leave both ops separate.
//   2. Attention is never merged with anything else, in either direction.
//      It's already the single most complex kernel in the graph; folding
//      more into it multiplies debugging surface for no clear win.
//   3. The MLP block (gate matmul, up matmul, silu, elementwise mul, down
//      matmul) fuses into one group ONLY if every intermediate tensor
//      (gate, up, gate_act, mlp_hidden) is single-consumer within the
//      block. If a later block or a debug hook reads any of those
//      intermediates, the whole MLP group is left unfused.
//   4. Residual adds (Add nodes that combine a block's output with its
//      block input) are never absorbed into a fusion group -- they mark
//      buffer lifetime boundaries and fusing across them risks aliasing
//      bugs that are exactly the kind of "silently wrong numbers" this
//      project is trying to avoid.

struct FusionDiagnostic {
    std::string node_id;
    std::string reason;   // human-readable reason fusion was skipped/applied
    bool fused;
};

struct FusionResult {
    std::vector<FusedKernelSpec> specs;
    std::vector<FusionDiagnostic> diagnostics;  // audit trail for debugging
};

// Runs the fusion pass. Never throws on graphs it doesn't understand --
// unrecognized or ambiguous regions are left as single-op "fusion groups"
// (i.e. not fused) rather than guessed at, and a diagnostic explains why.
FusionResult run_fusion_pass(const Graph& g);

} // namespace lattice
