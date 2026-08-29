#pragma once
#include <string>
#include <vector>
#include <cstdint>
#include <variant>
#include <optional>

namespace lattice {

enum class OpKind {
    Embed,
    MatMul,
    RMSNorm,
    RoPE,
    SiLU,
    Softmax,
    Attention,
    Add,        // residual adds and elementwise mul (see ir_loader.cpp note --
                // these need to split into separate OpKinds before Phase 2
                // fusion rules must distinguish + from *)
    Unknown
};

struct TensorShape {
    std::vector<int64_t> dims;
};

struct TensorRef {
    std::string name;
    TensorShape shape;
    std::string dtype;
};

struct IRNode {
    std::string id;
    OpKind kind = OpKind::Unknown;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::vector<std::pair<std::string, double>> params;
};

struct Graph {
    std::vector<IRNode> nodes;
    std::vector<TensorRef> tensors;
    std::string model_id;
    std::string quant_type;
};

// Result of Phase 2 fusion. See fusion.hpp for the pass that produces these.
struct FusedKernelSpec {
    std::string name;
    std::vector<std::string> op_sequence;   // node ids folded into this kernel,
                                             // in execution order
    std::vector<TensorRef> inputs;
    std::vector<TensorRef> outputs;
    std::vector<std::pair<std::string, int>> buffer_reuse;
};

OpKind op_kind_from_string(const std::string& s);

// Parses a graph.json file (see scripts/tracer.py) into a Graph.
// Throws std::runtime_error on malformed input -- see ir_loader.cpp.
Graph load_graph(const std::string& json_path);

} // namespace lattice
