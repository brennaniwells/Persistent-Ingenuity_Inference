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
    Add,        // residual adds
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

struct FusedKernelSpec {
    std::string name;
    std::vector<std::string> op_sequence;
    std::vector<TensorRef> inputs;
    std::vector<TensorRef> outputs;
    std::vector<std::pair<std::string, int>> buffer_reuse;
};

OpKind op_kind_from_string(const std::string& s);

} // namespace lattice
