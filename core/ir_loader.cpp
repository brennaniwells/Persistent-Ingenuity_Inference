#include "ir.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace lattice {

OpKind op_kind_from_string(const std::string& s) {
    static const std::unordered_map<std::string, OpKind> table = {
        {"embed", OpKind::Embed},
        {"matmul", OpKind::MatMul},
        {"rmsnorm", OpKind::RMSNorm},
        {"rope", OpKind::RoPE},
        {"silu", OpKind::SiLU},
        {"softmax", OpKind::Softmax},
        {"attention", OpKind::Attention},
        {"add", OpKind::Add},
    };
    auto it = table.find(s);
    return it != table.end() ? it->second : OpKind::Unknown;
}

Graph load_graph_stub(const std::string& /*json_path*/) {
    Graph g;
    g.model_id = "stub";
    g.quant_type = "f16";
    return g;
}

} // namespace lattice
