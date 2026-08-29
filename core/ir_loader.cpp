#include "ir.hpp"
#include "json.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <iostream>

namespace lattice {

OpKind op_kind_from_string(const std::string& s) {
    static const std::unordered_map<std::string, OpKind> table = {
        {"embed", OpKind::Embed},
        {"matmul", OpKind::MatMul},
        {"rmsnorm", OpKind::RMSNorm},
        {"layernorm", OpKind::RMSNorm}, // treated as RMSNorm variant for now
        {"rope", OpKind::RoPE},
        {"silu", OpKind::SiLU},
        {"softmax", OpKind::Softmax},
        {"attention", OpKind::Attention},
        {"add", OpKind::Add},
        {"mul", OpKind::Add}, // elementwise mul reuses Add's node shape for now;
                              // Phase 2 should split this into its own OpKind
                              // before fusion rules need to distinguish + vs *.
    };
    auto it = table.find(s);
    return it != table.end() ? it->second : OpKind::Unknown;
}

static TensorShape parse_shape(const json::Value& arr) {
    TensorShape shape;
    if (!arr.is_array()) return shape;
    for (const auto& d : arr.arr_val) {
        shape.dims.push_back(d.is_number() ? d.as_int() : -1);
    }
    return shape;
}

// Loads graph.json (as emitted by scripts/tracer.py, all three tiers share
// the same {model_id, quant_type, nodes, tensors} schema) into the C++ IR.
//
// This replaces the Phase 0 stub that always returned an empty Graph --
// that stub was silently "successful" no matter what was in the file,
// which is exactly the kind of fake-working code this project is trying
// to avoid. Malformed or missing files now throw, with the byte offset of
// the parse failure from json::Parser.
Graph load_graph(const std::string& json_path) {
    std::ifstream f(json_path);
    if (!f.is_open())
        throw std::runtime_error("load_graph: cannot open " + json_path);

    std::stringstream buf;
    buf << f.rdbuf();
    json::Value root = json::parse(buf.str());

    Graph g;
    g.model_id = root.has("model_id") ? root.at("model_id").as_string() : "unknown";
    g.quant_type = root.has("quant_type") ? root.at("quant_type").as_string() : "f16";

    std::unordered_map<std::string, TensorRef> tensor_lookup;
    if (root.has("tensors")) {
        for (const auto& t : root.at("tensors").arr_val) {
            TensorRef ref;
            ref.name = t.at("name").as_string();
            ref.dtype = t.has("dtype") ? t.at("dtype").as_string() : "unknown";
            if (t.has("shape")) ref.shape = parse_shape(t.at("shape"));
            tensor_lookup[ref.name] = ref;
            g.tensors.push_back(ref);
        }
    }

    if (!root.has("nodes"))
        throw std::runtime_error("load_graph: graph.json missing 'nodes' array");

    for (const auto& n : root.at("nodes").arr_val) {
        IRNode node;
        node.id = n.at("id").as_string();
        node.kind = op_kind_from_string(n.at("kind").as_string());

        if (n.has("inputs")) {
            for (const auto& in : n.at("inputs").arr_val) node.inputs.push_back(in.as_string());
        }
        if (n.has("outputs")) {
            for (const auto& out : n.at("outputs").arr_val) node.outputs.push_back(out.as_string());
        }

        for (const auto& out_name : node.outputs) {
            if (tensor_lookup.find(out_name) == tensor_lookup.end()) {
                TensorRef ref;
                ref.name = out_name;
                ref.dtype = g.quant_type;
                tensor_lookup[out_name] = ref;
                g.tensors.push_back(ref);
            }
        }

        if (node.kind == OpKind::Unknown) {
            std::cerr << "warning: load_graph: node '" << node.id
                      << "' has unrecognized kind, will be skipped by fusion\n";
        }

        g.nodes.push_back(std::move(node));
    }

    return g;
}

} // namespace lattice
