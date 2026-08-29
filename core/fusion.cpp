#include "fusion.hpp"
#include <unordered_map>
#include <unordered_set>
#include <algorithm>

namespace lattice {

namespace {

std::unordered_map<std::string, std::vector<std::string>> build_fanout(const Graph& g) {
    std::unordered_map<std::string, std::vector<std::string>> fanout;
    for (const auto& node : g.nodes) {
        for (const auto& in : node.inputs) {
            fanout[in].push_back(node.id);
        }
    }
    return fanout;
}

bool single_consumer(const std::unordered_map<std::string, std::vector<std::string>>& fanout,
                      const std::string& tensor_name) {
    auto it = fanout.find(tensor_name);
    return it == fanout.end() || it->second.size() <= 1;
}

const IRNode* find_node(const Graph& g, const std::string& id) {
    for (const auto& n : g.nodes) if (n.id == id) return &n;
    return nullptr;
}

const IRNode* single_downstream(const Graph& g,
                                 const std::unordered_map<std::string, std::vector<std::string>>& fanout,
                                 const std::string& output_tensor) {
    auto it = fanout.find(output_tensor);
    if (it == fanout.end() || it->second.size() != 1) return nullptr;
    return find_node(g, it->second[0]);
}

} // namespace

FusionResult run_fusion_pass(const Graph& g) {
    FusionResult result;
    auto fanout = build_fanout(g);
    std::unordered_set<std::string> consumed;

    for (const auto& node : g.nodes) {
        if (consumed.count(node.id)) continue;

        if (node.kind == OpKind::Attention) {
            FusedKernelSpec spec;
            spec.name = "attn_" + node.id;
            spec.op_sequence = {node.id};
            result.specs.push_back(spec);
            result.diagnostics.push_back({node.id, "attention kept isolated by policy", false});
            consumed.insert(node.id);
            continue;
        }

        if (node.kind == OpKind::Add) {
            FusedKernelSpec spec;
            spec.name = "residual_" + node.id;
            spec.op_sequence = {node.id};
            result.specs.push_back(spec);
            result.diagnostics.push_back({node.id, "residual add left unfused (buffer lifetime boundary)", false});
            consumed.insert(node.id);
            continue;
        }

        if (node.kind == OpKind::RMSNorm && node.outputs.size() == 1) {
            const IRNode* next = single_downstream(g, fanout, node.outputs[0]);
            if (next && next->kind == OpKind::MatMul && !consumed.count(next->id)) {
                FusedKernelSpec spec;
                spec.name = "rmsnorm_matmul_" + node.id;
                spec.op_sequence = {node.id, next->id};
                result.specs.push_back(spec);
                result.diagnostics.push_back({node.id,
                    "fused with " + next->id + ": rmsnorm output is single-consumer", true});
                consumed.insert(node.id);
                consumed.insert(next->id);
                continue;
            } else {
                result.diagnostics.push_back({node.id,
                    next ? "next node is not a matmul, or already claimed by another group"
                         : "rmsnorm output has multiple consumers, cannot fuse safely", false});
            }
        }

        if (node.kind == OpKind::MatMul) {
            const IRNode* silu_node = nullptr;
            for (const auto& out : node.outputs) {
                const IRNode* candidate = single_downstream(g, fanout, out);
                if (candidate && candidate->kind == OpKind::SiLU) { silu_node = candidate; break; }
            }
            if (silu_node && silu_node->outputs.size() == 1) {
                const IRNode* mul_node = single_downstream(g, fanout, silu_node->outputs[0]);
                if (mul_node && mul_node->outputs.size() == 1) {
                    const IRNode* down_node = single_downstream(g, fanout, mul_node->outputs[0]);
                    if (down_node && down_node->kind == OpKind::MatMul) {
                        bool up_ok = true;
                        std::string up_matmul_id;
                        for (const auto& in : mul_node->inputs) {
                            if (in == silu_node->outputs[0]) continue;
                            const IRNode* up_producer = nullptr;
                            for (const auto& n2 : g.nodes) {
                                if (std::find(n2.outputs.begin(), n2.outputs.end(), in) != n2.outputs.end()) {
                                    up_producer = &n2; break;
                                }
                            }
                            if (!up_producer || up_producer->kind != OpKind::MatMul ||
                                consumed.count(up_producer->id)) {
                                up_ok = false;
                            } else {
                                up_matmul_id = up_producer->id;
                            }
                        }
                        if (up_ok && !up_matmul_id.empty() &&
                            !consumed.count(silu_node->id) && !consumed.count(mul_node->id) &&
                            !consumed.count(down_node->id)) {
                            FusedKernelSpec spec;
                            spec.name = "mlp_fused_" + node.id;
                            spec.op_sequence = {node.id, up_matmul_id, silu_node->id,
                                                 mul_node->id, down_node->id};
                            result.specs.push_back(spec);
                            result.diagnostics.push_back({node.id,
                                "fused full MLP block (gate/up/silu/mul/down), all intermediates single-consumer", true});
                            for (const auto& id : spec.op_sequence) consumed.insert(id);
                            continue;
                        } else {
                            result.diagnostics.push_back({node.id,
                                "MLP-shaped pattern found but an intermediate has multiple consumers -- not fused", false});
                        }
                    }
                }
            }
        }

        if (!consumed.count(node.id)) {
            FusedKernelSpec spec;
            spec.name = "single_" + node.id;
            spec.op_sequence = {node.id};
            result.specs.push_back(spec);
            result.diagnostics.push_back({node.id, "no applicable fusion rule matched", false});
            consumed.insert(node.id);
        }
    }

    return result;
}

} // namespace lattice
