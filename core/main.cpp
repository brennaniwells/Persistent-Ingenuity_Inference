// Lattice core CLI: loads a graph.json, runs the Phase 2 fusion pass, and
// prints a diagnostic report. This is the first piece of the pipeline that
// actually runs end-to-end (loader -> fusion), so Phase 1's validation
// checkpoint has something real to check against instead of eyeballing
// JSON by hand.
//
// Usage: ./lattice_core path/to/graph.json
#include "ir.hpp"
#include "fusion.hpp"
#include <iostream>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: " << argv[0] << " <graph.json>\n";
        return 1;
    }

    try {
        lattice::Graph g = lattice::load_graph(argv[1]);
        std::cout << "loaded graph: model=" << g.model_id
                  << " quant=" << g.quant_type
                  << " nodes=" << g.nodes.size()
                  << " tensors=" << g.tensors.size() << "\n\n";

        lattice::FusionResult result = lattice::run_fusion_pass(g);

        std::cout << "fusion result: " << result.specs.size() << " kernel groups\n";
        int fused_count = 0;
        for (const auto& spec : result.specs) {
            if (spec.op_sequence.size() > 1) {
                fused_count++;
                std::cout << "  [FUSED] " << spec.name << " <- ";
                for (const auto& id : spec.op_sequence) std::cout << id << " ";
                std::cout << "\n";
            }
        }
        std::cout << "\n" << fused_count << " groups actually fused, "
                  << (result.specs.size() - fused_count) << " left single-op\n\n";

        std::cout << "diagnostics:\n";
        for (const auto& d : result.diagnostics) {
            std::cout << "  " << d.node_id << ": "
                      << (d.fused ? "[fused] " : "[skipped] ") << d.reason << "\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
