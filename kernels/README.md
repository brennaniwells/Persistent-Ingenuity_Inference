# kernels/

Phase 3 output lands here: hand-written .metal files first (RMSNorm+QKV
proj, attention core, fused MLP), then template-generated ones once the
codegen approach is validated against these three by hand.

Naming convention: `<fusion_group>_<quant_type>.metal`
e.g. `rmsnorm_qkv_f16.metal`, `attention_core_f16.metal`, `mlp_fused_f16.metal`

Compile check (once a kernel exists):
    xcrun -sdk macosx metal -c rmsnorm_qkv_f16.metal -o rmsnorm_qkv_f16.air
    xcrun -sdk macosx metallib rmsnorm_qkv_f16.air -o rmsnorm_qkv_f16.metallib
