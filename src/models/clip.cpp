#include "models.h"

// Stub to allow osmium-quantize to open mmproj GGUFs

[[noreturn]]
void osmium_model_clip::load_arch_hparams(osmium_model_loader &) {
    GGML_ABORT("CLIP is a quant-only stub; load_arch_hparams should not be called");
}

[[noreturn]]
void osmium_model_clip::load_arch_tensors(osmium_model_loader &) {
    GGML_ABORT("CLIP is a quant-only stub; load_arch_tensors should not be called");
}

[[noreturn]]
std::unique_ptr<llm_graph_context> osmium_model_clip::build_arch_graph(const llm_graph_params &) const {
    GGML_ABORT("CLIP has no inference graph via osmium_model dispatch; runtime lives in tools/mtmd");
}
