#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "osmium.h"
#include "osmium-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

//
// llama architecture queries
//

// all the LLM architectures known to the library
OSMIUM_API std::vector<llm_arch> osmium_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
OSMIUM_API const char * osmium_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
OSMIUM_API llm_arch osmium_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
OSMIUM_API std::string osmium_arch_kv_name(llm_arch arch, llm_kv key);

OSMIUM_API bool osmium_arch_supports_sm_tensor(llm_arch arch);

OSMIUM_API bool osmium_arch_supports_mixed_batch(llm_arch arch);

// FIXME temporary function for better error messages
OSMIUM_API bool osmium_arch_supports_save(llm_arch arch);

// Reserve a new compute graph. It is valid until the next call to osmium_graph_reserve.
OSMIUM_API struct ggml_cgraph * osmium_graph_reserve(
        struct osmium_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
OSMIUM_API ggml_type osmium_ftype_get_default_type(osmium_ftype ftype);

struct quantize_state_impl;

OSMIUM_API quantize_state_impl * osmium_quant_init(
        const osmium_model * model,
        const osmium_model_quantize_params * params);

OSMIUM_API void osmium_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct osmium_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with osmium_model_free().
OSMIUM_API osmium_model * osmium_quant_model_from_metadata(const osmium_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
OSMIUM_API bool osmium_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use osmium_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
OSMIUM_API void osmium_quant_compute_types(
        quantize_state_impl * qs,
        osmium_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct osmium_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct osmium_device_memory_data {
    int64_t total;
    int64_t free;
    osmium_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using osmium_memory_breakdown = std::map<ggml_backend_buffer_type_t, osmium_memory_breakdown_data>;

OSMIUM_API int32_t osmium_model_n_expert (const struct osmium_model * model);
OSMIUM_API int32_t osmium_model_n_devices(const struct osmium_model * model);

OSMIUM_API ggml_backend_dev_t osmium_model_get_device(const struct osmium_model * model, int i);

OSMIUM_API osmium_memory_breakdown osmium_get_memory_breakdown(const struct osmium_context * ctx);

OSMIUM_API std::vector<ggml_tensor *> osmium_memory_get_tensors(const osmium_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
OSMIUM_API std::vector<ggml_backend_buffer_t> osmium_memory_get_buffers(const osmium_memory_t mem);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
OSMIUM_API void osmium_model_set_attn_rot(struct osmium_model * model, bool value);

// Marks the entries that a decision head (clef, vllm-decision2) reads, the default is 0
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// A run of entries with the same value is one span, spans must be separated by entries with value 0
// An option belongs to the last question before it
enum osmium_decision_order {
    OSMIUM_DECISION_ORDER_NONE            = 0, // not read by the head
    OSMIUM_DECISION_ORDER_QUESTION_NOUL   = 1, // text of a question
    OSMIUM_DECISION_ORDER_QUESTION_CHOICE = 2,
    OSMIUM_DECISION_ORDER_QUESTION_SCORE  = 3,
    OSMIUM_DECISION_ORDER_OPTION          = 4, // text of an option
};
// The embeddings output has one value per entry: row i is the score of option i
OSMIUM_API bool osmium_batch_ext_set_decision_order(struct osmium_batch_ext * batch, int32_t idx, enum osmium_decision_order order);

// Questions packed after a shared state in one sequence, contexts without memory only
// 0 (default) is the state, k > 0 the k-th question; full attention layers hide other questions from a question
OSMIUM_API bool osmium_batch_ext_set_decision_group(struct osmium_batch_ext * batch, int32_t idx, int32_t group);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
OSMIUM_API const char * osmium_model_decision_label(const struct osmium_model * model, uint32_t i);

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
OSMIUM_API uint32_t osmium_model_get_tok_embd(const struct osmium_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
OSMIUM_API uint32_t osmium_model_get_tok_embd_rows(const struct osmium_model * model, const osmium_token * tokens, uint32_t n_tokens, float * out);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
OSMIUM_API uint32_t osmium_model_n_tokens_delay(const struct osmium_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
OSMIUM_API bool osmium_model_classifier_free_guidance(const struct osmium_model * model);
