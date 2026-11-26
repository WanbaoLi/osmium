#pragma once

#ifndef __cplusplus
#error "This header is for C++ only"
#endif

#include <memory>

#include "osmium.h"

struct osmium_model_deleter {
    void operator()(osmium_model * model) { osmium_model_free(model); }
};

struct osmium_context_deleter {
    void operator()(osmium_context * context) { osmium_free(context); }
};

struct osmium_sampler_deleter {
    void operator()(osmium_sampler * sampler) { osmium_sampler_free(sampler); }
};

struct osmium_adapter_lora_deleter {
    void operator()(osmium_adapter_lora * adapter) { osmium_adapter_lora_free(adapter); }
};

struct osmium_batch_ext_deleter {
    void operator()(osmium_batch_ext * batch) { osmium_batch_ext_free(batch); }
};

typedef std::unique_ptr<osmium_model, osmium_model_deleter> osmium_model_ptr;
typedef std::unique_ptr<osmium_context, osmium_context_deleter> osmium_context_ptr;
typedef std::unique_ptr<osmium_sampler, osmium_sampler_deleter> osmium_sampler_ptr;
typedef std::unique_ptr<osmium_adapter_lora, osmium_adapter_lora_deleter> osmium_adapter_lora_ptr;
typedef std::unique_ptr<osmium_batch_ext, osmium_batch_ext_deleter> osmium_batch_ext_ptr;
