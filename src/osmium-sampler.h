#pragma once

#include "osmium.h"

#include <vector>

struct osmium_vocab;
struct osmium_grammar;

// sampler chain

struct osmium_sampler_chain {
    osmium_sampler_chain_params params;

    // has .backend_init() been called?
    bool is_init = false;

    uint32_t n_nodes = 0;

    struct info {
        bool is_backend;

        osmium_sampler * ptr;
    };

    std::vector<info> samplers;

    // pre-allocated buffer for osmium_sampler_sample to avoid repeated allocations
    std::vector<osmium_token_data> cur;

    // timing

    mutable int64_t t_sample_us;

    mutable int32_t n_sample;
};

uint32_t osmium_sampler_backend_n_nodes(const osmium_sampler * sampler);
void osmium_sampler_backend_begin(osmium_sampler * sampler);

struct osmium_sampler * osmium_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<osmium_token>> & seq_breakers);
