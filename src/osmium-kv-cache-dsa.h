#pragma once

#include "osmium-kv-cache.h"

#include <vector>

//
// osmium_kv_cache_dsa
//

// utilizes two instances of osmium_kv_cache:
// - the first instance is for caching key tensors of the model,
// - the second instance is for caching lightning indexer key tensors

class osmium_kv_cache_dsa : public osmium_memory_i {
public:
    osmium_kv_cache_dsa(
            const osmium_model & model,
                         bool   no_alloc,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_swa,
               osmium_swa_type   swa_type,
        const layer_filter_cb & filter_mla,
        const layer_filter_cb & filter_lid,
        const  layer_reuse_cb & reuse);

    ~osmium_kv_cache_dsa() = default;

    //
    // osmium_memory_i
    //

    osmium_memory_context_ptr init_batch(
            osmium_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    osmium_memory_context_ptr init_full() override;

    osmium_memory_context_ptr init_update(osmium_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (osmium_seq_id seq_id,                              osmium_pos p0, osmium_pos p1) override;
    void seq_cp  (osmium_seq_id seq_id_src, osmium_seq_id seq_id_dst, osmium_pos p0, osmium_pos p1) override;
    void seq_keep(osmium_seq_id seq_id)                                                          override;
    void seq_add (osmium_seq_id seq_id,                              osmium_pos p0, osmium_pos p1, osmium_pos shift) override;
    void seq_div (osmium_seq_id seq_id,                              osmium_pos p0, osmium_pos p1, int d) override;

    osmium_pos seq_pos_min(osmium_seq_id seq_id) const override;
    osmium_pos seq_pos_max(osmium_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(osmium_io_write_i & io, osmium_seq_id seq_id = -1, osmium_state_seq_flags flags = 0) const override;
    void state_read (osmium_io_read_i  & io, osmium_seq_id seq_id = -1, osmium_state_seq_flags flags = 0) override;

    //
    // osmium_kv_cache_dsa specific API
    //

    osmium_kv_cache * get_mla() const;
    osmium_kv_cache * get_lid() const;

private:
    // we keep indexer KV cache hparams instance here as osmium_kv_cache stores only reference to it
    osmium_hparams hparams_lid;
    const uint32_t n_stream  = 1;

    std::unique_ptr<osmium_kv_cache> kv_mla;
    std::unique_ptr<osmium_kv_cache> kv_lid;
};

class osmium_kv_cache_dsa_context : public osmium_memory_context_i {
public:
    using slot_info_vec_t = osmium_kv_cache::slot_info_vec_t;

    // used for errors
    osmium_kv_cache_dsa_context(osmium_memory_status status);

    // used to create a full-cache context
    osmium_kv_cache_dsa_context(
            osmium_kv_cache_dsa * kv);

    // used to create an update context
    osmium_kv_cache_dsa_context(
            osmium_kv_cache_dsa * kv,
            osmium_context * lctx,
            bool optimize);

    // used to create a batch processing context from a batch
    osmium_kv_cache_dsa_context(
            osmium_kv_cache_dsa * kv,
            slot_info_vec_t sinfos_base,
            slot_info_vec_t sinfos_ik,
            std::vector<osmium_ubatch> ubatches);

    virtual ~osmium_kv_cache_dsa_context();

    //
    // osmium_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    osmium_memory_status  get_status() const override;
    const osmium_ubatch & get_ubatch() const override;

    //
    // osmium_kv_cache_dsa_context specific API
    //

    const osmium_kv_cache_context * get_mla() const;
    const osmium_kv_cache_context * get_lid()  const;

private:
    //osmium_kv_cache_dsa * kv;

    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<osmium_ubatch> ubatches;

    const osmium_memory_context_ptr ctx_mla;
    const osmium_memory_context_ptr ctx_lid;

    const osmium_memory_status status;
};
