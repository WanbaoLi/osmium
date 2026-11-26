#pragma once

#include "osmium-kv-cache.h"

#include <vector>

// osmium_kv_cache_msa

// uses two instances of osmium_kv_cache, one for K/V tensors, and one for the MSA indexer tensors
// both receive identical sequence operations and identical ubatches, so their cell layouts stay in synced.
// the context also exposes per-ubatch pos - cell translation maps populated from osmium_kv_cells via
// osmium_kv_cache::get_cells(), which the model graph uses to run MSA block selection in position space

class osmium_kv_cache_msa : public osmium_memory_i {
public:
    osmium_kv_cache_msa(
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
        const layer_filter_cb & filter,
        const layer_filter_cb & filter_idx,
        const  layer_reuse_cb & reuse);

    ~osmium_kv_cache_msa() = default;

    // osmium_memory_i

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

    // osmium_kv_cache_msa specific API

    osmium_kv_cache * get_base() const;
    osmium_kv_cache * get_idx () const;

    uint32_t       get_n_seq_max() const { return n_seq_max; }
    uint32_t       get_n_swa()    const { return n_swa; }
    osmium_swa_type get_swa_type() const { return swa_type; }

private:
    // keep the indexer KV cache hparams instance here as osmium_kv_cache stores only a reference
    osmium_hparams hparams_idx;

    const uint32_t n_stream  = 1;
    const uint32_t n_seq_max = 1;

    const uint32_t       n_swa    = 0;
    const osmium_swa_type swa_type = OSMIUM_SWA_TYPE_NONE;

    std::unique_ptr<osmium_kv_cache> kv_base;
    std::unique_ptr<osmium_kv_cache> kv_idx;
};

class osmium_kv_cache_msa_context : public osmium_memory_context_i {
public:
    using slot_info_vec_t = osmium_kv_cache::slot_info_vec_t;

    // used for errors
    osmium_kv_cache_msa_context(osmium_memory_status status);

    // used to create a full-cache context
    osmium_kv_cache_msa_context(
            osmium_kv_cache_msa * kv);

    // used to create an update context
    osmium_kv_cache_msa_context(
            osmium_kv_cache_msa * kv,
            osmium_context * lctx,
            bool optimize);

    // used to create a batch processing context from a batch
    osmium_kv_cache_msa_context(
            osmium_kv_cache_msa * kv,
            slot_info_vec_t sinfos_base,
            slot_info_vec_t sinfos_idx,
            std::vector<osmium_ubatch> ubatches);

    virtual ~osmium_kv_cache_msa_context();

    // osmium_memory_context_i

    bool next()  override;
    bool apply() override;

    osmium_memory_status  get_status() const override;
    const osmium_ubatch & get_ubatch() const override;

    // osmium_kv_cache_msa_context specific API

    const osmium_kv_cache_context * get_base() const;
    const osmium_kv_cache_context * get_idx () const;

    // max position currently present in the cache plus one, padded MSA blocks are defined over token positions
    // so the block-selection tensors are sized by this value rather than by the number of cells
    uint32_t get_n_pos() const;

    // position <-> cell translation maps, populated from the base cache cells
    // the model graph relates cache contents to token positions only through these per ubatch inputs
    // value for empty or other-sequence cells is 0 so consumers must mask them
    void set_input_cell_pos(ggml_tensor * dst, const osmium_ubatch * ubatch, int32_t div) const;
    // positions without a cell map to cell 0, consumers must mask them assumes one sequence per stream
    void set_input_pos_slot(ggml_tensor * dst, const osmium_ubatch * ubatch) const;
    void set_input_pos_mask(ggml_tensor * dst, const osmium_ubatch * ubatch) const;

private:
    osmium_kv_cache_msa * kv;

    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<osmium_ubatch> ubatches;

    const osmium_memory_context_ptr ctx_base;
    const osmium_memory_context_ptr ctx_idx;

    const osmium_memory_status status;
};
