#pragma once

#include "osmium-batch.h"
#include "osmium-graph.h"
#include "osmium-kv-cache-iswa.h"
#include "osmium-memory.h"
#include "osmium-memory-recurrent.h"

#include <memory>
#include <vector>

//
// osmium_memory_hybrid_iswa
//

// utilizes instances of osmium_memory_recurrent and osmium_kv_cache_iswa to
//   support models where each layer may be either attention-based (with SWA support) or recurrent

class osmium_memory_hybrid_iswa : public osmium_memory_i {
public:
    osmium_memory_hybrid_iswa(
        const osmium_model & model,
                      bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   swa_full,
                 uint32_t   kv_size,
                 uint32_t   n_ubatch,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn = nullptr,
    const layer_filter_cb & filter_recr = nullptr);

    ~osmium_memory_hybrid_iswa() = default;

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
    void state_read (osmium_io_read_i  & io, osmium_seq_id seq_id = -1, osmium_state_seq_flags flags = 0)       override;

    //
    // osmium_memory_hybrid_iswa specific API
    //

    osmium_kv_cache_iswa * get_mem_attn() const;
    osmium_memory_recurrent * get_mem_recr() const;

private:
    const osmium_hparams & hparams;

    const std::unique_ptr<osmium_kv_cache_iswa> mem_attn;
    const std::unique_ptr<osmium_memory_recurrent> mem_recr;
};

class osmium_memory_hybrid_iswa_context : public osmium_memory_context_i {
public:
    using slot_info_vec_t = osmium_kv_cache::slot_info_vec_t;

    // init failure
    explicit osmium_memory_hybrid_iswa_context(osmium_memory_status status);

    // init full
    explicit osmium_memory_hybrid_iswa_context(osmium_memory_hybrid_iswa * mem);

    // init update
    explicit osmium_memory_hybrid_iswa_context(
        osmium_memory_hybrid_iswa * mem,
                   osmium_context * lctx,
                            bool   optimize);

    // init success
    osmium_memory_hybrid_iswa_context(
           osmium_memory_hybrid_iswa * mem,
                    slot_info_vec_t   sinfos_base,
                    slot_info_vec_t   sinfos_swa,
          std::vector<osmium_ubatch>   ubatches);

    ~osmium_memory_hybrid_iswa_context() = default;

    bool next()  override;
    bool apply() override;

    osmium_memory_status  get_status() const override;
    const osmium_ubatch & get_ubatch() const override;

    //
    // osmium_memory_hybrid_iswa_context
    //

    const osmium_kv_cache_iswa_context * get_attn() const;
    const osmium_memory_recurrent_context * get_recr() const;

private:
    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<osmium_ubatch> ubatches;

    const osmium_memory_context_ptr ctx_attn;
    const osmium_memory_context_ptr ctx_recr;

    const osmium_memory_status status;
};
