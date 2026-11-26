#pragma once

#include "osmium.h"

#include <string>
#include <vector>
#include <memory>

// pre-tokenization types
enum osmium_vocab_pre_type {
    OSMIUM_VOCAB_PRE_TYPE_DEFAULT           = 0,
    OSMIUM_VOCAB_PRE_TYPE_LLAMA3            = 1,
    OSMIUM_VOCAB_PRE_TYPE_DEEPSEEK_LLM      = 2,
    OSMIUM_VOCAB_PRE_TYPE_DEEPSEEK_CODER    = 3,
    OSMIUM_VOCAB_PRE_TYPE_FALCON            = 4,
    OSMIUM_VOCAB_PRE_TYPE_MPT               = 5,
    OSMIUM_VOCAB_PRE_TYPE_STARCODER         = 6,
    OSMIUM_VOCAB_PRE_TYPE_GPT2              = 7,
    OSMIUM_VOCAB_PRE_TYPE_REFACT            = 8,
    OSMIUM_VOCAB_PRE_TYPE_COMMAND_R         = 9,
    OSMIUM_VOCAB_PRE_TYPE_STABLELM2         = 10,
    OSMIUM_VOCAB_PRE_TYPE_QWEN2             = 11,
    OSMIUM_VOCAB_PRE_TYPE_OLMO              = 12,
    OSMIUM_VOCAB_PRE_TYPE_DBRX              = 13,
    OSMIUM_VOCAB_PRE_TYPE_SMAUG             = 14,
    OSMIUM_VOCAB_PRE_TYPE_PORO              = 15,
    OSMIUM_VOCAB_PRE_TYPE_CHATGLM3          = 16,
    OSMIUM_VOCAB_PRE_TYPE_CHATGLM4          = 17,
    OSMIUM_VOCAB_PRE_TYPE_VIKING            = 18,
    OSMIUM_VOCAB_PRE_TYPE_JAIS              = 19,
    OSMIUM_VOCAB_PRE_TYPE_TEKKEN            = 20,
    OSMIUM_VOCAB_PRE_TYPE_SMOLLM            = 21,
    OSMIUM_VOCAB_PRE_TYPE_CODESHELL         = 22,
    OSMIUM_VOCAB_PRE_TYPE_BLOOM             = 23,
    OSMIUM_VOCAB_PRE_TYPE_GPT3_FINNISH      = 24,
    OSMIUM_VOCAB_PRE_TYPE_EXAONE            = 25,
    OSMIUM_VOCAB_PRE_TYPE_CHAMELEON         = 26,
    OSMIUM_VOCAB_PRE_TYPE_MINERVA           = 27,
    OSMIUM_VOCAB_PRE_TYPE_DEEPSEEK3_LLM     = 28,
    OSMIUM_VOCAB_PRE_TYPE_GPT4O             = 29,
    OSMIUM_VOCAB_PRE_TYPE_SUPERBPE          = 30,
    OSMIUM_VOCAB_PRE_TYPE_TRILLION          = 31,
    OSMIUM_VOCAB_PRE_TYPE_BAILINGMOE        = 32,
    OSMIUM_VOCAB_PRE_TYPE_LLAMA4            = 33,
    OSMIUM_VOCAB_PRE_TYPE_PIXTRAL           = 34,
    OSMIUM_VOCAB_PRE_TYPE_SEED_CODER        = 35,
    OSMIUM_VOCAB_PRE_TYPE_HUNYUAN           = 36,
    OSMIUM_VOCAB_PRE_TYPE_KIMI_K2           = 37,
    OSMIUM_VOCAB_PRE_TYPE_HUNYUAN_DENSE     = 38,
    OSMIUM_VOCAB_PRE_TYPE_GROK_2            = 39,
    OSMIUM_VOCAB_PRE_TYPE_GRANITE_DOCLING   = 40,
    OSMIUM_VOCAB_PRE_TYPE_MINIMAX_M2        = 41,
    OSMIUM_VOCAB_PRE_TYPE_AFMOE             = 42,
    OSMIUM_VOCAB_PRE_TYPE_SOLAR_OPEN        = 43,
    OSMIUM_VOCAB_PRE_TYPE_YOUTU             = 44,
    OSMIUM_VOCAB_PRE_TYPE_EXAONE_MOE        = 45,
    OSMIUM_VOCAB_PRE_TYPE_QWEN35            = 46,
    OSMIUM_VOCAB_PRE_TYPE_TINY_AYA          = 47,
    OSMIUM_VOCAB_PRE_TYPE_JOYAI_LLM         = 48,
    OSMIUM_VOCAB_PRE_TYPE_JAIS2             = 49,
    OSMIUM_VOCAB_PRE_TYPE_GEMMA4            = 50,
    OSMIUM_VOCAB_PRE_TYPE_SARVAM_MOE        = 51,
    OSMIUM_VOCAB_PRE_TYPE_MINICPM5          = 52,
    OSMIUM_VOCAB_PRE_TYPE_WHITESPACE        = 53,
    OSMIUM_VOCAB_PRE_TYPE_GRANITE_EMB_MULTI = 54,
    OSMIUM_VOCAB_PRE_TYPE_MELLUM2           = 55,
    OSMIUM_VOCAB_PRE_TYPE_LAGUNA            = 56,
    OSMIUM_VOCAB_PRE_TYPE_HY_V4             = 57,
    OSMIUM_VOCAB_PRE_TYPE_SPARK2_5          = 58,
    OSMIUM_VOCAB_PRE_TYPE_UFAKZEKA          = 59,
    OSMIUM_VOCAB_PRE_TYPE_MMBERT            = 60,
    OSMIUM_VOCAB_PRE_TYPE_K2_HORIZON        = 61,
    OSMIUM_VOCAB_PRE_TYPE_FLINT             = 62,
    OSMIUM_VOCAB_PRE_TYPE_DOMYN_SMALL       = 63,
    OSMIUM_VOCAB_PRE_TYPE_NEMOTRON_3_5_EMBD = 64,
    OSMIUM_VOCAB_PRE_TYPE_SOPRANO           = 65,
    OSMIUM_VOCAB_PRE_TYPE_TEKKEN_NUM3       = 66,
    OSMIUM_VOCAB_PRE_TYPE_ZONOS3            = 67,
};

// HF Metaspace pre-tokenizer prepend_scheme
enum osmium_metaspace_prepend_scheme {
    OSMIUM_METASPACE_PREPEND_SCHEME_NEVER  = 0,
    OSMIUM_METASPACE_PREPEND_SCHEME_FIRST  = 1,
    OSMIUM_METASPACE_PREPEND_SCHEME_ALWAYS = 2,
};

struct LLM_KV;
struct osmium_model_loader;

struct osmium_vocab {
    struct token_data {
        std::string      text;
        float            score;
        osmium_token_attr attr;
    };

    struct normalizer_options {
        bool nfc           = false;
        bool lowercase     = true;
        bool strip_accents = true;
        // TODO: clean_text, handle_chinese_chars
    };

    osmium_vocab();
    ~osmium_vocab();

    void load(osmium_model_loader & ml, const LLM_KV & kv);

    std::string get_tokenizer_model() const;
    std::string get_tokenizer_pre() const;

    enum osmium_vocab_type     get_type()     const;
    enum osmium_vocab_pre_type get_pre_type() const;

    uint32_t n_tokens() const;
    uint32_t n_token_types() const;

    std::string type_name() const;

    bool is_normal      (osmium_token id) const;
    bool is_unknown     (osmium_token id) const;
    bool is_control     (osmium_token id) const;
    bool is_byte        (osmium_token id) const;
    bool is_user_defined(osmium_token id) const;
    bool is_unused      (osmium_token id) const;
    bool is_eog         (osmium_token id) const;

    uint8_t     token_to_byte(osmium_token id) const;
    osmium_token byte_to_token(uint8_t ch)     const;

    osmium_token text_to_token(const std::string & text) const;

    const token_data & get_token_data(osmium_token id) const;

    const char *     token_get_text (osmium_token id) const;
    float            token_get_score(osmium_token id) const;
    osmium_token_attr token_get_attr (osmium_token id) const;

    osmium_token token_bos() const;
    osmium_token token_eos() const;
    osmium_token token_eot() const;
    osmium_token token_eom() const;
    osmium_token token_unk() const;
    osmium_token token_sep() const;
    osmium_token token_nl () const;
    osmium_token token_pad() const;
    osmium_token token_mask() const;

    osmium_token token_prefix() const;
    osmium_token token_middle() const;
    osmium_token token_suffix() const;

    osmium_token token_fim_pre() const;
    osmium_token token_fim_suf() const;
    osmium_token token_fim_mid() const;
    osmium_token token_fim_pad() const;
    osmium_token token_fim_rep() const;
    osmium_token token_fim_sep() const;

    bool get_add_space_prefix          () const;
    bool get_add_bos                   () const;
    bool get_add_eos                   () const;
    bool get_add_sep                   () const;
    bool get_dna_auto_tags             () const;
    bool get_ignore_merges             () const;
    bool get_clean_spaces              () const;
    bool get_remove_extra_whitespaces  () const;
    bool get_escape_whitespaces        () const;
    bool get_treat_whitespace_as_suffix() const;
    const normalizer_options & get_normalizer_opts() const;

    const std::vector<osmium_token> & get_suppress_tokens() const;

    int max_token_len() const;

    int find_bpe_rank(const std::string & token_left, const std::string & token_right) const;
    std::vector<std::string> get_bpe_merges() const;

    std::vector<char> get_precompiled_charsmap() const;

    int32_t tokenize(
                   const char * text,
                      int32_t   text_len,
                  osmium_token * tokens,
                      int32_t   n_tokens_max,
                         bool   add_special,
                         bool   parse_special) const;

    std::vector<osmium_token> tokenize(
            const std::string & raw_text,
                         bool   add_special,
                         bool   parse_special = false) const;

    // does not write null-terminator to buf
    int32_t token_to_piece(
                  osmium_token   token,
                         char * buf,
                      int32_t   length,
                      int32_t   lstrip,
                         bool   special) const;

    // use cached data
    const std::string & token_to_piece(osmium_token token) const;

    int32_t detokenize(
            const osmium_token * tokens,
                      int32_t   n_tokens,
                         char * text,
                      int32_t   text_len_max,
                         bool   remove_special,
                         bool   unparse_special) const;

    std::string detokenize(
            const std::vector<osmium_token> & tokens,
                                      bool   special) const;

    void print_info() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
