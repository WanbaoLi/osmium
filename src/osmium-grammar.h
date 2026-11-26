#pragma once

#include "osmium.h"

#include <map>
#include <memory>
#include <regex>
#include <string>
#include <vector>

struct osmium_vocab;

// grammar element type
enum osmium_gretype {
    // end of rule definition
    OSMIUM_GRETYPE_END            = 0,

    // start of alternate definition for rule
    OSMIUM_GRETYPE_ALT            = 1,

    // non-terminal element: reference to rule
    OSMIUM_GRETYPE_RULE_REF       = 2,

    // terminal element: character (code point)
    OSMIUM_GRETYPE_CHAR           = 3,

    // inverse char(s) ([^a], [^a-b] [^abc])
    OSMIUM_GRETYPE_CHAR_NOT       = 4,

    // modifies a preceding OSMIUM_GRETYPE_CHAR or OSMIUM_GRETYPE_CHAR_ALT to
    // be an inclusive range ([a-z])
    OSMIUM_GRETYPE_CHAR_RNG_UPPER = 5,

    // modifies a preceding OSMIUM_GRETYPE_CHAR or
    // OSMIUM_GRETYPE_CHAR_RNG_UPPER to add an alternate char to match ([ab], [a-zA])
    OSMIUM_GRETYPE_CHAR_ALT       = 6,

    // any character (.)
    OSMIUM_GRETYPE_CHAR_ANY       = 7,

    // terminal element: token (<[token-id]>, <[token-id,token-id-token-id]>)
    OSMIUM_GRETYPE_TOKEN          = 8,

    // inverse token (!<[token-id]>, !<[token-id,token-id-token-id]>)
    OSMIUM_GRETYPE_TOKEN_NOT      = 9,

    // modifies a preceding OSMIUM_GRETYPE_TOKEN, OSMIUM_GRETYPE_TOKEN_NOT, or OSMIUM_GRETYPE_TOKEN_ALT to be an inclusive range (<[1-5]>)
    OSMIUM_GRETYPE_TOKEN_RNG_UPPER = 10,

    // modifies a preceding OSMIUM_GRETYPE_TOKEN, OSMIUM_GRETYPE_TOKEN_NOT, or OSMIUM_GRETYPE_TOKEN_RNG_UPPER to add an alternate token to match (<[1,5]>, <[1-5,9]>)
    OSMIUM_GRETYPE_TOKEN_ALT       = 11,
};

typedef struct osmium_grammar_element {
    enum osmium_gretype type;
    uint32_t           value; // Unicode code point, rule ID, or token ID
} osmium_grammar_element;

struct osmium_partial_utf8 {
    uint32_t value;    // bit value so far (unshifted)
    int      n_remain; // num bytes remaining; -1 indicates invalid sequence
};

struct osmium_grammar_candidate {
    size_t               index;
    const uint32_t     * code_points;
    osmium_partial_utf8   partial_utf8;
    osmium_token          id;
    bool                 opaque;
};

using osmium_grammar_rule  = std::vector<      osmium_grammar_element>;
using osmium_grammar_stack = std::vector<const osmium_grammar_element *>;

using osmium_grammar_rules      = std::vector<osmium_grammar_rule>;
using osmium_grammar_stacks     = std::vector<osmium_grammar_stack>;
using osmium_grammar_candidates = std::vector<osmium_grammar_candidate>;

// TODO: remove, needed for tests atm
const osmium_grammar_rules  & osmium_grammar_get_rules (const struct osmium_grammar * grammar);
      osmium_grammar_stacks & osmium_grammar_get_stacks(      struct osmium_grammar * grammar);

// takes a set of possible pushdown stacks on a grammar, which are required to
// be positioned at a character range (see `osmium_grammar_advance_stack`), and
// produces the N possible stacks if the given char is accepted at those
// positions
void osmium_grammar_accept(struct osmium_grammar * grammar, uint32_t chr);

std::vector<osmium_grammar_candidate> osmium_grammar_reject_candidates_for_stack(
        const osmium_grammar_rules      & rules,
        const osmium_grammar_stack      & stack,
        const osmium_grammar_candidates & candidates);

std::pair<std::vector<uint32_t>, osmium_partial_utf8> osmium_grammar_decode_utf8(
        const std::string  & src,
        osmium_partial_utf8   partial_start);

struct osmium_grammar_parser {
    const osmium_vocab * vocab;
    std::map<std::string, uint32_t> symbol_ids;

    osmium_grammar_rules rules;

    osmium_grammar_parser(const struct osmium_vocab * vocab = nullptr) : vocab(vocab) {}

    osmium_grammar_stack c_rules() const;

    uint32_t get_symbol_id(const char * src, size_t len);
    uint32_t generate_symbol_id(const std::string & base_name);

    void add_rule(uint32_t rule_id, const osmium_grammar_rule & rule);

    const char * parse_alternates(
            const char        * src,
            const std::string & rule_name,
            uint32_t            rule_id,
            bool                is_nested,
            uint32_t            depth = 0);

    const char * parse_sequence(
            const char         * src,
            const std::string  & rule_name,
            osmium_grammar_rule & rule,
            bool               is_nested,
            uint32_t           depth = 0);

    const char * parse_rule(const char * src);

    bool parse(const char * src);
    void print(FILE * file);
};

struct osmium_grammar_trigger_pattern {
    std::string pattern;
    std::regex  regex;

    size_t find(const std::string & input) const;
};

struct osmium_grammar {
    // maintain a list of osmium_tokens and their positions in the trigger_buffer
    using token_pos = std::pair<osmium_token, std::pair<size_t, size_t>>;

    // note: allow null vocab for testing (not great)
    const osmium_vocab * vocab;

    const std::shared_ptr<const osmium_grammar_rules> rules;
    osmium_grammar_stacks stacks;

    // buffer for partially generated UTF-8 sequence from accepted tokens
    osmium_partial_utf8 partial_utf8;

    // lazy grammars wait for trigger words or tokens before constraining the sampling.
    // we still have trigger_tokens for non-lazy grammars to force printing of special trigger tokens.
    // (useful e.g. for tool_choice=required)
    bool                     lazy             = false;
    bool                     awaiting_trigger = false; // Initialized to true for lazy grammars only
    std::string              trigger_buffer;           // Output buffered by lazy grammar. Will be cleared once trigger is found.
    std::vector<token_pos>   trigger_buffer_positions; // Tokens buffered by lazy grammar. Used to replay when a trigger is found.
    std::vector<osmium_token> trigger_tokens;           // Tokens that trigger a lazy grammar, or tokens to force printing of (even if special).
    std::vector<osmium_grammar_trigger_pattern>
                             trigger_patterns;         // Regular expressions that trigger a lazy grammar. Must be a full match of the entire generated
                                                       // string, and the grammar will be given the string from the first match group onwards.

    // token ids named by token rules, as sorted inclusive ranges. char rules never match these tokens.
    std::vector<std::pair<uint32_t, uint32_t>> opaque_tokens;
};

//
// internal API
//

// note: needed for tests (not great)
struct osmium_grammar * osmium_grammar_init_impl(
        const struct osmium_vocab * vocab,
        const osmium_grammar_element ** rules,
        size_t n_rules,
        size_t start_rule_index);

struct osmium_grammar * osmium_grammar_init_impl(
        const struct osmium_vocab * vocab,
                      const char * grammar_str,
                      const char * grammar_root,
                              bool lazy,
                     const char ** trigger_patterns,
                            size_t num_trigger_patterns,
               const osmium_token * trigger_tokens,
                            size_t num_trigger_tokens);

void osmium_grammar_free_impl(struct osmium_grammar * grammar);

struct osmium_grammar * osmium_grammar_clone_impl(const struct osmium_grammar & grammar);

// TODO: move the API below as member functions of osmium_grammar
void osmium_grammar_apply_impl(
        const struct osmium_grammar & grammar,
            osmium_token_data_array * cur_p);

void osmium_grammar_accept_impl(
              struct osmium_grammar & grammar,
                       osmium_token   token);

void osmium_grammar_accept_str(
              struct osmium_grammar & grammar,
                 const std::string & piece);

void osmium_grammar_accept_token(
              struct osmium_grammar & grammar,
                       osmium_token   token,
                 const std::string & piece);

// true if a token rule names the token, char rules do not match it
bool osmium_grammar_is_opaque(const osmium_grammar & grammar, osmium_token token);
