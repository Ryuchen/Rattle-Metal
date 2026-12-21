#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

static unsigned front, hidden, state, captured, restored, finished;
static unsigned convolution, checkpoint, next_state, kv_writes;

static unsigned visits, taps, submissions, conv_rows, delta_rows, ple_rows;
static int budget = 1;
static unsigned tokens[4], counted, sampled, reported;
using Trace = std::vector<std::string>;
static Trace events;
static unsigned lookup_result, proceed = 1, guesses;
using std::to_string;
extern "C" {
void rattle_ane_shared_tiles(unsigned, unsigned, unsigned);
void rattle_launch_tile(unsigned first, unsigned count) {
    events.push_back("launch " + to_string(first) + "/" + to_string(count));
}
void rattle_submit_routed() { events.push_back("routed"); }
void rattle_merge_tile(unsigned first) { events.push_back("merge " + to_string(first)); }
void rattle_complete_group() { events.push_back("complete"); }
unsigned rattle_decode_window(unsigned, unsigned, unsigned, unsigned, unsigned);
unsigned rattle_dmtp_route(unsigned, unsigned, unsigned, unsigned, unsigned);
unsigned rattle_dense_parts(unsigned, unsigned, unsigned);
unsigned rattle_decode_round(unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
unsigned rattle_cost_depth(unsigned left) { return left - 1; }
unsigned rattle_adaptive_depth() { return 3; }
unsigned rattle_available_depth(unsigned limit) { return limit; }
unsigned rattle_propose_tokens(unsigned requested, unsigned limit) {
    events.push_back("request " + to_string(requested) + "/" + to_string(limit));
    return lookup_result;
}
static unsigned block_length=3, boundary=1;
static unsigned joint;
unsigned rattle_joint_window() { return joint; }
unsigned rattle_block_rows() { return block_length; }
void rattle_target_rows(unsigned first, unsigned end) {
    if (block_length == 8) events.push_back("target " + to_string(first) + "/" + to_string(end));
}
unsigned rattle_matches_boundary(unsigned end) { assert(end == 4); return boundary; }
void rattle_retain_segment() { events.push_back("retain"); }
void rattle_head_ids() { events.push_back("head 1"); }
void rattle_head_scores() { events.push_back("head 0"); }
void rattle_adapter_ids() { events.push_back("adapter 1"); }
void rattle_adapter_scores() { events.push_back("adapter 0"); }
unsigned rattle_confirm_window() { return block_length == 8 ? 4 : 2; }
unsigned rattle_settle_rows(unsigned keep) { events.push_back("settle"); return keep - 1; }
void rattle_record_lookup(unsigned n, unsigned accepted) {
    events.push_back("lookup " + to_string(accepted) + "/" + to_string(n));
}
void rattle_observe_rows(unsigned n) { events.push_back("observe " + to_string(n)); }
void rattle_record_depth(unsigned i, unsigned hit) {
    events.push_back("depth " + to_string(i) + "/" + to_string(hit));
}
void rattle_record_acceptance(unsigned n, unsigned accepted) {
    events.push_back("accept " + to_string(accepted) + "/" + to_string(n));
}
unsigned rattle_external_active() { return !lookup_result; }
void rattle_commit_external(unsigned keep) { events.push_back("external " + to_string(keep)); }
void rattle_finish_round(unsigned n, unsigned keep, unsigned proposed) {
    assert(n == block_length - 1 && proposed == lookup_result);
    if (block_length == 8) assert(keep == (boundary ? 8u : 4u));
    else assert(keep == 2);
    events.push_back("finish");
}
unsigned rattle_deliver_row(unsigned i) { events.push_back("row " + to_string(i)); return proceed; }

void rattle_graph_slots(unsigned);
void rattle_reserve_inputs(unsigned states, unsigned inputs) { assert(states == 12 && inputs == 15); }
void rattle_bind_tokens() { events.push_back("tokens"); }
void rattle_bind_position() { events.push_back("position"); }
void rattle_bind_embedding() { events.push_back("embedding"); }
void rattle_bind_ple() { events.push_back("ple"); }
void rattle_bind_conv(unsigned i) { events.push_back("gdn " + to_string(i)); }
void rattle_bind_recurrent_state(unsigned i) { events.push_back("state " + to_string(i)); }
void rattle_bind_keys(unsigned i) { events.push_back("k " + to_string(i)); }
void rattle_bind_values(unsigned i) { events.push_back("v " + to_string(i)); }
void rattle_bind_index(unsigned i) { events.push_back("index " + to_string(i)); }
unsigned rattle_graph_fence(unsigned, unsigned, unsigned, unsigned, unsigned);
uint64_t rattle_input_slot(unsigned index) { return index == 1 ? 2 : UINT64_MAX; }
void rattle_drop_fence() { events.push_back("drop"); }
void rattle_graph_unpack(unsigned, unsigned, unsigned, unsigned, unsigned);
void rattle_publish_slot(unsigned i, unsigned out) {
    events.push_back("slot " + to_string(i) + "=" + to_string(out));
}
void rattle_publish_windows(unsigned first, unsigned end) {
    events.push_back("windows " + to_string(first) + "-" + to_string(end));
}
void rattle_publish_history(unsigned first, unsigned end) {
    events.push_back("history " + to_string(first) + "-" + to_string(end));
}
unsigned rattle_model_pass(unsigned, unsigned, unsigned, unsigned);
void rattle_bind_graph() { events.push_back("bind"); }
unsigned rattle_replay_graph() { events.push_back("replay"); return 41; }
void rattle_overlap_ple() { events.push_back("overlap"); }
unsigned rattle_run_stack() { events.push_back("stack"); return 42; }
void rattle_count_fused() { events.push_back("fused"); }
void rattle_save_graph(unsigned h) { events.push_back("save " + to_string(h)); }
void rattle_advance_offset() { events.push_back("advance"); }

unsigned rattle_router_layout(unsigned);
unsigned rattle_route_one() { return 0; }
unsigned rattle_route_tiles(unsigned parts, unsigned bits, unsigned group) {
    assert(bits == 16 && group == 0);
    return parts;
}
unsigned rattle_route_prompt(unsigned x, unsigned y, unsigned threads, unsigned experts) {
    assert(x == 32 && threads == 512 && experts == 256);
    return 100 + y;
}
void rattle_attention_dispatch(unsigned, unsigned, unsigned);
void rattle_bind_scan(unsigned bytes, unsigned stats) {
    events.push_back("scratch " + to_string(bytes) + "/" + to_string(stats));
}
void rattle_scan_grid(unsigned x, unsigned y, unsigned z, unsigned tx, unsigned ty, unsigned groups) {
    assert(tx == 32 && ty == 8);
    events.push_back("scan " + to_string(x) + "x" + to_string(y) + "x" + to_string(z) + "/" + to_string(groups));
}
void rattle_synchronize() { events.push_back("barrier"); }
void rattle_bind_finish() { events.push_back("merge"); }
void rattle_bind_direct() { events.push_back("direct"); }
void rattle_finish_grid(unsigned heads, unsigned rows, unsigned threads) {
    assert(heads == 16 && threads == 1024);
    events.push_back("finish " + to_string(rows));
}

unsigned rattle_prefill(unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
void rattle_forward_prompt(unsigned begin, unsigned end, unsigned next) {
    events.push_back("forward " + std::to_string(begin) + "-" + std::to_string(end));
    if (next != end) events.push_back("prefetch " + std::to_string(next));
}
void rattle_commit_prompt(unsigned rows) { events.push_back("commit " + std::to_string(rows)); }
void rattle_save_prompt() { events.push_back("save"); }
unsigned rattle_first_token() { events.push_back("emit"); return proceed; }
void rattle_seed_draft(unsigned end) { events.push_back("seed " + std::to_string(end)); }

unsigned rattle_proposal_window(unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
void rattle_stop_flash() { events.push_back("stop"); }
void rattle_propose_flash(unsigned count) { events.push_back("flash " + std::to_string(count)); }
unsigned rattle_lookup_prompt(unsigned limit) { events.push_back("lookup " + std::to_string(limit)); return lookup_result; }
void rattle_defer_draft() { events.push_back("defer"); }
void rattle_merge_draft() { events.push_back("merge"); }
void rattle_draft_chain(unsigned, unsigned, unsigned);
double rattle_confidence_value() { return .75; }
unsigned rattle_extend_chain(unsigned depth, double survival, double expected) {
    assert(survival == .75 && expected == 1.75);
    events.push_back("price " + std::to_string(depth));
    return 0;
}
unsigned rattle_draft_start() { return 5; }
unsigned rattle_pending_rows() { return 2; }
unsigned rattle_accepted_end() { return 7; }
void rattle_invalid_alignment() { assert(false); }
void rattle_run_mtp(unsigned count, unsigned proposed, unsigned first, unsigned end) {
    assert(first == 5 && end == 7);
    events.push_back("mtp");
    rattle_draft_chain(count, proposed, 0);
}
void rattle_publish_draft() { events.push_back("publish"); }
static unsigned draft_position;
unsigned rattle_hidden_rows() { return 2; }
void rattle_last_hidden(unsigned first, unsigned end) { assert(first == 1 && end == 2); draft_position = 0; }
unsigned rattle_chain_position() { return 7; }
void rattle_continue_draft(unsigned offset) { draft_position = offset - 7 + 1; }
void rattle_queue_draft(unsigned index, unsigned measure) {
    assert(index == draft_position);
    events.push_back(std::string(measure ? "measure " : "queue ") + std::to_string(index));
}
void rattle_evaluate_drafts() { events.push_back("evaluate"); }
unsigned rattle_read_draft(unsigned index) {
    assert(index == guesses);
    return ++guesses == 2 ? 248046 : 31;
}

unsigned rattle_sample_token(unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
static double adjusted, masses[4];
void rattle_sample_adjust(unsigned, unsigned);
void rattle_next_bias() { events.push_back("bias"); }
void rattle_next_penalty() { events.push_back("penalties"); }
double rattle_weight() { return 2; }
double rattle_score() { return adjusted; }
void rattle_store_score(double value) { adjusted = value; }
double rattle_repetition_scale() { return 2; }
double rattle_presence_cost() { return .5; }
double rattle_frequency_cost() { return .25; }
void rattle_adjust_scores() {
    adjusted = -4;
    rattle_sample_adjust(1, 1);
    assert(adjusted == -5);
}
unsigned rattle_constrained_token() { return 5; }
unsigned rattle_maximum() { return 3; }
void rattle_rank_candidates(unsigned count) { assert(count == 4); }
double rattle_ranked_score(unsigned i) { return 7.0 - double(i); }
double rattle_round_score(double value) { return float(value); }
double rattle_temperature_scale() { return 1; }
double rattle_exponential(double value) { return std::exp(value); }
double rattle_probability(unsigned i) { return masses[i]; }
void rattle_store_probability(unsigned i, double value) { masses[i] = value; }
double rattle_minimum_mass() { return .1; }
double rattle_nucleus() { return .8; }
double rattle_next_word() { events.push_back("draw"); return 3865470566.; }
double rattle_cumulative(unsigned index) {
    assert(index == 0 && masses[0] == 1. / (1. + std::exp(-1.)));
    return masses[index];
}
unsigned rattle_candidate(unsigned index) { return index + 11; }
unsigned rattle_report_token(unsigned token) { reported = token; return token; }

unsigned rattle_confirm_token(unsigned, unsigned, unsigned);
void rattle_clear_budget() { budget = -1; }
void rattle_consume_budget() { --budget; }
void rattle_count_token(unsigned id) { assert(id == tokens[counted]); ++counted; }
unsigned rattle_generation_window(unsigned, unsigned);
void rattle_evaluate_scores() { assert(sampled == 0); }
unsigned rattle_exhausted() { return budget == 0; }
unsigned rattle_score_count() { return 32; }
void rattle_sample_row(unsigned first, unsigned width) {
    assert(width == 8 && first == sampled * width);
    tokens[sampled] = 5 + sampled;
    ++sampled;
}
void rattle_replace_token(unsigned row, unsigned id) { tokens[row] = id; }
unsigned rattle_confirm_row(unsigned row) { return rattle_confirm_token(tokens[row], budget > 0, 1); }
unsigned rattle_matches_draft(unsigned consumed, unsigned drawn) { return consumed == 1 && drawn == 5; }

unsigned rattle_graph_slot(unsigned, unsigned);
unsigned rattle_last_use(unsigned slot) {
    constexpr unsigned last[] = {2, 4, 0, 0};
    return last[slot];
}
static constexpr unsigned sizes[] = {8, 6, 2, 16};
uint64_t rattle_required_bytes() { return 5; }
uint64_t rattle_block_bytes(unsigned slot) { return sizes[slot]; }

unsigned rattle_partitions(unsigned);
unsigned rattle_verification_depth(unsigned, unsigned);
unsigned rattle_graph_action(unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
static unsigned capacity = 4096;
unsigned rattle_has_keys(unsigned i) { assert(i == 3); return 1; }
unsigned rattle_cache_extent(unsigned i, unsigned axis) { assert(i == 3 && axis == 2); return capacity; }
unsigned rattle_layer_ready(unsigned layer, unsigned slot) { assert(layer == 0 && slot == 3); return 1; }
void rattle_select_plan(unsigned slot) { assert(slot == 3); }
unsigned rattle_graph_ready() { return 1; }
unsigned rattle_graph_capacity() { return 4096; }
unsigned rattle_graph_parts() { return 128; }
unsigned rattle_graph_sparse() { return 0; }
unsigned rattle_eager() { return 0; }
unsigned rattle_reuse() { return 1; }
unsigned rattle_capture(unsigned size, unsigned parts, unsigned sparse) {
    assert(size == capacity);
    return parts + sparse;
}

unsigned rattle_draft(unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
unsigned rattle_draft_input(unsigned prompt) { return 1 + prompt; }
unsigned rattle_draft_mixer(unsigned h, unsigned mlp, unsigned planned) {
    return h + 10 * mlp + 100 * planned;
}
unsigned rattle_projected_attention(unsigned mixed) {
    assert(mixed == 101 || mixed == 102);
    return 1;
}
unsigned rattle_prompt_residual(unsigned h, unsigned mixed) {
    assert(mixed == h);
    return h + 10;
}
unsigned rattle_fused_draft(unsigned h, unsigned mixed) {
    assert(mixed == h + 110);
    return h + 20;
}
unsigned rattle_draft_moe(unsigned mixed, unsigned shared) {
    assert(mixed == 21 || mixed == 22 || (mixed == 112 && shared));
    return shared ? 30 : 40;
}
unsigned rattle_draft_residual(unsigned h, unsigned branch, unsigned mixed) {
    assert(mixed == h + (branch == 1 ? 100 : 110));
    return h + branch;
}
unsigned rattle_draft_write(unsigned h, unsigned branch, unsigned mixed) {
    assert(mixed == h + 10);
    return h + branch;
}

unsigned rattle_layout(unsigned);
unsigned rattle_mix_layout(unsigned, unsigned);
unsigned rattle_gemm_layout(unsigned, unsigned, unsigned, unsigned);

unsigned rattle_mix_schedule(unsigned width, unsigned groups, unsigned threads,
                             unsigned outputs, unsigned up_groups, unsigned up_threads) {
    assert(threads == 256 && outputs == 128 && up_groups == 64 && up_threads == 320);
    return width * 1000 + groups;
}
unsigned rattle_gemm_schedule(unsigned tile, unsigned columns, unsigned rows, unsigned threads) {
    assert((tile == 32 && threads == 128) || (tile == 64 && threads == 256));
    return tile * 10000 + columns * 100 + rows;
}

unsigned rattle_stack(unsigned, unsigned, unsigned, unsigned, unsigned);
void rattle_restore(unsigned, unsigned, unsigned, unsigned);
unsigned rattle_gdn_layout(unsigned input, unsigned qkv, unsigned z, unsigned gates, unsigned ple) {
    assert(input == 2048 && qkv == 8192 && z == 4096 && gates == 32);
    return 1 + 2 * ple;
}
void rattle_attention_weight(unsigned i, unsigned input, unsigned output) {
    constexpr unsigned dims[][2] = {{2048,8192},{2048,512},{2048,512},{2048,640},{4096,2048}};
    assert(i < 5 && input == dims[i][0] && output == dims[i][1]);
}
unsigned rattle_attention_layout(unsigned flash) { return 4 * flash; }
unsigned rattle_has_ple(unsigned i) { return (rattle_layout(i) >> 1) & 1; }
unsigned rattle_is_attention(unsigned i) { return !(rattle_layout(i) & 1); }
unsigned rattle_flash_tap(unsigned i) { return rattle_layout(i) >> 2; }
unsigned rattle_inject_ple(unsigned i, unsigned h) {
    assert(i == 1 && h == 1);
    return h + 100;
}
unsigned rattle_run_layer(unsigned i, unsigned h) {
    assert(i == visits++ && h == (i == 0 ? 0 : 100 + i));
    assert(rattle_is_attention(i) == (i % 4 == 3));
    return h + 1;
}
void rattle_capture_hidden(unsigned h) { assert(h == 120 + 4 * taps++); }
void rattle_submit(unsigned h) { assert(h == 104 + 4 * submissions++); }
void rattle_restore_ple(unsigned window, unsigned first, unsigned count) {
    assert(window == 2 && first == 2 && count == 9);
    ++ple_rows;
}
void rattle_restore_conv(unsigned i, unsigned previous, unsigned rows, unsigned keep) {
    assert(i == conv_rows + conv_rows / 3 && keep == 2);
    assert(previous == 2 * conv_rows + (conv_rows != 0) && rows == previous + 1);
    ++conv_rows;
}
void rattle_restore_delta(unsigned i, unsigned layer, unsigned index) {
    assert(layer == delta_rows && i == layer + layer / 3 && index == 1);
    ++delta_rows;
}

unsigned rattle_layer(unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
unsigned rattle_gdn(unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
unsigned rattle_attention(unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);

unsigned rattle_cached_conv() { return 3; }
unsigned rattle_cached_state() { return 4; }
unsigned rattle_empty_conv(unsigned rows, unsigned width) { assert(rows == 3 && width == 8192); return 3; }
unsigned rattle_empty_state(unsigned batch, unsigned heads, unsigned width) {
    assert(batch == 1 && heads == 32 && width == 128);
    return 4;
}
unsigned rattle_select_parts(unsigned parts, unsigned q, unsigned k, unsigned v, unsigned decay, unsigned beta) {
    assert(q == 0 && k == 1 && v == 2 && decay == 4 && beta == 5);
    return parts;
}
unsigned rattle_project_inputs(unsigned x) { return x + 1; }
unsigned rattle_projected_input(unsigned inputs, unsigned slot) { return inputs + slot; }
void rattle_checkpoint_inputs(unsigned previous, unsigned inputs) {
    assert(previous == 3 && inputs == 2);
    checkpoint = 2;
}
void rattle_append_window(unsigned previous, unsigned inputs) {
    assert(previous == 3 && inputs == 2);
    checkpoint = 1;
}
unsigned rattle_recurrent_step(unsigned inputs, unsigned previous, unsigned st, unsigned a, unsigned b, unsigned z) {
    assert(a == 4 && b == 5 && z == 3);
    assert(inputs == 2 && previous == 3 && st == 4);
    return 10;
}
void rattle_remember_delta(unsigned st, unsigned result, unsigned key, unsigned decay, unsigned factors) {
    assert(st == 4 && result == 10 && key == 3 && decay == 5 && factors == 4);
}
unsigned rattle_convolution(unsigned inputs, unsigned previous, unsigned a, unsigned b) {
    assert(a == 4 && b == 5);
    return inputs + previous;
}
unsigned rattle_prompt_delta(unsigned parts, unsigned st) { return parts + st; }
unsigned rattle_delta_update(unsigned parts, unsigned st, unsigned save) { assert(save); return parts * st; }
void rattle_save_conv(unsigned result, unsigned slot) { convolution = 10 * result + slot; }
void rattle_save_state(unsigned result, unsigned slot) { assert(slot == 1); next_state = result; }
unsigned rattle_norm_gate(unsigned result, unsigned z, unsigned slot) { assert(z == 3 && slot == 0); return result * 2; }
unsigned rattle_planned_output() { return 1; }
unsigned rattle_step_value(unsigned result, unsigned slot) { assert(slot == 2); return result; }
unsigned rattle_output_step(unsigned result, unsigned slot) { assert(slot == 2); return result + 1; }
unsigned rattle_output_prompt(unsigned result) { return result + 2; }

unsigned rattle_rotary_query(unsigned q) { return q + 30; }
unsigned rattle_rotary_key(unsigned k) { return k + 40; }
unsigned rattle_value_heads(unsigned v, unsigned heads, unsigned width) { assert(heads == 2 && width == 256); return v + 30; }
unsigned rattle_pack_kv(unsigned x) { return x; }
unsigned rattle_append_keys(unsigned k, unsigned axis) { assert(axis == 2); ++kv_writes; return k + 100; }
unsigned rattle_append_values(unsigned v, unsigned axis) { assert(axis == 2); ++kv_writes; return v + 100; }
unsigned rattle_select_mask(unsigned index, unsigned keys) { assert(keys == 142); return index; }
unsigned rattle_small(unsigned q, unsigned k, unsigned v, unsigned mask) {
    assert(q == 31 && k == 142 && v == 133 && mask == 1);
    return 10;
}
unsigned rattle_full(unsigned q, unsigned fresh, unsigned value) {
    assert(q == 31 && fresh == 42 && value == 3);
    return 20;
}
unsigned rattle_indexed(unsigned mask) { return mask == 1; }
unsigned rattle_sparse(unsigned q, unsigned k, unsigned v, unsigned mask) {
    assert(q == 31 && k == 142 && v == 133 && mask == 1);
    return 30;
}
unsigned rattle_has_mask(unsigned mask) { return mask != 0; }
unsigned rattle_key_size(unsigned k, unsigned axis) { assert(axis == 2); return k; }
unsigned rattle_split_heads(unsigned q, unsigned k, unsigned v) {
    assert(q == 31 && k == 142 && v == 133);
    return 40;
}
unsigned rattle_prompt_heads(unsigned q, unsigned k, unsigned v, unsigned mask) {
    assert(q == 31 && k == 142 && mask == 0);
    return v;
}
unsigned rattle_gate_heads(unsigned query, unsigned y) { return query + y; }

unsigned rattle_mix_attention(unsigned h) { return h + 1; }
unsigned rattle_run_gdn(unsigned x) { return x * 2; }
unsigned rattle_run_attention(unsigned h, unsigned x) { return h + x; }
unsigned rattle_capture_heads(unsigned h) { assert(h == 1); return h + 7; }
unsigned rattle_replay_heads(unsigned h) { assert(h == 3); return h + 7; }
void rattle_bind_attention(unsigned x, unsigned scale, unsigned q, unsigned k, unsigned v, unsigned index) {
    assert(scale == 0 && q == 1 && k == 2 && v == 3 && index == 4);
    front = x;
}
void rattle_bind_hidden(unsigned x) { hidden = x; }
void rattle_bind_state() { ++state; }
unsigned rattle_replay_body() { return hidden + front + state; }
void rattle_restore_state(unsigned output) { restored = output; }
unsigned rattle_hidden_output(unsigned output, unsigned slot) { assert(slot == 0); return output + 20; }
unsigned rattle_project_output(unsigned slot) { assert(slot == 1); return front * 3; }
unsigned rattle_mixed_scale(unsigned x) { return x + 2; }
unsigned rattle_bound_scale(unsigned slot) { assert(slot == 0); return front + 1; }
unsigned rattle_residual(unsigned h, unsigned branch, unsigned scale) { return h + branch * scale; }
unsigned rattle_mix_mlp(unsigned h) { return h + 4; }
unsigned rattle_expert_branch(unsigned x) { return x - 1; }
unsigned rattle_write_output(unsigned h, unsigned branch, unsigned scale) { return rattle_residual(h, branch, scale); }
unsigned rattle_fused_output(unsigned h, unsigned x) { return rattle_residual(h, x - 1, rattle_mixed_scale(x)); }
void rattle_capture_body(unsigned h, unsigned linear) { captured = h + linear; }
void rattle_finish() { ++finished; }
}

int main() {
    rattle_ane_shared_tiles(1027, 512, 2);
    assert(events == Trace({"launch 0/512", "routed", "merge 0", "launch 512/512",
                            "merge 512", "complete", "launch 1024/3", "merge 1024"}));
    events.clear();
    assert(rattle_decode_window(64, 64, 8, 1, 8) == 1);
    assert(rattle_decode_window(64, 64, 9, 1, 8) == 0);
    assert(rattle_decode_window(63, 64, 1, 0, 4) == 0);
    assert(rattle_decode_window(64, 64, 1, 0, 4) == 1);
    assert(rattle_decode_window(64, 64, 4, 0, 4) == 0);
    assert(rattle_decode_window(64, 64, 4, 1, 4) == 1);
    assert(rattle_decode_window(64, 64, 5, 1, 4) == 0);
    assert(rattle_dense_parts(32, 32, 64) == 1);
    assert(rattle_dense_parts(32, 32, 144) == 16);
    assert(rattle_dense_parts(32, 32, 2048) == 32);
    proceed = 0;
    assert(rattle_decode_round(3, 4, 0, 1, 1, 0) == 0);
    assert(events == Trace({"request 3/2", "adapter 0", "settle", "observe 2", "accept 1/2",
                            "external 2", "finish", "row 0"}));
    events.clear();
    proceed = 1;
    lookup_result = 2;
    assert(rattle_decode_round(5, 2, 1, 1, 0, 1) == 1);
    assert(events == Trace({"request 4/2", "head 1", "settle", "lookup 1/2", "accept 1/2",
                            "finish", "row 0", "row 1"}));
    lookup_result = 0;
    events.clear();
    block_length = 8;
    assert(rattle_decode_round(8, 7, 0, 0, 0, 1) == 1);
    assert(events == Trace({"request 7/7", "target 0/4", "head 1", "settle", "external 4", "retain",
                            "target 4/8", "head 1", "settle", "observe 7", "accept 7/7", "external 4",
                            "finish", "row 0", "row 1", "row 2", "row 3", "row 4", "row 5", "row 6", "row 7"}));
    events.clear();
    boundary = 0;
    assert(rattle_decode_round(8, 7, 0, 0, 0, 1) == 1);
    assert(events == Trace({"request 7/7", "target 0/4", "head 1", "settle", "observe 7", "accept 3/7",
                            "external 4", "finish", "row 0", "row 1", "row 2", "row 3"}));
    events.clear();
    assert(rattle_dmtp_route(0, 1, 7, 0, 0) == 0);
    assert(rattle_dmtp_route(1, 1, 7, 12000, 0) == 1);
    assert(rattle_dmtp_route(2, 1, 7, 12000, 14000) == 0);
    assert(rattle_dmtp_route(3, 1, 7, 12000, 10000) == 1);
    assert(rattle_dmtp_route(4, 1, 2, 12000, 10000) == 0);
    assert(rattle_dmtp_route(4, 0, 2, 12000, 14000) == 1);
    joint = 1;
    assert(rattle_decode_round(8, 7, 0, 0, 0, 1) == 1);
    assert(events == Trace({"request 7/7", "target 0/8", "head 1", "settle", "observe 7", "accept 3/7",
                            "external 4", "finish", "row 0", "row 1", "row 2", "row 3"}));
    events.clear();
    rattle_graph_slots(5);
    assert(events == Trace({"tokens", "position", "embedding", "ple", "gdn 0", "state 0", "gdn 1", "state 1", "gdn 2", "state 2",
                            "k 3", "v 3", "index 3", "gdn 4", "state 4"}));
    events.clear();
    assert(rattle_graph_fence(2, 5, 3, 2, 1) == 8);
    assert(rattle_graph_fence(2, 5, 3, 2, 0) == 5);
    assert(events.empty());
    assert(rattle_graph_fence(2, 5, 3, 1, 0) == 2);
    assert(events == Trace({"drop"}));
    events.clear();
    rattle_graph_unpack(2, 1, 3, 4, 12);
    assert(events == Trace({"slot 0=1", "slot 1=2", "windows 3-6", "history 6-9", "history 9-12"}));
    events.clear();
    assert(rattle_model_pass(4, 1, 0, 0) == 42);
    assert(events == Trace({"bind", "stack", "fused", "save 42", "advance"}));
    events.clear();
    assert(rattle_model_pass(4, 1, 1, 0) == 41);
    assert(events == Trace({"bind", "replay", "advance"}));
    events.clear();
    assert(rattle_model_pass(32, 0, 0, 0) == 42);
    assert(events == Trace({"overlap", "stack", "advance"}));
    events.clear();
    assert(rattle_model_pass(32, 0, 0, 1) == 42);
    assert(events == Trace({"stack", "advance"}));
    events.clear();
    assert(rattle_router_layout(1) == 0 && rattle_router_layout(32) == 104);
    assert(rattle_router_layout(33) == 8 && rattle_router_layout(97) == 4);
    assert(rattle_router_layout(161) == 2 && rattle_router_layout(2049) == 1);
    rattle_attention_dispatch(1, 0, 0);
    assert(events == Trace({"direct", "finish 1"}));
    events.clear();
    rattle_attention_dispatch(4, 8, 1);
    assert(events == Trace({"scratch 266240/262144", "scan 8x4x2/1", "barrier", "merge", "finish 4", "barrier"}));
    events.clear();
    rattle_attention_dispatch(2, 16, 0);
    assert(events == Trace({"scratch 266240/262144", "scan 2x1x16/2", "barrier", "merge", "finish 2", "barrier"}));
    events.clear();
    assert(rattle_prefill(2050, 1024, 1024, 1, 1, 0) == 1);
    assert(events == Trace({"seed 1024", "forward 1024-2048", "prefetch 2049", "save", "seed 2048", "forward 2048-2049",
                            "seed 2049", "forward 2049-2050", "save", "emit", "seed 2050"}));
    events.clear();
    assert(rattle_prefill(5, 4, 0, 0, 0, 1) == 1);
    assert(events == Trace({"forward 0-4", "commit 4", "forward 4-5", "commit 1", "emit"}));
    events.clear();
    proceed = 0;
    assert(rattle_prefill(2050, 1024, 2050, 1, 1, 0) == 0);
    assert(events == Trace({"emit"}));
    events.clear();
    assert(rattle_proposal_window(3, 0, 3, 1, 0, 0, 0, 0) == 0);
    assert(rattle_proposal_window(3, 3, 3, 1, 0, 0, 0, 1) == 0);
    assert(events == Trace({"lookup 3", "defer", "lookup 3", "merge", "mtp", "publish", "queue 0", "queue 1", "queue 2", "evaluate"}) && guesses == 2);
    events.clear();
    lookup_result = 2;
    assert(rattle_proposal_window(3, 0, 3, 1, 0, 1, 0, 1) == 2);
    assert(events == Trace({"lookup 3", "merge", "mtp", "publish"}) && guesses == 2);
    events.clear();
    assert(rattle_proposal_window(3, 1, 3, 0, 0, 0, 0, 0) == 2);
    assert(events == Trace({"lookup 3", "mtp", "publish"}) && guesses == 2);
    events.clear();
    assert(rattle_proposal_window(3, 3, 1, 0, 1, 0, 0, 0) == 0);
    assert(rattle_proposal_window(3, 0, 2, 1, 1, 1, 0, 0) == 0);
    assert(events == Trace({"flash 1", "stop"}));
    events.clear();
    guesses = 0;
    rattle_draft_chain(3, 0, 1);
    assert(events == Trace({"measure 0", "price 1", "evaluate"}) && guesses == 1);
    puts("PASS ARM64 cached prefill, early stop, lookup, MTP and external drafts");

    events.clear();
    assert(rattle_sample_token(8, 4, 1, 1, 1, 0) == 248069 && reported == 248069);
    assert(events == Trace({"bias", "penalties"}));
    assert(rattle_sample_token(8, 4, 0, 1, 1, 0) == 5 && reported == 5);
    assert(rattle_sample_token(8, 4, 0, 0, 1, 0) == 3 && reported == 3);
    assert(rattle_sample_token(8, 4, 0, 0, 0, 1) == 12 && reported == 12);
    assert(rattle_generation_window(4, 1) == 2);
    assert(counted == 2 && sampled == 2 && tokens[1] == 248069 && budget == -1);
    events.clear();
    assert(rattle_graph_slot(4, 0) == 4 && rattle_graph_slot(4, 2) == 3);
    assert(rattle_graph_slot(4, 3) == 0 && rattle_graph_slot(4, 5) == 1);
    puts("PASS ARM64 sampling, generation window and graph slot lifetimes");

    assert(rattle_draft(4, 12, 16, 0, 0, 0) == 23);
    assert(rattle_draft(1, 16, 16, 0, 0, 0) == 22);
    assert(rattle_draft(1, 16, 16, 0, 0, 1) == 32);
    assert(rattle_draft(3, 12, 16, 0, 0, 0) == 52);
    assert(rattle_draft(5, 16, 16, 0, 0, 1) == 41);
    assert(rattle_draft(1, 16, 16, 1, 0, 0) == 51);
    assert(rattle_draft(1, 16, 16, 0, 1, 0) == 51);
    assert(rattle_graph_action(1, 0, 0, 0, 4, 2051) == 1);
    assert(rattle_graph_action(1, 0, 0, 0, 4, 2052) == 129);
    assert(rattle_graph_action(1, 0, 0, 0, 4, 1024) == 64);
    capacity = 4224;
    assert(rattle_graph_action(1, 0, 0, 0, 4, 2051) == 128);
    capacity = 4096;
    assert(rattle_graph_action(1, 0, 0, 0, 4, 4097) == 0);
    capacity = 4095;
    assert(rattle_graph_action(1, 0, 0, 0, 4, 2051) == 0);
    capacity = 4096;
    assert(rattle_graph_action(1, 1, 0, 0, 4, 2051) == 0);
    assert(rattle_partitions(1023) == 0 && rattle_partitions(1024) == 64);
    assert(rattle_partitions(8193) == 256 && rattle_partitions(32769) == 512);
    assert(rattle_partitions(65537) == 1024);
    assert(rattle_verification_depth(1023, 3) == 0);
    assert(rattle_verification_depth(8190, 3) == 1);
    assert(rattle_verification_depth(65536, 3) == 3);
    puts("PASS ARM64 MTP draft, graph reuse and verification partitions");
    assert(rattle_mix_layout(1, 0) == 2064);
    assert(rattle_mix_layout(1, 1) == 2068);
    assert(rattle_mix_layout(2, 0) == 4032);
    assert(rattle_mix_layout(4, 1) == 4036);
    assert(rattle_gemm_layout(65, 129, 3, 0) == 640302);
    assert(rattle_gemm_layout(65, 129, 16, 0) == 320503);
    assert(rattle_gemm_layout(65, 32, 8, 0) == 320103);
    assert(rattle_gemm_layout(65, 33, 8, 0) == 640102);
    assert(rattle_gemm_layout(7, 128, 3, 1) == 320407);
    puts("PASS ARM64 HC and GEMM dispatch layouts");
    assert(rattle_stack(0, 40, 128, 0, 1) == 140);
    assert(visits == 40 && submissions == 10 && taps == 5);
    visits = 0;
    assert(rattle_stack(0, 40, 4, 1, 0) == 140);
    assert(visits == 40 && submissions == 10 && taps == 5);
    rattle_restore(40, 2, 2, 1);
    assert(conv_rows == 30 && delta_rows == 30 && ple_rows == 1);
    puts("PASS ARM64 Qwen4 stack, DFlash taps and 30 GDN checkpoint restores");

    assert(rattle_layer(2, 1, 0, 0, 0, 0, 0) == 1362);
    assert(finished == 1 && !captured && !state);
    assert(rattle_layer(2, 0, 0, 0, 0, 0, 0) == 93);
    assert(rattle_layer(2, 1, 1, 0, 0, 0, 1) == 1362);
    assert(captured == 1363 && finished == 2 && state == 1);
    assert(rattle_layer(5, 1, 1, 0, 1, 0, 1) == 27);
    assert(restored == 7 && state == 2 && finished == 2);
    assert(rattle_layer(1, 0, 1, 1, 0, 0, 1) == 49277);
    assert(front == 8 && hidden == 1 && captured == 49277);
    assert(rattle_layer(3, 0, 1, 1, 1, 1, 1) == 35);
    assert(front == 10 && hidden == 3 && restored == 7);
    assert(rattle_layer(4, 0, 1, 0, 1, 0, 0) == 41);
    assert(hidden == 9 && state == 2);
    assert(rattle_gdn(1, 0, 0, 0, 1, 0, 32) == 20);
    assert(convolution == 53 && next_state == 9 && !checkpoint);
    assert(rattle_gdn(1, 1, 1, 0, 0, 1, 4) == 42);
    assert(convolution == 53 && next_state == 20 && checkpoint == 1);
    assert(rattle_gdn(1, 1, 1, 1, 0, 1, 4) == 11);
    assert(convolution == 100 && next_state == 10 && checkpoint == 2);

    assert(rattle_attention(1, 2, 3, 1, 4, 2048, 1, 0) == 11);
    assert(rattle_attention(1, 2, 3, 0, 2048, 0, 0, 0) == 21);
    assert(rattle_attention(1, 2, 3, 1, 2048, 2048, 0, 0) == 31);
    assert(rattle_attention(1, 2, 3, 0, 8, 128, 0, 0) == 41);
    assert(rattle_attention(1, 2, 3, 0, 8, 128, 1, 0) == 134);
    assert(rattle_attention(1, 2, 3, 0, 9, 0, 0, 0) == 4);
    assert(rattle_attention(1, 2, 3, 0, 9, 0, 1, 0) == 134);
    assert(kv_writes == 14);
    puts("PASS packed MIR to ARM64 GDN, attention, layer capture and replay");
}
