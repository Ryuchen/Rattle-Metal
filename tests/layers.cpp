#include <cassert>
#include <cstdio>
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
unsigned rattle_decode_window(unsigned, unsigned, unsigned, unsigned);
unsigned rattle_dense_parts(unsigned, unsigned, unsigned);
unsigned rattle_decode_round(unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
unsigned rattle_cost_depth(unsigned left) { return left - 1; }
unsigned rattle_adaptive_depth() { return 3; }
unsigned rattle_available_depth(unsigned limit) { return limit; }
unsigned rattle_propose_tokens(unsigned requested, unsigned limit) {
    events.push_back("request " + to_string(requested) + "/" + to_string(limit));
    return lookup_result;
}
unsigned rattle_target_rows() { return 3; }
void rattle_project_head(unsigned greedy) { events.push_back("head " + to_string(greedy)); }
void rattle_project_adapter(unsigned greedy) { events.push_back("adapter " + to_string(greedy)); }
unsigned rattle_confirm_window() { return 2; }
unsigned rattle_settle_rows(unsigned keep) { events.push_back("settle"); return keep - 1; }
void rattle_record_lookup(unsigned n, unsigned accepted) {
    events.push_back("lookup " + to_string(accepted) + "/" + to_string(n));
}
void rattle_observe_rows(unsigned n) { events.push_back("observe " + to_string(n)); }
void rattle_record_acceptance(unsigned n, unsigned accepted) {
    events.push_back("accept " + to_string(accepted) + "/" + to_string(n));
}
unsigned rattle_external_active() { return !lookup_result; }
void rattle_commit_external(unsigned keep) { events.push_back("external " + to_string(keep)); }
void rattle_finish_round(unsigned n, unsigned keep, unsigned proposed) {
    assert(n == 2 && keep == 2 && proposed == lookup_result);
    events.push_back("finish");
}
unsigned rattle_deliver_row(unsigned i) { events.push_back("row " + to_string(i)); return proceed; }

void rattle_graph_slots(unsigned);
void rattle_bind_ple() { events.push_back("ple"); }
void rattle_bind_recurrent(unsigned i) { events.push_back("gdn " + to_string(i)); }
void rattle_bind_kv(unsigned i) { events.push_back("kv " + to_string(i)); }
unsigned rattle_graph_fence(unsigned, unsigned, unsigned, unsigned, unsigned);
unsigned rattle_depends_on(unsigned index, unsigned first, unsigned end) {
    assert(first == 2 && end == 5);
    return index == 1;
}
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
unsigned rattle_model_pass(unsigned, unsigned, unsigned);
void rattle_bind_graph() { events.push_back("bind"); }
unsigned rattle_replay_graph() { events.push_back("replay"); return 41; }
void rattle_overlap_ple() { events.push_back("overlap"); }
unsigned rattle_run_stack() { events.push_back("stack"); return 42; }
void rattle_count_fused() { events.push_back("fused"); }
void rattle_save_graph(unsigned h) { events.push_back("save " + to_string(h)); }
void rattle_advance_offset() { events.push_back("advance"); }

unsigned rattle_router_layout(unsigned);
unsigned rattle_route_one() { return 0; }
unsigned rattle_route_tiles(unsigned parts) { return parts; }
unsigned rattle_route_prompt(unsigned x, unsigned y, unsigned threads) {
    assert(x == 32 && threads == 512);
    return 100 + y;
}
void rattle_attention_dispatch(unsigned, unsigned, unsigned);
void rattle_bind_scan(unsigned bytes, unsigned stats) {
    events.push_back("scratch " + to_string(bytes) + "/" + to_string(stats));
}
void rattle_scan_grid(unsigned x, unsigned y, unsigned z, unsigned groups) {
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
void rattle_forward_prompt(unsigned begin, unsigned end) {
    events.push_back("forward " + std::to_string(begin) + "-" + std::to_string(end));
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
void rattle_draft_chain(unsigned, unsigned);
void rattle_run_mtp(unsigned count, unsigned proposed) {
    events.push_back("mtp");
    rattle_draft_chain(count, proposed);
}
void rattle_publish_draft() { events.push_back("publish"); }
void rattle_queue_draft(unsigned index) { events.push_back("queue " + std::to_string(index)); }
void rattle_evaluate_drafts() { events.push_back("evaluate"); }
unsigned rattle_read_draft(unsigned index) {
    assert(index == guesses);
    return ++guesses == 2 ? 248046 : 31;
}

unsigned rattle_sample_token(unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
void rattle_apply_bias() { events.push_back("bias"); }
void rattle_apply_penalties() { events.push_back("penalties"); }
unsigned rattle_constrained_token() { return 5; }
unsigned rattle_maximum() { return 3; }
void rattle_rank_candidates(unsigned count) { assert(count == 4); }
unsigned rattle_below_min(unsigned index) { return index >= 3; }
void rattle_begin_cutoff(unsigned count) { assert(count == 3); }
unsigned rattle_subtract_mass(unsigned index) { return index == 0; }
void rattle_normalize(unsigned count) { assert(count == 2); }
void rattle_draw_uniform() { events.push_back("draw"); }
unsigned rattle_before_cut(unsigned index) { assert(index == 0); return 0; }
unsigned rattle_candidate(unsigned index) { return index + 11; }
unsigned rattle_report_token(unsigned token) { reported = token; return token; }

unsigned rattle_confirm_token(unsigned, unsigned, unsigned);
void rattle_clear_budget() { budget = -1; }
void rattle_consume_budget() { --budget; }
void rattle_count_token(unsigned id) { assert(id == tokens[counted]); ++counted; }
unsigned rattle_generation_window(unsigned, unsigned);
unsigned rattle_exhausted() { return budget == 0; }
void rattle_sample_row(unsigned row) { tokens[row] = 5 + row; ++sampled; }
void rattle_replace_token(unsigned row, unsigned id) { tokens[row] = id; }
unsigned rattle_confirm_row(unsigned row) { return rattle_confirm_token(tokens[row], budget > 0, 1); }
unsigned rattle_matches_draft(unsigned consumed, unsigned drawn) { return consumed == 1 && drawn == 5; }

unsigned rattle_graph_slot(unsigned, unsigned);
unsigned rattle_last_use(unsigned slot) {
    constexpr unsigned last[] = {2, 4, 0, 0};
    return last[slot];
}
static constexpr unsigned sizes[] = {8, 6, 2, 16};
unsigned rattle_fits(unsigned slot) { return sizes[slot] >= 5; }
unsigned rattle_smaller(unsigned slot, unsigned best) { return sizes[slot] < sizes[best]; }

unsigned rattle_partitions(unsigned);
unsigned rattle_verification_depth(unsigned, unsigned);
unsigned rattle_graph_action(unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
unsigned rattle_layer_ready() { return 1; }
unsigned rattle_graph_ready() { return 1; }
unsigned rattle_graph_capacity() { return 4096; }
unsigned rattle_graph_parts() { return 128; }
unsigned rattle_graph_sparse() { return 0; }
unsigned rattle_eager() { return 0; }
unsigned rattle_reuse() { return 1; }
unsigned rattle_capture(unsigned parts, unsigned sparse) { return parts + sparse; }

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
unsigned rattle_attention_layout(unsigned input, unsigned q, unsigned kv, unsigned index,
                                 unsigned output, unsigned flash) {
    assert(input == 2048 && q == 8192 && kv == 512 && index == 640 && output == 4096);
    return 4 * flash;
}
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

unsigned rattle_layer(unsigned, unsigned, unsigned, unsigned, unsigned);
unsigned rattle_gdn(unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
unsigned rattle_attention(unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);

unsigned rattle_project_inputs(unsigned x) { return x + 1; }
void rattle_remember(unsigned previous, unsigned inputs, unsigned decode) {
    assert(previous == 3 && inputs == 2);
    checkpoint = 1 + decode;
}
unsigned rattle_recurrent_step(unsigned inputs, unsigned previous, unsigned st) {
    assert(inputs == 2 && previous == 3 && st == 4);
    return 10;
}
unsigned rattle_convolution(unsigned inputs, unsigned previous) { return inputs + previous; }
unsigned rattle_prompt_delta(unsigned parts, unsigned st) { return parts + st; }
unsigned rattle_delta_update(unsigned parts, unsigned st) { return parts * st; }
void rattle_save_conv(unsigned result, unsigned slot) { convolution = 10 * result + slot; }
void rattle_save_state(unsigned result) { next_state = result; }
unsigned rattle_norm_gate(unsigned result, unsigned inputs) { return result * inputs; }
unsigned rattle_output_step(unsigned result) { return result + 1; }
unsigned rattle_output_prompt(unsigned result) { return result + 2; }

unsigned rattle_rotary_query(unsigned q) { return q + 30; }
unsigned rattle_rotary_key(unsigned k) { return k + 40; }
unsigned rattle_value_heads(unsigned v) { return v + 30; }
unsigned rattle_append_keys(unsigned k) { ++kv_writes; return k + 100; }
unsigned rattle_append_values(unsigned v) { ++kv_writes; return v + 100; }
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
unsigned rattle_can_split(unsigned mask, unsigned k) { return !mask && k >= 128; }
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
unsigned rattle_project_heads(unsigned h) { return h + 7; }
void rattle_bind_attention(unsigned x) { front = x; }
void rattle_bind_hidden(unsigned x) { hidden = x; }
void rattle_bind_state() { ++state; }
unsigned rattle_replay_body() { return hidden + front + state; }
void rattle_restore_state(unsigned output) { restored = output; }
unsigned rattle_hidden_output(unsigned output) { return output + 20; }
unsigned rattle_project_output() { return front * 3; }
unsigned rattle_mixed_scale(unsigned x) { return x + 2; }
unsigned rattle_bound_scale() { return front + 1; }
unsigned rattle_residual(unsigned h, unsigned branch, unsigned scale) { return h + branch * scale; }
unsigned rattle_mix_mlp(unsigned h) { return h + 4; }
unsigned rattle_expert_output(unsigned h, unsigned x) { return rattle_residual(h, x - 1, rattle_mixed_scale(x)); }
void rattle_capture_body(unsigned h, unsigned linear) { captured = h + linear; }
void rattle_finish() { ++finished; }
}

int main() {
    assert(rattle_decode_window(63, 64, 1, 0) == 0);
    assert(rattle_decode_window(64, 64, 1, 0) == 1);
    assert(rattle_decode_window(64, 64, 4, 0) == 0);
    assert(rattle_decode_window(64, 64, 4, 1) == 1);
    assert(rattle_decode_window(64, 64, 5, 1) == 0);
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
    rattle_graph_slots(5);
    assert(events == Trace({"ple", "gdn 0", "gdn 1", "gdn 2", "kv 3", "gdn 4"}));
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
    assert(rattle_model_pass(4, 1, 0) == 42);
    assert(events == Trace({"bind", "stack", "fused", "save 42", "advance"}));
    events.clear();
    assert(rattle_model_pass(4, 1, 1) == 41);
    assert(events == Trace({"bind", "replay", "advance"}));
    events.clear();
    assert(rattle_model_pass(32, 0, 0) == 42);
    assert(events == Trace({"overlap", "stack", "advance"}));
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
    assert(events == Trace({"seed 1024", "forward 1024-2048", "save", "seed 2048", "forward 2048-2049",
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
    assert(events == Trace({"lookup 3", "defer", "lookup 3", "merge", "mtp", "queue 0", "queue 1", "queue 2", "evaluate"}) && guesses == 2);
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
    assert(rattle_graph_action(1, 0, 0, 0, 4096, 2051) == 1);
    assert(rattle_graph_action(1, 0, 0, 0, 4096, 2052) == 129);
    assert(rattle_graph_action(1, 0, 0, 0, 4096, 1024) == 64);
    assert(rattle_graph_action(1, 0, 0, 0, 4224, 2051) == 128);
    assert(rattle_graph_action(1, 0, 0, 0, 4096, 4097) == 0);
    assert(rattle_graph_action(1, 0, 0, 0, 4095, 2051) == 0);
    assert(rattle_graph_action(1, 1, 0, 0, 4096, 2051) == 0);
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

    assert(rattle_layer(2, 1, 0, 0, 0) == 1362);
    assert(finished == 1 && !captured && !state);
    assert(rattle_layer(2, 0, 0, 0, 0) == 93);
    assert(rattle_layer(2, 1, 1, 0, 0) == 1362);
    assert(captured == 1363 && finished == 2 && state == 1);
    assert(rattle_layer(5, 1, 1, 0, 1) == 27);
    assert(restored == 7 && state == 2 && finished == 2);
    assert(rattle_layer(1, 0, 1, 1, 0) == 49277);
    assert(front == 8 && hidden == 1 && captured == 49277);
    assert(rattle_layer(3, 0, 1, 1, 1) == 35);
    assert(front == 10 && hidden == 3 && restored == 7);
    assert(rattle_layer(4, 0, 1, 0, 1) == 41);
    assert(hidden == 9 && state == 2);
    assert(rattle_gdn(1, 3, 4, 0, 1, 0) == 20);
    assert(convolution == 53 && next_state == 9 && !checkpoint);
    assert(rattle_gdn(1, 3, 4, 0, 0, 1) == 42);
    assert(convolution == 53 && next_state == 20 && checkpoint == 1);
    assert(rattle_gdn(1, 3, 4, 1, 0, 1) == 11);
    assert(convolution == 100 && next_state == 10 && checkpoint == 2);

    assert(rattle_attention(1, 2, 3, 1, 4, 2048, 1) == 11);
    assert(rattle_attention(1, 2, 3, 0, 2048, 0, 0) == 21);
    assert(rattle_attention(1, 2, 3, 1, 2048, 2048, 0) == 31);
    assert(rattle_attention(1, 2, 3, 0, 8, 128, 0) == 41);
    assert(rattle_attention(1, 2, 3, 0, 8, 128, 1) == 134);
    assert(rattle_attention(1, 2, 3, 0, 9, 0, 0) == 4);
    assert(rattle_attention(1, 2, 3, 0, 9, 0, 1) == 134);
    assert(kv_writes == 14);
    puts("PASS packed MIR to ARM64 GDN, attention, layer capture and replay");
}
