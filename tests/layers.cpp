#include <cassert>
#include <cstdio>

static unsigned front, hidden, state, captured, restored, finished;
static unsigned convolution, checkpoint, next_state, kv_writes;

extern "C" {
unsigned rattle_layer(unsigned, unsigned, unsigned, unsigned, unsigned);
unsigned rattle_gdn(unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
unsigned rattle_attention(unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);

unsigned rattle_project_inputs(unsigned x) { return x + 1; }
unsigned rattle_activate(unsigned x) { return x + 10; }
void rattle_remember(unsigned previous, unsigned inputs, unsigned decode) {
    assert(previous == 3 && inputs == 2);
    checkpoint = 1 + decode;
}
unsigned rattle_recurrent_step(unsigned inputs, unsigned previous, unsigned gates, unsigned st) {
    assert(inputs == 2 && previous == 3 && gates == 12 && st == 4);
    return 10;
}
unsigned rattle_convolution(unsigned inputs, unsigned previous) { return inputs + previous; }
unsigned rattle_prompt_delta(unsigned parts, unsigned gates, unsigned st) { return parts + gates + st; }
unsigned rattle_delta_update(unsigned parts, unsigned gates, unsigned st) { return parts * gates + st; }
void rattle_save_conv(unsigned result, unsigned slot) { convolution = 10 * result + slot; }
void rattle_save_state(unsigned result) { next_state = result; }
unsigned rattle_norm_gate(unsigned result, unsigned inputs) { return result * inputs; }
unsigned rattle_output_step(unsigned result) { return result + 1; }
unsigned rattle_output_prompt(unsigned result) { return result + 2; }

unsigned rattle_norm_query(unsigned q) { return q + 10; }
unsigned rattle_norm_key(unsigned k) { return k + 20; }
unsigned rattle_rope(unsigned x) { return x + 20; }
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
unsigned rattle_run_experts(unsigned x) { return x - 1; }
void rattle_capture_body(unsigned h, unsigned linear) { captured = h + linear; }
void rattle_finish() { ++finished; }
}

int main() {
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
    assert(rattle_gdn(1, 3, 4, 0, 1, 0) == 44);
    assert(convolution == 53 && next_state == 21 && !checkpoint);
    assert(rattle_gdn(1, 3, 4, 0, 0, 1) == 130);
    assert(convolution == 53 && next_state == 64 && checkpoint == 1);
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
