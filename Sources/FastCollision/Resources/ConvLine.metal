// Adapted from STXLib line.hpp (ea7dae9e923e3e10623f69f6f7f35d295a5183c6).
// Copyright (c) 2026 Joshuah Rainstar. See STXLIB-LICENSE.
#include <metal_stdlib>
using namespace metal;

namespace {
enum class Jet : uchar {
    interior = 0,
    paper_first,
    paper_central,
    paper_last,
    first4,
    second4,
    penultimate4,
    last4,
    first3,
    central3,
    last3,
    first2,
    last2,
};

inline Jet jet_of(const uint node, const uint n) {
    const uint before = node;
    const uint after = n - 1 - node;
    if (before >= 2 && after >= 2) return Jet::interior;
    const uint span = before + after;
    if (span >= 4) {
        if (before == 0) return Jet::paper_first;
        if (after == 0) return Jet::paper_last;
        return Jet::paper_central;
    }
    if (span >= 3) {
        if (before == 0) return Jet::first4;
        if (after == 0) return Jet::last4;
        if (before == 1) return Jet::second4;
        return Jet::penultimate4;
    }
    if (span == 2) {
        if (before == 0) return Jet::first3;
        if (after == 0) return Jet::last3;
        return Jet::central3;
    }
    return before == 0 ? Jet::first2 : Jet::last2;
}

// First and second jets at window[centre] (window = y[i-3 .. i+4], centre 3 or 4).
template <typename Value>
inline void node_jet(const thread Value* window, const uint centre, const Jet kind, thread Value& m, thread Value& q) {
    const Value before3 = window[centre >= 3 ? centre - 3 : 0];
    const Value before2 = window[centre - 2];
    const Value before1 = window[centre - 1];
    const Value here = window[centre];
    const Value after1 = window[centre + 1];
    const Value after2 = window[centre + 2];
    const Value after3 = window[centre + 3 <= 7 ? centre + 3 : 7];
    switch (kind) {
    case Jet::interior:
        m = (before2 - 8.0f * before1 + 8.0f * after1 - after2) / 12.0f;
        q = (16.0f * after1 - after2 - 30.0f * here + 16.0f * before1 - before2) / 12.0f;
        return;
    case Jet::paper_first:
        m = (4.0f * after1 - 3.0f * here - after2) / 2.0f;
        q = 2.0f * here - 5.0f * after1 + 4.0f * after2 - after3;
        return;
    case Jet::paper_central:
    case Jet::central3:
        m = (after1 - before1) / 2.0f;
        q = before1 - 2.0f * here + after1;
        return;
    case Jet::paper_last:
        m = (3.0f * here - 4.0f * before1 + before2) / 2.0f;
        q = 2.0f * here - 5.0f * before1 + 4.0f * before2 - before3;
        return;
    case Jet::first4:
        m = (18.0f * after1 - 11.0f * here - 9.0f * after2 + 2.0f * after3) / 6.0f;
        q = 2.0f * here - 5.0f * after1 + 4.0f * after2 - after3;
        return;
    case Jet::second4:
        m = (6.0f * after1 - 2.0f * before1 - 3.0f * here - after2) / 6.0f;
        q = before1 - 2.0f * here + after1;
        return;
    case Jet::penultimate4:
        m = (2.0f * after1 + 3.0f * here - 6.0f * before1 + before2) / 6.0f;
        q = before1 - 2.0f * here + after1;
        return;
    case Jet::last4:
        m = (11.0f * here - 18.0f * before1 + 9.0f * before2 - 2.0f * before3) / 6.0f;
        q = 2.0f * here - 5.0f * before1 + 4.0f * before2 - before3;
        return;
    case Jet::first3:
        m = (4.0f * after1 - 3.0f * here - after2) / 2.0f;
        q = here - 2.0f * after1 + after2;
        return;
    case Jet::last3:
        m = (3.0f * here - 4.0f * before1 + before2) / 2.0f;
        q = here - 2.0f * before1 + before2;
        return;
    case Jet::first2:
        m = after1 - here;
        q = 0.0f;
        return;
    case Jet::last2:
        m = here - before1;
        q = 0.0f;
        return;
    }
    // Unreachable for a Jet made by jet_of; the secant, as stx_conv's fallback.
    m = after1 - here;
    q = 0.0f;
}

// The shape of cell i of an open line of n >= 2 nodes: its two jets and whether it has neighbours.
struct CellShape {
    Jet left;
    Jet right;
    bool has_previous;
    bool has_next;
};

inline CellShape cell_shape(const uint cell, const uint n) {
    CellShape shape;
    shape.left = jet_of(cell, n);
    shape.right = jet_of(cell + 1, n);
    shape.has_previous = cell > 0;
    shape.has_next = cell + 2 < n;
    return shape;
}

// Interior cells (both jets interior): 2 <= cell and cell + 4 <= n.
inline bool interior_cell(const uint cell, const uint n) { return cell >= 2 && cell + 4 <= n; }

template <typename Value>
inline void raw_for_shape(const thread Value* window, const thread CellShape& shape, thread Value* raw) {
    Value left_m = 0.0f;
    Value left_q = 0.0f;
    Value right_m = 0.0f;
    Value right_q = 0.0f;
    node_jet(window, 3, shape.left, left_m, left_q);
    node_jet(window, 4, shape.right, right_m, right_q);
    const Value delta = window[4] - window[3];
    raw[0] = left_m / 5.0f;
    raw[1] = left_m / 5.0f + left_q / 20.0f;
    raw[3] = right_m / 5.0f - right_q / 20.0f;
    raw[4] = right_m / 5.0f;
    raw[2] = delta - raw[0] - raw[1] - raw[3] - raw[4];
}

inline float least(const float a, const float b) { return b < a ? b : a; }
inline float greatest(const float a, const float b) { return b > a ? b : a; }
inline float positive_part(const float x) { return x > 0.0f ? x : 0.0f; }
inline float negative_part(const float x) { return x < 0.0f ? 0.0f - x : 0.0f; }

inline bool one_signed(const thread float* raw, const float delta) {
    if (delta > 0.0f) return raw[0] >= 0.0f && raw[1] >= 0.0f && raw[2] >= 0.0f && raw[3] >= 0.0f && raw[4] >= 0.0f;
    if (delta < 0.0f) return raw[0] <= 0.0f && raw[1] <= 0.0f && raw[2] <= 0.0f && raw[3] <= 0.0f && raw[4] <= 0.0f;
    return raw[0] == 0.0f && raw[1] == 0.0f && raw[2] == 0.0f && raw[3] == 0.0f && raw[4] == 0.0f;
}

// stx_conv's capacity_threshold, same order.
inline float capacity_threshold(float c0, float c1, float c2, float c3, float c4, const float mass) {
    float smallest = c0;
    smallest = c1 < smallest ? c1 : smallest;
    smallest = c2 < smallest ? c2 : smallest;
    smallest = c3 < smallest ? c3 : smallest;
    smallest = c4 < smallest ? c4 : smallest;
    if (mass < 4.5f * smallest) return mass / 5.0f;
    float slots[5] = {c0, c1, c2, c3, c4};
    const uint network[9][2] = {{0, 1}, {3, 4}, {2, 4}, {2, 3}, {1, 4}, {0, 3}, {0, 2}, {1, 3}, {1, 2}};
    for (uint k = 0; k < 9; ++k) {
        const float low = least(slots[network[k][0]], slots[network[k][1]]);
        const float high = greatest(slots[network[k][0]], slots[network[k][1]]);
        slots[network[k][0]] = low;
        slots[network[k][1]] = high;
    }
    float result = mass / 5.0f;
    float sum = slots[0];
    result = greatest(result, (mass - sum) * 0.25f);
    sum = sum + slots[1];
    result = greatest(result, (mass - sum) / 3.0f);
    sum = sum + slots[2];
    result = greatest(result, (mass - sum) * 0.5f);
    sum = sum + slots[3];
    result = greatest(result, mass - sum);
    return result;
}

// Admission of a cell from its window and shape (stx_conv's compile_cell, same operation
// order, bubble off). With idle_tests (the separated field's interior cells, as K1) it first
// returns true when admission is idle: the raw currents are one-signed, or every one lies in
// its box, and the cell's currents are then the raw ones. Without them (end cells, as
// stx_conv's compile_line_cell) it always projects and writes the admitted currents.
inline bool admit_cell(const thread float* window, const thread CellShape& shape, const thread float* raw, thread float* admitted, const bool idle_tests) {
    const float delta = window[4] - window[3];
    if (idle_tests && one_signed(raw, delta)) return true;
    const float previous_delta = shape.has_previous ? window[3] - window[2] : 0.0f;
    const float next_delta = shape.has_next ? window[5] - window[4] : 0.0f;
    const float previous_last = shape.has_previous ? raw[0] : 0.0f;
    const float next_first = shape.has_next ? raw[4] : 0.0f;
    float room_positive[5];
    float room_negative[5];
    float head_positive = least(positive_part(previous_delta), positive_part(positive_part(raw[0]) - negative_part(previous_last)));
    float head_negative = least(negative_part(previous_delta), positive_part(negative_part(raw[0]) - positive_part(previous_last)));
    for (uint j = 0; j < 5; ++j) {
        head_positive = least(head_positive, positive_part(raw[j]));
        head_negative = least(head_negative, negative_part(raw[j]));
        room_positive[j] = head_positive;
        room_negative[j] = head_negative;
    }
    float tail_positive = least(positive_part(next_delta), positive_part(positive_part(raw[4]) - negative_part(next_first)));
    float tail_negative = least(negative_part(next_delta), positive_part(negative_part(raw[4]) - positive_part(next_first)));
    for (uint step = 0; step < 5; ++step) {
        const uint j = 4 - step;
        tail_positive = least(tail_positive, positive_part(raw[j]));
        tail_negative = least(tail_negative, negative_part(raw[j]));
        room_positive[j] = room_positive[j] + tail_positive;
        room_negative[j] = room_negative[j] + tail_negative;
    }
    float total_positive = 0.0f;
    float total_negative = 0.0f;
    for (uint j = 0; j < 5; ++j) {
        total_positive = total_positive + room_positive[j];
        total_negative = total_negative + room_negative[j];
    }
    const float plus = positive_part(delta);
    const float minus = negative_part(delta);
    const float upper_base = plus + least(total_negative, 4.0f * plus);
    const float lower_base = minus + least(total_positive, 4.0f * minus);
    float high[5];
    float low[5];
    bool inside = true;
    for (uint j = 0; j < 5; ++j) {
        high[j] = room_positive[j] + upper_base;
        low[j] = 0.0f - (room_negative[j] + lower_base);
        inside = inside && raw[j] <= high[j] && raw[j] >= low[j];
    }
    if (idle_tests && inside) return true;
    float clipped[5];
    float down[5];
    float up[5];
    float sum = 0.0f;
    for (uint j = 0; j < 5; ++j) {
        clipped[j] = least(high[j], greatest(low[j], raw[j]));
        down[j] = clipped[j] - low[j];
        up[j] = high[j] - clipped[j];
        sum = sum + clipped[j];
    }
    const float residual = sum - delta;
    const bool lower = 0.0f < residual;
    float capacity[5];
    for (uint j = 0; j < 5; ++j) capacity[j] = lower ? down[j] : up[j];
    const float mass = lower ? residual : 0.0f - residual;
    const float threshold = capacity_threshold(capacity[0], capacity[1], capacity[2], capacity[3], capacity[4], mass);
    for (uint j = 0; j < 5; ++j) {
        const float shift = least(threshold, capacity[j]);
        admitted[j] = lower ? clipped[j] - shift : clipped[j] + shift;
    }
    return false;
}

// The synthesis tail weights g_k(t) (stx_conv's make_basis).
inline void tail_weights(const float t, thread float* tau) {
    const float s = 1.0f - t;
    const float t2 = t * t;
    const float t3 = t2 * t;
    const float t4 = t2 * t2;
    const float s2 = s * s;
    const float s3 = s2 * s;
    const float s4 = s2 * s2;
    tau[4] = t4 * t;
    tau[3] = tau[4] + 5.0f * (t4 * s);
    tau[2] = tau[3] + 10.0f * (t3 * s2);
    tau[1] = tau[2] + 10.0f * (t2 * s3);
    tau[0] = tau[1] + 5.0f * (t * s4);
}


} // namespace

// A lane is one scalar of an interleaved float4. The fourth lane is padding.
struct LinePass {
    uint nodes;
    uint lines;
    uint factor;
    uint nodeStride;
    uint lineStride;
    uint outputNodeStride;
    uint outputLineStride;
};

kernel void convSubdivide(
    const device float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant LinePass& pass [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    // Keep neighboring SIMD lanes on neighboring memory in both passes.
    const bool contiguousNodes = pass.nodeStride == 4;
    const uint cell = contiguousNodes ? gid.x >> 2 : gid.y;
    const uint line = contiguousNodes ? gid.y : gid.x >> 2;
    const uint lane = gid.x & 3;
    const uint inputBase = line * pass.lineStride + lane;
    const uint outputBase = line * pass.outputLineStride + lane;
    const uint target = outputBase + cell * pass.factor * pass.outputNodeStride;
    output[target] = input[inputBase + cell * pass.nodeStride];
    if (cell == pass.nodes - 2) {
        output[target + pass.factor * pass.outputNodeStride] =
            input[inputBase + (cell + 1) * pass.nodeStride];
    }
    if (lane == 3) {
        for (uint i = 1; i < pass.factor; ++i) output[target + i * pass.outputNodeStride] = 0;
        return;
    }

    float window[8];
    for (uint k = 0; k < 8; ++k) {
        const uint node = uint(clamp(int(cell) - 3 + int(k), 0, int(pass.nodes) - 1));
        window[k] = input[inputBase + node * pass.nodeStride];
    }
    const CellShape shape = cell_shape(cell, pass.nodes);
    const bool interior = interior_cell(cell, pass.nodes);
    float raw[5];
    float admitted[5];
    raw_for_shape(window, shape, raw);
    if (admit_cell(window, shape, raw, admitted, interior)) {
        for (uint k = 0; k < 5; ++k) admitted[k] = raw[k];
    } else if (interior) {
        for (uint k = 0; k < 5; ++k) admitted[k] = raw[k] + (admitted[k] - raw[k]);
    }
    for (uint i = 1; i < pass.factor; ++i) {
        float tau[5];
        tail_weights(float(i) / float(pass.factor), tau);
        float value = window[3];
        for (uint k = 0; k < 5; ++k) value += admitted[k] * tau[k];
        output[target + i * pass.outputNodeStride] = value;
    }
}
