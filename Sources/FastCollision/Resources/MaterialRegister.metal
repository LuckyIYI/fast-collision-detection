// Compiled with ConvLine and StKnn for admitted CONV samples and point/triangle
// distance.
struct RegisterParams {
  uint w, h, sheets, compact, tick;
  float radius, restStep;
};
struct Chart {
  float4 origin, u, v;
  int4 range;
};

// Evaluate a no-bubble CONV curve halfway between two nodal material lines.
constant bool linearControl [[function_constant(1)]];
float3 halfKnot(device const packed_float3 *p, uint base, uint step, uint cell,
                uint n) {
  if (linearControl)
    return 0.5f * (float3(p[base + cell * step]) +
                   float3(p[base + (cell + 1) * step]));
  float weights[5];
  tail_weights(0.5f, weights);
  float3 value = p[base + cell * step];
  for (uint axis = 0; axis < 3; ++axis) {
    float samples[8], raw[5], admitted[5];
    for (uint k = 0; k < 8; ++k) {
      uint j = uint(clamp(int(cell) + int(k) - 3, 0, int(n) - 1));
      samples[k] = float3(p[base + j * step])[axis];
    }
    CellShape shape = cell_shape(cell, n);
    raw_for_shape(samples, shape, raw);
    bool idle =
        admit_cell(samples, shape, raw, admitted, interior_cell(cell, n));
    for (uint k = 0; k < 5; ++k)
      value[axis] += weights[k] * (idle ? raw[k] : admitted[k]);
  }
  return value;
}

kernel void registerCharts(device const packed_float3 *p, device Chart *charts,
                           constant RegisterParams &g,
                           device atomic_uint *counts,
                           uint s [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  if (s == 0 && lane == 0) {
    atomic_store_explicit(counts, 0, memory_order_relaxed);
    atomic_store_explicit(counts + 1, 0, memory_order_relaxed);
  }
  uint base = s * g.w * g.h;
  float turn = -1;
  uint winner = 0xffffffffu;
  for (uint axis = 0; axis < 2; ++axis) {
    uint step = axis == 0 ? 1 : g.w, size = axis == 0 ? g.w : g.h;
    uint start = base + (axis == 0 ? ((g.h - 1) / 2) * g.w : (g.w - 1) / 2);
    for (uint j = 1 + lane; j + 1 < size; j += 32) {
      float3 prev =
          float3(p[start + j * step]) - float3(p[start + (j - 1) * step]);
      float3 next =
          float3(p[start + (j + 1) * step]) - float3(p[start + j * step]);
      float a = length(prev), b = length(next);
      float bend = 1 - dot(prev, next) / max(a * b, 1e-20f);
      uint split = clamp(abs(a - g.restStep) > abs(b - g.restStep) ? j - 1 : j,
                         1u, size - 3);
      uint key = (axis << 31) | split;
      if (bend > turn || (bend == turn && key < winner)) {
        turn = bend;
        winner = key;
      }
    }
  }
  float maximum = simd_max(turn);
  uint choice = simd_min(turn == maximum ? winner : 0xffffffffu);
  bool transverse = (choice >> 31) != 0;
  uint mid = choice & 0x7fffffffu;
  uint size = transverse ? g.h : g.w, across = transverse ? g.w : g.h;
  uint stride = transverse ? g.w : 1, crossStride = transverse ? 1 : g.w;
  uint part = lane, id = s * 4 + part;
  if (part >= 4)
    return;
  uint l = (part == 0 || part == 3) ? 0 : (part == 1 ? mid : mid + 1);
  uint r = part == 0 ? mid : (part == 1 ? mid + 1 : size - 1);
  uint y = (across - 1) / 2, x = (l + r) / 2;
  float3 left = halfKnot(p, base + l * stride, crossStride, y, across);
  float3 right = halfKnot(p, base + r * stride, crossStride, y, across);
  float3 bottom = halfKnot(p, base, stride, x, size);
  float3 top = halfKnot(p, base + (across - 1) * crossStride, stride, x, size);
  float3 du = (right - left) / float(r - l),
         dv = (top - bottom) / float(across - 1);
  float3 n = cross(du, dv);
  float inv = 1.0f / max(dot(n, n), 1e-30f);
  float3 u = cross(dv, n) * inv, v = cross(n, du) * inv;
  Chart out;
  float4 along = float4(u, float(l)), acrossAxis = float4(v, float(y) + 0.5f);
  out.u = transverse ? acrossAxis : along;
  out.v = transverse ? along : acrossAxis;
  // Keep a single chart when both sampled cross-sections have small turns
  // and the selected site agrees with the full inverse.
  float3 midPoint = p[base + y * crossStride + mid * stride];
  float2 error = float2(dot(midPoint - left, u) + float(l) - float(mid),
                        dot(midPoint - left, v) + 0.5f);
  bool regular = part == 3 && maximum < 0.25f && dot(n, n) > 1e-18f &&
                 all(abs(error) < 0.25f);
  out.origin = float4(left, regular ? 1.0f : 0.0f);
  out.range = transverse ? int4(0, l, g.w - 1, r) : int4(l, 0, r, g.h - 1);
  charts[id] = out;
}

inline bool ringNeighbor(int2 a, int2 b) {
  int2 d = a - b;
  return all(abs(d) <= 1) && abs(d.x + d.y) <= 1;
}

inline float segmentDistance(float3 a, float3 b, float3 c, float3 d) {
  float3 v = b - a, w = d - c, r = a - c;
  float A = dot(v, v), B = dot(v, w), C = dot(w, w), D = dot(v, r),
        E = dot(w, r);
  float denom = A * C - B * B;
  float s = denom > 1e-12f * A * C ? saturate((B * E - C * D) / denom) : 0;
  float t = (B * s + E) / max(C, 1e-20f);
  if (t < 0 || t > 1) {
    t = saturate(t);
    s = saturate((B * t - D) / max(A, 1e-20f));
  }
  float3 diff = (a + v * s) - (c + w * t);
  return dot(diff, diff);
}

struct Best {
  uint4 ids;
  float4 distances;
  void insert(uint id, float d) {
    float worst =
        max(max(distances.x, distances.y), max(distances.z, distances.w));
    if (d >= worst)
      return;
    uint i = distances.x == worst   ? 0
             : distances.y == worst ? 1
             : distances.z == worst ? 2
                                    : 3;
    ids[i] = id;
    distances[i] = d;
  }
};

struct MaterialOffset {
  int4 entry;
  float4 weights;
};
constant bool edgeRegister [[function_constant(0)]];
kernel void registerPairs(device const packed_float3 *p,
                          device const Chart *charts,
                          device const uint4 *edgeMap,
                          constant RegisterParams &g,
                          device atomic_uint *counts, device uint *source,
                          device uint *target, device const uint2 *ranges,
                          device const MaterialOffset *offsets,
                          uint2 tid [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  uint node = tid.x, perSheet = g.w * g.h;
  Best best = {uint4(0xffffffffu), float4(g.radius * g.radius)};
  uint owner = node;
  if (node < perSheet * g.sheets) {
    uint sheet = node / perSheet, local = node % perSheet;
    int2 uv = int2(local % g.w, local / g.w), from = uv, to = uv;
    uint kind = tid.y;
    if (edgeRegister) {
      owner = edgeMap[node][kind];
      if (kind == 2)
        from.x++;
      if (kind == 0)
        to.x++;
      else
        to.y++;
    }
    if (owner != 0xffffffffu) {
      uint base = sheet * perSheet;
      float3 a = p[base + uint(from.y) * g.w + uint(from.x)], b = a;
      if (edgeRegister)
        b = p[base + uint(to.y) * g.w + uint(to.x)];
      for (uint sheetID = edgeRegister ? sheet : 0; sheetID < g.sheets;
           ++sheetID) {
        bool whole = charts[sheetID * 4 + 3].origin.w != 0;
        uint begin = whole ? 3 : 0, stop = whole ? 4 : 3;
        for (uint part = begin; part < stop; ++part) {
          Chart ch = charts[sheetID * 4 + part];
          int2 first = ch.range.xy, last = ch.range.zw - 1;
          if (edgeRegister)
            last += int2(ch.range.zw == int2(g.w - 1, g.h - 1)) & 1;
          if (sheetID == sheet && all(min(from, to) >= first) &&
              all(max(from, to) <= ch.range.zw)) {
            uint2 span = ranges[edgeRegister ? 1 + kind : 0];
            for (uint t = span.x; t < span.y; ++t) {
              MaterialOffset offset = offsets[t];
              int2 cell = uv + offset.entry.xy;
              if (any(cell < first) || any(cell > last))
                continue;
              uint k = uint(offset.entry.z),
                   site = base + uint(cell.y) * g.w + uint(cell.x);
              float4 w = offset.weights;
              float3 diff;
              uint id;
              if (edgeRegister) {
                id = edgeMap[site][k];
                if (id <= owner || id == 0xffffffffu)
                  continue;
                float3 c = p[site + uint(k == 2)],
                       d = p[site + (k == 0 ? 1 : g.w)];
                diff = mix(a, b, w.x) - mix(c, d, w.y);
              } else {
                id = 2 * (sheet * (g.w - 1) * (g.h - 1) +
                          uint(cell.y) * (g.w - 1) + uint(cell.x)) +
                     k;
                float3 c = p[site + k * (g.w + 1)], r = p[site + g.w],
                       q = p[site + 1];
                diff = a - (k == 0 ? c * w.y + r * w.z + q * w.w
                                   : q * w.y + r * w.z + c * w.w);
              }
              float distance = dot(diff, diff);
              if (!offset.entry.w || distance < LOCAL_CREASE_R2)
                best.insert(id, distance);
            }
            continue;
          }
          float3 rel = a - ch.origin.xyz, seg = b - a;
          float2 start =
              float2(dot(rel, ch.u.xyz) + ch.u.w, dot(rel, ch.v.xyz) + ch.v.w);
          float2 end = start + float2(dot(seg, ch.u.xyz), dot(seg, ch.v.xyz));
          float2 pad =
              g.radius * float2(length(ch.u.xyz), length(ch.v.xyz)) + 0.08f;
          if (g.compact && edgeRegister && sheetID != sheet)
            pad = min(pad, float2(0.85f));
          int2 low = int2(floor(clamp(min(start, end) - pad, float2(-2),
                                      float2(g.w + 2, g.h + 2))));
          int2 high = int2(floor(clamp(max(start, end) + pad, float2(-2),
                                       float2(g.w + 2, g.h + 2))));
          low = max(low, first);
          high = min(high, last);
          bool same = sheet == sheetID;
          for (int y = low.y; y <= high.y; ++y)
            for (int x = low.x; x <= high.x; ++x) {
              int2 xy = int2(x, y);
              uint anchor = sheetID * perSheet + uint(y) * g.w + uint(x);
              if (edgeRegister) {
                uint4 targets = edgeMap[anchor];
                for (uint k = 0; k < 3; ++k) {
                  uint id = targets[k];
                  if (id <= owner || id == 0xffffffffu)
                    continue;
                  int2 f = xy + int2(k == 2, 0), t = xy + int2(k == 0, k != 0);
                  if (same && (all(from == f) || all(from == t) ||
                               all(to == f) || all(to == t)))
                    continue;
                  bool close =
                      same && (ringNeighbor(from, f) || ringNeighbor(from, t) ||
                               ringNeighbor(to, f) || ringNeighbor(to, t));
                  float3 c = p[anchor + uint(k == 2)],
                         d = p[anchor + (k == 0 ? 1 : g.w)];
                  float d2 = segmentDistance(a, b, c, d);
                  if (!close || d2 < LOCAL_CREASE_R2)
                    best.insert(id, d2);
                }
              } else {
                uint face = 2 * (sheetID * (g.w - 1) * (g.h - 1) +
                                 uint(y) * (g.w - 1) + uint(x));
                float3 q = p[anchor + 1], r = p[anchor + g.w];
                for (uint k = 0; k < 2; ++k) {
                  int2 corner = xy + int2(k);
                  if (same &&
                      (all(uv == corner) || all(uv == xy + int2(1, 0)) ||
                       all(uv == xy + int2(0, 1))))
                    continue;
                  bool close = same && (ringNeighbor(uv, corner) ||
                                        ringNeighbor(uv, xy + int2(1, 0)) ||
                                        ringNeighbor(uv, xy + int2(0, 1)));
                  float3 c = p[anchor + k * (g.w + 1)];
                  float d2 = k ? triangleDistSq(q, r, c, a)
                               : triangleDistSq(c, r, q, a);
                  if (!close || d2 < LOCAL_CREASE_R2)
                    best.insert(face + k, d2);
                }
              }
            }
        }
      }
    }
  }
  // Every critical pair in the register is due immediately. Stagger
  // lower-priority writes by pair identity across the temporal window.
  if (g.compact && edgeRegister) {
    for (uint k = 0; k < 4; ++k) {
      if (best.distances[k] >= 0.25f * g.radius * g.radius &&
          (best.ids[k] + owner + g.tick) % 3 == 0)
        best.ids[k] = 0xffffffffu;
    }
  }
  uint n = 0;
  for (uint i = 0; i < 4; ++i)
    n += best.ids[i] != 0xffffffffu;
  uint total = simd_sum(n), base = 0;
  if (total) {
    if (lane == 0)
      base = atomic_fetch_add_explicit(counts + uint(edgeRegister), total,
                                       memory_order_relaxed);
    uint dst = simd_broadcast_first(base) + simd_prefix_exclusive_sum(n);
    for (uint i = 0; i < 4; ++i)
      if (best.ids[i] != 0xffffffffu) {
        source[dst] = owner;
        target[dst++] = best.ids[i];
      }
  }
}
