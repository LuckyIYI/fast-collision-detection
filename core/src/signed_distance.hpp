#pragma once

namespace fcd {
namespace projection {

// Keep the two expressions visible to the compiler in the four-label
// loop. No target-specific vector types or instruction extensions.
#if defined(__GNUC__)
#define FCD_SIGNED_INLINE [[gnu::always_inline]] inline
#else
#define FCD_SIGNED_INLINE inline
#endif

// A scalar comparison returns bool. A packed comparison returns a mask per lane.
template <typename T> using Mask = decltype(T{} < T{});

template <typename T> struct Triple {
    T x, y, z;
};

template <typename T> inline Triple<T> operator-(Triple<T> a, Triple<T> b) {
    return Triple<T>{a.x - b.x, a.y - b.y, a.z - b.z};
}
template <typename T> inline Triple<T> operator*(T x, Triple<T> v) {
    return Triple<T>{x * v.x, x * v.y, x * v.z};
}
template <typename T> inline T dot(Triple<T> a, Triple<T> b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
template <typename T> inline Triple<T> cross(Triple<T> a, Triple<T> b) {
    return Triple<T>{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
template <typename T> inline Triple<T> choose(Mask<T> useA, Triple<T> a, Triple<T> b) {
    return Triple<T>{useA ? a.x : b.x, useA ? a.y : b.y, useA ? a.z : b.z};
}

// Select a single line or the unrestricted plane, then divide once.
// A zero-length edge gives the point distance.
template <typename T>
inline T residual(Mask<T> plane, Triple<T> normal, Triple<T> offset, Triple<T> direction) {
    const Triple<T> axis = choose(plane, normal, direction);
    const T h = dot(offset, axis);
    const T length = dot(axis, axis);
    const T zero{};
    const T one = zero + 1.;
    const T clipped = h < 0. ? zero : (h > length ? length : h);
    const T t = (plane ? h : clipped) / (length > 0. ? length : one);
    const Triple<T> d = choose(plane, Triple<T>{}, offset) - t * axis;
    return dot(d, d);
}

// A convex quadratic restricted by a violated inequality attains its
// new minimum on the cut. Impose t >= 0, s >= 0, then s + t <= 1
// for a + s*(b-a) + t*(c-a). The three signs are anchored at the
// corresponding edges to preserve a common zero at a shared vertex.
template <typename T> FCD_SIGNED_INLINE T vertexTriangle(Triple<T> p, Triple<T> a, Triple<T> b, Triple<T> c) {
    const Triple<T> u = b - a, v = c - a, w = p - a;
    const Triple<T> n = cross(u, v);
    const T s = dot(cross(a - c, p - c), n);
    const T t = dot(cross(u, w), n);
    const T r = dot(cross(c - b, p - b), n);
    const T x = dot(w, u), y = dot(w, v);
    const T area = dot(n, n);
    const Mask<T> ab = static_cast<Mask<T>>((t < 0.) | (area == 0.));
    const Mask<T> ca = ab ? x <= 0. : s < 0.;
    const Mask<T> bc = ca ? y > dot(v, v) : (ab ? x > dot(u, u) : r < 0.);
    const Triple<T> axis = choose(bc, c - b, choose(ca, a - c, u));
    const Triple<T> offset = choose(bc, p - b, choose(ca, p - c, w));
    return residual((ab | ca | bc) == 0, n, offset, axis);
}

// Minimize |w + t*v - s*u|, first restricting t, then s. When the
// directions are parallel t = 0 attains the free first-line minimum.
// If the first edge vanishes project its point onto [c,d].
template <typename T> FCD_SIGNED_INLINE T edgeEdge(Triple<T> a, Triple<T> b, Triple<T> c, Triple<T> d) {
    const Triple<T> u = b - a, v = d - c, w = c - a;
    const Triple<T> n = cross(u, v);
    const T area = dot(n, n);
    const T s = dot(cross(w, v), n), t = dot(cross(w, u), n);
    const Mask<T> high = t > area;
    const Mask<T> clipped = static_cast<Mask<T>>((t < 0.) | high | (area == 0.));
    const Triple<T> fromA = choose(high, d - a, w);
    const T value = clipped ? dot(fromA, u) : s;
    const T limit = clipped ? dot(u, u) : area;
    const Mask<T> right = value > limit;
    const Mask<T> endpoint = static_cast<Mask<T>>((value < 0.) | right | (limit == 0.));
    const Triple<T> offset = choose(endpoint, choose(right, b - c, a - c), fromA);
    return residual((clipped | endpoint) == 0, n, offset, choose(endpoint, v, u));
}

using Vec = Triple<double>;

#if (defined(__clang__) || defined(__GNUC__)) && !defined(FCD_SIGNED_SCALAR)
// Two independent binary64 projections, with no ISA-specific operations.
using Pair = double __attribute__((vector_size(16)));
using TwoPoints = Triple<Pair>;
#endif

#undef FCD_SIGNED_INLINE
} // namespace projection
} // namespace fcd
