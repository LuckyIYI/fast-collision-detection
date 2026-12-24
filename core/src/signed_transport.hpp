#pragma once

#include <cstdint>
#include <memory>

namespace fcd {

struct CollisionMesh;

// A borrowed pair of disjoint arrays. count includes records which did
// not fit. Either output pointer may be null for count-only calls.
struct SignedPairs {
    uint32_t* first;
    uint32_t* second;
    uint32_t capacity;
    uint32_t count;
};

// One material ordering and reusable storage per detector. No position
// history or retained input pointers. Rebuild when connectivity changes.
class SignedTransport {
  public:
    explicit SignedTransport(const CollisionMesh& mesh, uint32_t topK = 4, const uint32_t* bodyIds = nullptr,
                             int bodyFilter = 0);
    ~SignedTransport();
    SignedTransport(const SignedTransport&) = delete;
    SignedTransport& operator=(const SignedTransport&) = delete;

    uint32_t topK() const noexcept;
    // Switch between Top-4 and Top-8. Clears any retained history.
    bool setTopK(uint32_t k) noexcept;

    // Optional re-ranking of previous labels. Enable allocates once. Failure
    // leaves the previous mode and results intact. Reset retains the mode.
    bool setReuse(bool enabled) noexcept;
    void reset() noexcept;

    // xyz supplies one float triple per original vertex. Run serially
    // on this instance. On an invalid radius or pointer leave both
    // output lists unchanged and return false.
    bool detect(const float* xyz, float radius, SignedPairs& vt, SignedPairs& ee) noexcept;

    // Exact current-pose Top-K seeded with arbitrary per-owner original target IDs
    // (vtSeeds[v * vtSeedStride + s], eeSeeds[e * eeSeedStride + s]). Invalid,
    // excluded, duplicate, or out-of-radius seeds are safely rejected.
    bool detectWithSeeds(const float* xyz, float radius, SignedPairs& vt, SignedPairs& ee,
                         const uint32_t* vtSeeds, uint32_t vtSeedStride, const uint32_t* eeSeeds,
                         uint32_t eeSeedStride) noexcept;

  private:
    struct Data;
    std::unique_ptr<Data> data;
};

} // namespace fcd
