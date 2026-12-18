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
    explicit SignedTransport(const CollisionMesh& mesh);
    ~SignedTransport();
    SignedTransport(const SignedTransport&) = delete;
    SignedTransport& operator=(const SignedTransport&) = delete;

    // Optional re-ranking of previous labels. Enable allocates once. Failure
    // leaves the previous mode and results intact. Reset retains the mode.
    bool setReuse(bool enabled) noexcept;
    void reset() noexcept;

    // xyz supplies one float triple per original vertex. Run serially
    // on this instance. On an invalid radius or pointer leave both
    // output lists unchanged and return false.
    bool detect(const float* xyz, float radius, SignedPairs& vt, SignedPairs& ee) noexcept;

  private:
    struct Data;
    std::unique_ptr<Data> data;
};

} // namespace fcd
