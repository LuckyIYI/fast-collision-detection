#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace fcd_directed_oracle {

struct QueryRecallCounts {
    uint32_t totalTop4 = 0u;
    uint32_t hitTop4 = 0u;
    uint32_t totalCrit = 0u;
    uint32_t hitCrit = 0u;
};

// Score one query's reported face IDs against sorted exact oracle hits (d2, faceId)
// within radius r, using distinct tie-group matching capped at each group's slot count:
//   - Top-4 recall covers the first min(4, hits.size()) reference slots.
//   - Critical recall covers every Top-4 reference slot with d < r/2 (d2 < 0.25 * r^2),
//     matching the paper's definition.
//   - Faces whose squared distances lie within relative/absolute tie tolerance form a
//     single tie group (including faces past index 3 that tie with the last Top-4 slot).
//     Distinct reported face IDs in a group credit at most that group's slot count.
inline QueryRecallCounts scoreQueryTopK(
    const std::vector<std::pair<float, uint32_t>>& sortedOracleHits,
    const std::vector<uint32_t>& reportedFaces,
    float r
) {
    QueryRecallCounts out{};
    if (sortedOracleHits.empty()) return out;

    const float critR2 = 0.25f * r * r;
    const size_t kLim = std::min<size_t>(4u, sortedOracleHits.size());

    // Deduplicate reported face IDs so duplicate reports cannot double-count a slot.
    std::vector<uint32_t> uniqueRep = reportedFaces;
    std::sort(uniqueRep.begin(), uniqueRep.end());
    uniqueRep.erase(std::unique(uniqueRep.begin(), uniqueRep.end()), uniqueRep.end());

    auto isTied = [](float refD2, float candD2) -> bool {
        return candD2 <= refD2 * 1.0005f + 1.0e-10f;
    };

    size_t i = 0u;
    while (i < kLim) {
        const float groupD2 = sortedOracleHits[i].first;
        // Advance through all Top-4 slots belonging to this distance tie group.
        size_t j = i + 1u;
        while (j < kLim && isTied(groupD2, sortedOracleHits[j].first)) {
            ++j;
        }
        // Extend to any additional oracle faces beyond Top-4 that tie with this group.
        size_t ext = j;
        while (ext < sortedOracleHits.size() && isTied(groupD2, sortedOracleHits[ext].first)) {
            ++ext;
        }

        const uint32_t top4Slots = static_cast<uint32_t>(j - i);
        uint32_t critSlots = 0u;
        for (size_t s = i; s < j; ++s) {
            if (sortedOracleHits[s].first < critR2) ++critSlots;
        }

        uint32_t matchedDistinct = 0u;
        for (size_t m = i; m < ext; ++m) {
            const uint32_t fid = sortedOracleHits[m].second;
            if (std::binary_search(uniqueRep.begin(), uniqueRep.end(), fid)) {
                ++matchedDistinct;
            }
        }

        out.totalTop4 += top4Slots;
        out.hitTop4   += std::min(top4Slots, matchedDistinct);
        out.totalCrit += critSlots;
        out.hitCrit   += std::min(critSlots, matchedDistinct);
        i = j;
    }
    return out;
}

} // namespace fcd_directed_oracle
