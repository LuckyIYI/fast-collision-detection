#ifndef FCD_SIGNED_TRANSPORT_H
#define FCD_SIGNED_TRANSPORT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Immutable material order and exclusion masks shared by the two providers.
 * Each row lists count consecutive blocks in strictly increasing packet order. */
typedef struct FcdSignedTransport FcdSignedTransport;
typedef struct FcdSignedPrimitive {
    uint32_t a, b, c, id;
} FcdSignedPrimitive;
typedef struct FcdSignedRow {
    uint32_t begin, count;
} FcdSignedRow;
typedef struct FcdSignedBlock {
    uint32_t packet, exclude, crease;
} FcdSignedBlock;
typedef struct FcdSignedRange {
    uint32_t start, stop;
} FcdSignedRange;

typedef struct FcdSignedView {
    const uint32_t* vertices;            /* vertex_count original IDs */
    const FcdSignedPrimitive* triangles; /* face_count, original ID in .id */
    const FcdSignedPrimitive* edges;     /* edge_count, .c repeats .b */
    const FcdSignedRow* rows;            /* vertex_count + edge_count, or NULL */
    const FcdSignedBlock* blocks;        /* block_count */
    uint32_t block_count;
    const FcdSignedRange* rings; /* if rows == NULL, vertex_count */
    const uint32_t* neighbours;  /* then 2 * edge_count original IDs */
} FcdSignedView;

/* Input arrays are borrowed for construction only. Counts must be below
 * 2^24. Supply the actual triangle and edge lists, including cut boundaries.
 * Component IDs are optional and affect ordering only. NULL on invalid
 * input or allocation failure. Rebuild when connectivity changes. */
FcdSignedTransport* fcd_core_signed_build(const float* rest_xyz, uint32_t vertex_count, const uint32_t* faces,
                                          uint32_t face_count, const uint32_t* edges, uint32_t edge_count,
                                          const uint32_t* component_ids);

/* The returned arrays belong to the handle and remain valid until destroy. */
FcdSignedView fcd_core_signed_view(const FcdSignedTransport* handle);
void fcd_core_signed_destroy(FcdSignedTransport* handle);

#ifdef __cplusplus
}
#endif
#endif
