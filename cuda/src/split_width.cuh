#pragma once
// Preinclude for the two independently compiled kernel widths. Keep the
// immutable host mesh in the common namespace and specialize the GPU engine.
#include "collision_mesh.hpp"
#if FCD_ST_KNN_SLOTS == 4
namespace fcd4 {
using fcd::CollisionMesh;
using fcd::StRemap;
}
#define fcd fcd4
#else
namespace fcd8 {
using fcd::CollisionMesh;
using fcd::StRemap;
}
#define fcd fcd8
#endif
