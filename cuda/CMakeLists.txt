cmake_minimum_required(VERSION 3.18)

# Default GPU architecture. This must run before project(): enabling CUDA there
# fills CMAKE_CUDA_ARCHITECTURES with nvcc's own default (sm_52 on CUDA 12),
# which lacks the half-precision intrinsics bvh8.cu uses (__hfma2 needs sm_53+).
# -DCMAKE_CUDA_ARCHITECTURES=... or the CUDAARCHS environment variable still win.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
        set(CMAKE_CUDA_ARCHITECTURES native)
    else()
        # "native" needs CMake 3.24; ask the driver for the installed GPUs instead.
        find_program(FCD_NVIDIA_SMI nvidia-smi)
        set(_fcd_caps "")
        if(FCD_NVIDIA_SMI)
            execute_process(
                COMMAND ${FCD_NVIDIA_SMI} --query-gpu=compute_cap --format=csv,noheader
                OUTPUT_VARIABLE _fcd_caps RESULT_VARIABLE _fcd_rc
                OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
            if(NOT _fcd_rc EQUAL 0 OR NOT _fcd_caps MATCHES "^[0-9]+\\.[0-9]+")
                set(_fcd_caps "")
            endif()
        endif()
        if(_fcd_caps)
            string(REPLACE "." "" _fcd_caps "${_fcd_caps}")
            string(REGEX REPLACE "[\r\n]+" ";" _fcd_caps "${_fcd_caps}")
            list(REMOVE_DUPLICATES _fcd_caps)
            set(CMAKE_CUDA_ARCHITECTURES ${_fcd_caps})
        else()
            # No GPU visible (e.g. a build machine): Turing through Hopper, plus
            # compute_90 PTX so newer GPUs can JIT.
            set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90)
        endif()
    endif()
    message(STATUS "FastCollisionCUDA: CMAKE_CUDA_ARCHITECTURES defaulted to ${CMAKE_CUDA_ARCHITECTURES}")
endif()

project(FastCollisionCUDA LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_library(FastCollisionCUDA SHARED
    ../core/src/collision_mesh.cpp
    ../core/src/fcd_core.cpp
    ../core/src/meshlet_build.cpp
    ../core/src/signed_transport.cpp
    src/st_knn.cu
    src/bvh8.cu
    src/grid_hash.cu
    src/meshlet_knn.cu
    src/signed_transport.cu
    src/directed_vt.cu
    src/fast_collision_engine.cu
    $<$<BOOL:${WIN32}>:src/fast_collision_cuda.def>
)

target_include_directories(FastCollisionCUDA PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_include_directories(FastCollisionCUDA PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../core/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../core/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../Sources/FastCollision/Resources
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_options(FastCollisionCUDA PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Xcompiler=-fvisibility=hidden>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3 -fvisibility=hidden>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/O2>
)
set_target_properties(FastCollisionCUDA PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON
)

target_link_libraries(FastCollisionCUDA PUBLIC CUDA::cudart)

add_executable(fcd-bench-cuda
    bench/main.cpp
    ../core/src/collision_mesh.cpp
)
target_include_directories(fcd-bench-cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../core/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../core/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/bench
)
target_link_libraries(fcd-bench-cuda PRIVATE FastCollisionCUDA)
target_compile_options(fcd-bench-cuda PRIVATE
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3>
    $<$<CXX_COMPILER_ID:MSVC>:/O2>
)

add_executable(fcd-bench-failure-modes
    bench/failure_modes.cpp
    ../core/src/collision_mesh.cpp
)
target_include_directories(fcd-bench-failure-modes PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../core/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../core/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/bench
)
target_link_libraries(fcd-bench-failure-modes PRIVATE FastCollisionCUDA)
target_compile_options(fcd-bench-failure-modes PRIVATE
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3>
    $<$<CXX_COMPILER_ID:MSVC>:/O2>
)

find_package(Threads REQUIRED)
add_executable(fcd-bench-scale-sweep
    bench/scale_sweep.cpp
    ../core/src/collision_mesh.cpp
)
target_include_directories(fcd-bench-scale-sweep PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../core/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../core/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/bench
)
target_link_libraries(fcd-bench-scale-sweep PRIVATE FastCollisionCUDA Threads::Threads)
target_compile_options(fcd-bench-scale-sweep PRIVATE
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3>
    $<$<CXX_COMPILER_ID:MSVC>:/O2>
)

add_executable(fcd-bench-rigid-deformable
    bench/rigid_deformable.cpp
    ../core/src/collision_mesh.cpp
)
target_include_directories(fcd-bench-rigid-deformable PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../core/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../core/src
)
target_link_libraries(fcd-bench-rigid-deformable PRIVATE FastCollisionCUDA)
target_compile_options(fcd-bench-rigid-deformable PRIVATE
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3>
    $<$<CXX_COMPILER_ID:MSVC>:/O2>
)

add_executable(fcd-bench-directed-vt
    bench/directed_vt.cpp
)
target_include_directories(fcd-bench-directed-vt PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(fcd-bench-directed-vt PRIVATE FastCollisionCUDA CUDA::cudart)
target_compile_options(fcd-bench-directed-vt PRIVATE
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/O2 /W4>
)

include(CTest)
if(BUILD_TESTING)
    enable_language(C)
    add_executable(fcd-test-cuda-backend ../tests/test_cuda_backend.c)
    target_link_libraries(fcd-test-cuda-backend PRIVATE FastCollisionCUDA CUDA::cudart)
    add_test(NAME fcd-test-cuda-backend COMMAND fcd-test-cuda-backend)
    set_tests_properties(fcd-test-cuda-backend PROPERTIES RUN_SERIAL TRUE TIMEOUT 120 SKIP_RETURN_CODE 77)

    add_executable(fcd-test-rigid-deformable
        ../bench/rigid_deformable/test.cpp
        ../core/src/collision_mesh.cpp
    )
    target_include_directories(fcd-test-rigid-deformable PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/src
    )
    add_test(NAME fcd-test-rigid-deformable COMMAND fcd-test-rigid-deformable)

    add_executable(fcd-test-core
        ../tests/test_core.cpp
        ../core/src/collision_mesh.cpp
        ../core/src/fcd_core.cpp
        ../core/src/meshlet_build.cpp
    )
    target_include_directories(fcd-test-core PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/src
        ${CMAKE_CURRENT_SOURCE_DIR}/../Sources/FastCollision/Resources
    )
    target_compile_options(fcd-test-core PRIVATE
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O2 -Wall -Wextra -Werror>
        $<$<CXX_COMPILER_ID:MSVC>:/O2 /W4>
    )
    add_test(NAME fcd-test-core COMMAND fcd-test-core)

    # fcd_test_fail_grid_hash_alloc for fcd-test-cuda; script builds do not define it.
    target_compile_definitions(FastCollisionCUDA PRIVATE FCD_TEST_HOOKS)
    add_executable(fcd-test-cuda
        ../tests/test_cuda.cpp
    )
    target_include_directories(fcd-test-cuda PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(fcd-test-cuda PRIVATE FastCollisionCUDA CUDA::cudart)
    target_compile_options(fcd-test-cuda PRIVATE
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O2 -Wall -Wextra -Werror>
        $<$<CXX_COMPILER_ID:MSVC>:/O2 /W4>
    )
    add_test(NAME fcd-test-cuda COMMAND fcd-test-cuda)
    set_tests_properties(fcd-test-cuda PROPERTIES
        RUN_SERIAL TRUE
        TIMEOUT 120
        SKIP_RETURN_CODE 77
    )

    add_executable(fcd-test-signed-cuda
        ../tests/test_signed_cuda.cpp
        ../core/src/collision_mesh.cpp
    )
    target_include_directories(fcd-test-signed-cuda PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/src
        ${CMAKE_CURRENT_SOURCE_DIR}/../tests
    )
    target_link_libraries(fcd-test-signed-cuda PRIVATE FastCollisionCUDA CUDA::cudart)
    target_compile_options(fcd-test-signed-cuda PRIVATE
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O2 -Wall -Wextra>
        $<$<CXX_COMPILER_ID:MSVC>:/O2 /W4>
    )
    add_test(NAME fcd-test-signed-cuda COMMAND fcd-test-signed-cuda)
    set_tests_properties(fcd-test-signed-cuda PROPERTIES
        RUN_SERIAL TRUE
        TIMEOUT 120
        SKIP_RETURN_CODE 77
    )
endif()
