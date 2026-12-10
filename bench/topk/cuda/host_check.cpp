// CPU-side checks of the CUDA twin that need no GPU or CUDA toolkit (run by check_cuda.sh):
//  1. Runs the one-thread-per-query CUDA kernels (null, a, a2, b) as plain C++ functions, one
//     "thread" at a time, and compares them bitwise with the CPU reference on the edge cases,
//     the check-only synthetic streams and (optionally) the recorded streams.
//  2. Prints the FNV-1a checksums of the synthetic streams; check_cuda.sh diffs them against the
//     Metal runner's --checksums so both backends time identical streams.
// Team variants (warp shuffles) cannot run this way; they are syntax-checked by clang -x cuda and
// run for real by run_t4.sh.
//
//   c++ -std=c++17 -O2 -DTK_HOST_EMU -o host_check host_check.cpp && ./host_check [file.tks ...]
#include "cuda_stubs.h"
#include "topk_host.h"
#include "topk_kernels.cuh"

typedef void (*KernelFn)(const uint2*, const float*, const unsigned*, const float*, float*, unsigned*, unsigned);

static int runAll(const tk::Workload& w) {
    std::vector<uint2> rng(w.queries());
    for (size_t q = 0; q < w.queries(); ++q) { rng[q].x = w.beg[q]; rng[q].y = w.end[q]; }
    const unsigned Q = (unsigned)w.queries();
    int failures = 0, ran = 0;
    for (int i = 0; i < tk_kernel_count; ++i) {
        const TkKernel& k = tk_kernels[i];
        if (k.lanes != 1 || std::string(k.variant) == "null") continue;
        const tk::TopK ref = tk::reference(w, k.k);
        std::vector<float> outD((size_t)Q * k.k, -1.0f);
        std::vector<uint32_t> outI((size_t)Q * k.k, 0x5A5A5A5Au);
        KernelFn fn = (KernelFn)k.fn;
        blockDim.x = Q;
        blockIdx.x = 0;
        for (unsigned t = 0; t < Q; ++t) {
            threadIdx.x = t;
            fn(rng.data(), w.d.data(), w.id.data(), w.r2.data(), outD.data(), outI.data(), Q);
        }
        std::string first;
        const size_t bad = tk::mismatches(w, k.k, 1, outD.data(), outI.data(), ref, &first);
        ++ran;
        if (bad) { ++failures; printf("  FAIL %s: %zu/%u queries differ; first: %s\n", k.name, bad, Q, first.c_str()); }
    }
    if (!failures) printf("%s: ok (%u queries x %d thread-variant kernels)\n", w.name.c_str(), Q, ran);
    return failures;
}

int main(int argc, char** argv) {
    int failures = 0;
    failures += runAll(tk::makeEdgeCases());
    for (auto& s : tk::checkSynth()) failures += runAll(tk::makeSynthetic(s));
    for (auto s : tk::timedSynth()) { s.queries = 2048; failures += runAll(tk::makeSynthetic(s)); }
    for (int i = 1; i < argc; ++i) {  // recorded TKS1 files given on the command line
        tk::Workload w;
        std::string label;
        if (!tk::readTKS1(argv[i], w, label)) { printf("cannot read %s\n", argv[i]); ++failures; continue; }
        w.name = w.kind + " " + label;
        failures += runAll(w);
    }
    printf(failures ? "HOST CHECK FAILED (%d)\n" : "HOST CHECK PASSED\n", failures);

    printf("\n## Synthetic stream checksums (FNV-1a over len, d bits, id)\n");
    for (auto s : tk::timedSynth()) {
        s.queries = 1024;
        printf("%-40s Q=1024  %016llx\n", tk::synthName(s).c_str(), (unsigned long long)tk::fnv1a(tk::makeSynthetic(s)));
    }
    tk::Workload e = tk::makeEdgeCases();
    printf("%-40s Q=%zu  %016llx\n", "edge cases", e.queries(), (unsigned long long)tk::fnv1a(e));
    return failures ? 1 : 0;
}
