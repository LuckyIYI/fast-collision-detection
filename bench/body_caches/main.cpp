#include "detector.hpp"
#include "pinch.inc"
#include <iomanip>
#include <iostream>

static const std::vector<string> modes = {"global4", "global8", "cross4", "serial", "parallel"};
static const std::vector<string> backends = {"hash", "meshlet", "high"};

void validate(const rd::Scene &s) {
    for (size_t i = 0; i < s.faces.size(); ++i)
        if (s.body.at(s.faces[i]) != s.body.at(s.faces[i - i % 3]))
            throw std::runtime_error("mixed body face");
}

void grasp(int size, int reps) {
    n = size;
    pitch = 2 * padHalf / n;
    area = pitch * pitch;
    patchTest();
    auto ref = reference(Rule::Both);
    auto run = [&](const string &backend, const string &mode, int rep) {
        Pinch sim(Rule::Both);
        auto &s = sim.s;
        validate(s);
        Mesh mesh(s.rest.data(), s.body.size(), s.faces.data(), s.faces.size() / 3);
        std::unique_ptr<Detector> det;
        if (mode != "all")
            det = std::make_unique<Detector>(s, mesh, backend, mode);
        State z(s.body.size());
        Stats stats;
        for (int t = 0; t < steps; ++t) {
            if (rep < 0)
                z = ref[t];
            sim.positions(z, t);
            if (det)
                sim.contacts(*det);
            sim.advance(z, stats, t, !det);
        }
        std::cout << n << ',' << backend << ',' << mode << ',' << rep << ',' << stats.hit[0] << ','
                  << stats.eligible[0] << ',' << stats.hit[1] << ',' << stats.eligible[1] << ','
                  << stats.forceAtRelease << ',' << (rep < 0 ? 0 : 1000 * stats.maxSlip) << ','
                  << 1000 * stats.maxSolid << std::endl;
    };
    run("analytic", "all", 0);
    // rep -1 replays the same analytic states. Only rep >= 0 integrates a trajectory.
    for (int r = -1; r < reps; ++r)
        for (auto &b : backends)
            for (unsigned j = 0; j < modes.size(); ++j)
                run(b, modes[(j + r + 1) % modes.size()], r);
}
// Form the self-only Top-4 target independently of the global and cross lists.
rd::Groups selfTarget(const rd::Scene &s, const Mesh &m, const std::vector<float> &p, const rd::Gold &g) {
    rd::Gold self;
    for (bool ee : {false, true}) {
        rd::Set pairs;
        for (auto key : (ee ? g.validEe : g.validVt)) {
            uint32_t x = key >> 32, y = uint32_t(key);
            if (!(ee ? rd::crossEe(s, m, x, y) : rd::crossVt(s, m, x, y)))
                pairs.insert(key);
        }
        rd::rank(s, m, p, pairs, ee, self);
    }
    return std::move(self.global);
}

void score(const rd::Scene &s, int reps) {
    validate(s);
    Mesh mesh(s.rest.data(), s.body.size(), s.faces.data(), s.faces.size() / 3);
    // Hold the reference for one trajectory. Reuse across all methods.
    std::vector<rd::Gold> gold;
    std::vector<rd::Groups> self;
    for (int t = 0; t < s.steps; ++t) {
        auto p = s.frame(t);
        gold.push_back(rd::evaluate(s, mesh, p));
        self.push_back(selfTarget(s, mesh, p, gold.back()));
    }
    const auto &selfGroups = self;
    for (auto &backend : backends)
        for (auto &mode : modes) {
            Detector d(s, mesh, backend, mode);
            for (int r = 0; r < reps; ++r) {
                if (r)
                    d.reset();
                for (int t = 0; t < s.steps; ++t) {
                    d.step(s.frame(t), true);
                    const auto &g = gold[t];
                    for (bool ee : {false, true}) {
                        auto out = d.pairs(ee);
                        auto &valid = ee ? g.validEe : g.validVt;
                        size_t extra = 0;
                        for (auto key : out)
                            extra += !valid.count(key);
                        std::cout << s.name << ',' << s.reversed << ',' << backend << ',' << mode << ',' << r
                                  << ',' << t << ',' << (ee ? "ee" : "vt") << ',' << out.size() << ','
                                  << extra;
                        for (auto group : {&g.global, &g.cross, &selfGroups[t]}) {
                            auto c = rd::score(ee ? group->eeCrit : group->vtCrit, out);
                            std::cout << ',' << c.hit << ',' << c.slots;
                        }
                        auto c = rd::scoreAll(ee ? g.crossCritEe : g.crossCritVt, out);
                        std::cout << ',' << c.hit << ',' << c.slots << '\n';
                    }
                }
                std::cout.flush();
            }
        }
}

struct Stamp {
    cudaEvent_t event;
    Stamp() { check(cudaEventCreate(&event)); }
    ~Stamp() { cudaEventDestroy(event); }
};

// GPU-resident replay with fixed input address for Meshlet graph reuse.
// Device copies precede the start event. The stop event follows both lanes.
void timing(const rd::Scene &s, int reps) {
    validate(s);
    Mesh mesh(s.rest.data(), s.body.size(), s.faces.data(), s.faces.size() / 3);
    size_t width = s.rest.size(), bytes = width * sizeof(float);
    Buffer<float> frames(width * s.steps);
    for (int t = 0; t < s.steps; ++t)
        check(cudaMemcpy(frames.data + t * width, s.frame(t).data(), bytes, cudaMemcpyHostToDevice));
    check(cudaDeviceSynchronize());
    std::vector<Stamp> start(s.steps), stop(s.steps);
    for (auto &backend : backends) {
        std::vector<std::unique_ptr<Detector>> det;
        std::vector<size_t> allocated;
        for (auto &mode : modes) {
            size_t base = liveBytes();
            auto d = std::make_unique<Detector>(s, mesh, backend, mode);
            d->step(s.rest);
            size_t delta = liveBytes() - base;
            if (delta <= bytes + 8 * (d->first.nv + d->first.ne) + 8)
                throw std::runtime_error("allocation tracking missing");
            allocated.push_back(delta);
            det.push_back(std::move(d));
        }
        for (int r = -1; r < reps; ++r)
            for (size_t j = 0; j < modes.size(); ++j) {
                size_t i = (r + 1 + (r % 2 == 0 ? j : modes.size() - 1 - j)) % modes.size();
                auto &d = *det[i];
                d.reset();
                for (int t = 0; t < s.steps; ++t) {
                    check(cudaMemcpyAsync(d.input.data, frames.data + t * width, bytes,
                                          cudaMemcpyDeviceToDevice, d.lane));
                    check(cudaEventRecord(start[t].event, d.lane));
                    d.submit();
                    check(cudaEventRecord(stop[t].event, d.lane));
                }
                check(cudaStreamSynchronize(d.lane));
                if (r < 0)
                    continue;
                double ms = 0;
                for (int t = 4; t < s.steps; ++t) {
                    float elapsed;
                    check(cudaEventElapsedTime(&elapsed, start[t].event, stop[t].event));
                    ms += elapsed;
                }
                std::cout << s.name << ',' << s.reversed << ',' << backend << ',' << modes[i] << ',' << r
                          << ',' << allocated[i] << ',' << ms * 1000 / (s.steps - 4) << std::endl;
            }
    }
}

int main(int argc, char **argv) try {
    std::cout << std::setprecision(10);
    if (argc != 4)
        throw std::runtime_error("expected grasp|score|time repeats case");
    string what = argv[1];
    int reps = std::stoi(argv[2]);
    int size = std::stoi(argv[3]);
    if (reps < 1)
        return 2;
    if (what == "grasp") {
        if (size && (size < 6 || size > 40 || size % 2))
            return 2;
        std::cout << "n,backend,mode,rep,pad_hit,pad_total,block_hit,block_total,release_N,peak_mm,"
                     "penetration_mm\n";
        if (size > 0)
            grasp(size, reps);
        else
            for (int i : {10, 12, 14, 16, 18})
                grasp(i, reps);
    } else if (what == "score" || what == "time") {
        if (size < 0 || size > 6)
            return 2;
        if (what == "time")
            std::cout << "scene,reverse,backend,mode,rep,bytes,us\n";
        else
            std::cout << "scene,reverse,backend,mode,rep,frame,type,emitted,outside,global_hit,global_total,"
                         "cross_hit,cross_total,self_hit,self_total,all_hit,all_total\n";
        int id = 0;
        for (bool reverse : {false, true})
            for (auto &s : rd::makeScenes(24, 48, reverse)) {
                ++id;
                if (!size || size == id)
                    (what == "time" ? timing : score)(s, reps);
            }
    } else
        return 2;
    if (liveBytes())
        throw std::runtime_error("unfreed device buffers");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
