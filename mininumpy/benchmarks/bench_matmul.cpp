#include "linalg.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace mininumpy;

namespace {
using Clock = std::chrono::steady_clock;
using Product = Tensor (*)(const Tensor&, const Tensor&);
constexpr int repetitions = 5;

Tensor input(std::size_t n, std::mt19937& rng) {
    std::vector<float> values(n * n);
    for (auto& value : values)
        value = (static_cast<int>(rng() % 17) - 8) * 0.125f;
    return Tensor({n,n}, values);
}

struct Measurement {
    Tensor result;
    double milliseconds;
};

Measurement measure(Product product, const Tensor& a, const Tensor& b) {
    const auto start = Clock::now();
    Tensor result = product(a,b);
    const auto stop = Clock::now();
    return {std::move(result), std::chrono::duration<double, std::milli>(stop - start).count()};
}

void compare(const Tensor& baseline, const Tensor& optimized, std::size_t n) {
    if (baseline.shape() != Shape{n,n} || optimized.shape() != Shape{n,n})
        throw std::runtime_error("expected square result with extent " + std::to_string(n));
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t c = 0; c < n; ++c) {
            const double a = baseline.at({r,c}), b = optimized.at({r,c});
            if (!std::isfinite(a) || !std::isfinite(b) ||
                std::abs(a-b) > 1e-5 + 1e-5 * std::max(std::abs(a),std::abs(b))) {
                throw std::runtime_error("mismatch at (" + std::to_string(r) + "," + std::to_string(c)
                    + ") baseline " + std::to_string(a) + ", optimized " + std::to_string(b));
            }
        }
    }
}

double median(std::vector<double> times) {
    std::sort(times.begin(),times.end());
    return times.at(times.size()/2);
}

void benchmark(std::size_t n) {
    std::mt19937 rng(107);
    const Tensor a = input(n,rng), b = input(n,rng);
    std::vector<double> baseline, optimized;
    for (int trial = 0; trial <= repetitions; ++trial) {
        const bool baseline_first = trial % 2 == 0;
        auto first = measure(baseline_first ? matmul : matmul_optimized, a, b);
        auto second = measure(baseline_first ? matmul_optimized : matmul, a, b);
        const auto& base = baseline_first ? first : second;
        const auto& opt = baseline_first ? second : first;
        compare(base.result, opt.result, n);
        if (trial > 0) {
            baseline.push_back(base.milliseconds);
            optimized.push_back(opt.milliseconds);
        }
    }
    const double base_ms = median(baseline), opt_ms = median(optimized);
    if (opt_ms <= 0 || base_ms <= 0) throw std::runtime_error("clock resolution insufficient");
    std::cout << n << "x" << n << "  " << repetitions << "  " << base_ms
              << "  " << opt_ms << "  " << base_ms/opt_ms << "x  MATCH\n";
}
} // namespace

int main() {
    std::cout << "Compiler " << MINI_COMPILER << " | configuration " << MINI_CONFIG
              << " | C++ " << __cplusplus << " | seed 107 | one warm-up per function\n"
              << "Size  Reps  Baseline median ms  Optimized median ms  Speedup  Comparison\n"
              << std::fixed << std::setprecision(4);
    for (std::size_t n : {32,64,128,256,512}) {
        try {
            benchmark(n);
        } catch (const NotImplemented& ex) {
            std::cerr << (ex.part == 5 ? "NOT IMPLEMENTED" : "BLOCKED")
                      << " at " << n << "x" << n << " by Part " << ex.part << " (" << ex.what() << ")\n";
            return 1;
        } catch (const std::exception& ex) {
            std::cerr << "FAIL at " << n << "x" << n << ": " << ex.what() << '\n';
            return 1;
        }
    }
}
