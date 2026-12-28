// A year of a whole portfolio, thousands of times: who leaves, in which month, and what that costs.
// 100,000 customers times 10,000 years are a billion draws, and that is why this part isn't written in Python.
#include <cmath>
#include <cstdint>
#include <omp.h>

namespace {
struct Random {  // splitmix64: small, fast, and one independent stream for every year
    std::uint64_t s;
    explicit Random(std::uint64_t seed) : s(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double open() { return (static_cast<double>(next() >> 11) + 0.5) * 0x1.0p-53; }  // never 0 and never 1
    double normal() { return std::sqrt(-2.0 * std::log(open())) * std::cos(6.283185307179586 * open()); }
};
}  // namespace

// hazard[o * kinds + c]: monthly hazard of kind c in opinion o (one draw from the posterior). kind[i]: which kind customer i is, in rising order.
// money[c]: margin of a month. left_over[k]: what one dollar a month is still worth when somebody leaves in month k (0 to 11).
// weather: standard deviation of the common factor. loss[y]: what the year y cost, went[y]: how many left.
extern "C" void years(const float* hazard, std::int64_t opinions, std::int64_t kinds, const std::int32_t* kind, std::int64_t customers, const float* money, const double* left_over,
                      std::int64_t months, double weather, std::int64_t count, std::uint64_t seed, double* loss, std::int64_t* went, std::int64_t threads) {
#pragma omp parallel for schedule(dynamic, 16) num_threads(static_cast<int>(threads))
    for (std::int64_t y = 0; y < count; ++y) {
        Random draw(seed + 0x5851f42d4c957f2dULL * static_cast<std::uint64_t>(y + 1));
        const float* today = hazard + kinds * static_cast<std::int64_t>(draw.next() % static_cast<std::uint64_t>(opinions));
        const double common = std::exp(weather * draw.normal() - 0.5 * weather * weather);  // one on average
        double lost = 0.0;
        std::int64_t gone = 0;
        for (std::int64_t i = 0; i < customers; ++i) {
            const double h = common * today[kind[i]];
            const double u = draw.open();
            if (u <= 1.0 - h * static_cast<double>(months)) continue;  // 1 - x <= exp(-x): surely still there, no logarithm needed
            const double month = -std::log(u) / h;
            if (month >= static_cast<double>(months)) continue;
            lost += money[kind[i]] * left_over[static_cast<std::int64_t>(month)];
            ++gone;
        }
        loss[y] = lost;
        went[y] = gone;
    }
}
