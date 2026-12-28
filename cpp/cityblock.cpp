// The two loops in which the machine spends its time: how far apart two customers are, one question at a time, and how the hazard
// changes when one answer moves a little. Everything else is linear algebra and stays in Python.
#include <cmath>
#include <cstring>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

// distance[i, j] = sum over k of |x[i, k] - c[j, k]|. The answers are already multiplied by their weights
API void distances(const float* x, int n, const float* c, int m, int p, float* out, int threads) {
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < n; ++i) {
        const float* a = x + static_cast<long long>(i) * p;
        float* row = out + static_cast<long long>(i) * m;
        for (int j = 0; j < m; ++j) {
            const float* b = c + static_cast<long long>(j) * p;
            float sum = 0.0f;
            for (int k = 0; k < p; ++k) sum += std::fabs(a[k] - b[k]);
            row[j] = sum;
        }
    }
}

// slope[i, k] = - sum over j of pull[i, j] * sign(x[i, k] - c[j, k]), where pull is kernel times coefficient
API void slopes(const float* x, int n, const float* c, int m, int p, const float* pull, float* out, int threads) {
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < n; ++i) {
        const float* a = x + static_cast<long long>(i) * p;
        const float* w = pull + static_cast<long long>(i) * m;
        float* s = out + static_cast<long long>(i) * p;
        std::memset(s, 0, sizeof(float) * p);
        for (int j = 0; j < m; ++j) {
            const float* b = c + static_cast<long long>(j) * p;
            const float v = w[j];
            for (int k = 0; k < p; ++k) s[k] -= v * (static_cast<float>(a[k] > b[k]) - static_cast<float>(a[k] < b[k]));
        }
    }
}
