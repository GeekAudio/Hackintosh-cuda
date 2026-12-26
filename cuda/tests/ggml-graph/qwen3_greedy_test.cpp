// Differential check for the pinned llama.cpp greedy selection rule.
#include "qwen3_greedy.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

static int checked = 0;
static void check(const float *row, int length) {
    int expected = 0;
    for (int i = 1; i < length; ++i)
        if (row[i] > row[expected]) expected = i;
    const int result = qwen3_greedy_id(row, length);
    if (result != expected) {
        std::fprintf(stderr, "length %d: expected %d, got %d\n", length, expected, result);
        std::exit(1);
    }
    ++checked;
}

int main() {
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    std::mt19937 random(1268);
    for (int n : {1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 151936}) {
        for (int offset = 0; offset < 4; ++offset) {
            std::vector<float> storage(n + offset, -inf);
            float *row = storage.data() + offset;
            check(row, n);
            for (int round = 0; round < 24; ++round) {
                for (int i = 0; i < n; ++i)
                    row[i] = float(int(random() % 257) - 128);
                check(row, n);
                row[n - 1] = row[n / 2] = inf;
                check(row, n);
                row[n / 3] = nan;
                check(row, n);
                row[0] = nan;
                check(row, n);
            }
            std::fill(row, row + n, -0.0f);
            row[n - 1] = 0.0f;
            check(row, n);
        }
    }
    std::printf("PASS %d greedy selection comparisons\n", checked);
}
