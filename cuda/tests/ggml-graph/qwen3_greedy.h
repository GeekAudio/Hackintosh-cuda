#pragma once

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

// Plain greedy sampling over a dense vocabulary. A strict comparison keeps
// the first ID on ties and matches scalar selection even for unordered values.
// The caller supplies a nonempty row after llama_get_logits_ith synchronizes.
static inline int qwen3_greedy_id(const float *row, int count) {
    int best = 0;
    int i = 0;
#if defined(__SSE2__)
    // Most blocks cannot change the maximum. Only scan contenders in order.
    __m128 threshold = _mm_set1_ps(row[best]);
    for (; i <= count - 16; i += 16) {
        const __m128 a = _mm_cmpgt_ps(_mm_loadu_ps(row + i), threshold);
        const __m128 b = _mm_cmpgt_ps(_mm_loadu_ps(row + i + 4), threshold);
        const __m128 c = _mm_cmpgt_ps(_mm_loadu_ps(row + i + 8), threshold);
        const __m128 d = _mm_cmpgt_ps(_mm_loadu_ps(row + i + 12), threshold);
        if (!_mm_movemask_ps(_mm_or_ps(_mm_or_ps(a, b), _mm_or_ps(c, d))))
            continue;
        for (int j = i; j < i + 16; ++j)
            if (row[j] > row[best]) best = j;
        threshold = _mm_set1_ps(row[best]);
    }
#endif
    for (; i < count; ++i)
        if (row[i] > row[best]) best = i;
    return best;
}
