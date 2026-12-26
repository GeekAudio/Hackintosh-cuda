#include "sdpa_device.h"
#include "matmul_override.cuh"
#include "diagonal_band_mask.cuh"
#include "pointwise_abi.h"
#include "fp8_convert.cuh"

DEVICE float max_value(float a, float b) {
  float result;
  asm("max.NaN.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
  return result;
}

DEVICE float log2_value(float value) {
  float result;
  asm("lg2.approx.f32 %0, %1;" : "=f"(result) : "f"(value));
  return result;
}

DEVICE float reduce(float value, float *scratch, bool maximum) {
  const unsigned lane = threadIdx.x;
  scratch[lane] = value;
  __syncthreads();
  for (unsigned step = NVK_CUDNN_SDPA_THREADS / 2; step; step >>= 1) {
    if (lane < step)
      scratch[lane] = maximum ? max_value(scratch[lane], scratch[lane + step])
                              : scratch[lane] + scratch[lane + step];
    __syncthreads();
  }
  const float result = scratch[0];
  __syncthreads();
  return result;
}

DEVICE int32_t cache_block(const nvk_cudnn_sdpa_page_table &table, uint64_t batch, unsigned token) {
  const unsigned page = token / table.block_size;
  const uint64_t index = batch * table.batch_stride + page * table.page_stride;
  const int32_t block = ((const int32_t *)table.address)[index];
  return block >= 0 && (uint32_t)block < table.block_count ? block : -1;
}

DEVICE uint64_t cache_row(const nvk_cudnn_sdpa_forward_params &p, unsigned tensor,
                          const nvk_cudnn_sdpa_page_table &table, uint64_t batch,
                          unsigned head, unsigned token) {
  if (!table.address)
    return row_offset(p, tensor, batch, head, token);
  const int32_t block = cache_block(table, batch, token);
  if (block < 0)
    return UINT64_MAX;
  return row_offset(p, tensor, (uint32_t)block, head, token % table.block_size);
}

template<bool Paged>
DEVICE void sdpa_forward_impl(
    const nvk_cudnn_sdpa_forward_params &p,
    const nvk_cudnn_sdpa_bias_tensor *bias,
    const nvk_cudnn_sdpa_forward_sink_params *sink,
    const nvk_cudnn_sdpa_forward_paged_params *pages) {
  __attribute__((shared)) float scratch[NVK_CUDNN_SDPA_THREADS];
  __attribute__((shared)) float probabilities[NVK_CUDNN_SDPA_THREADS];
  __attribute__((shared)) uint64_t value_rows[NVK_CUDNN_SDPA_THREADS];
  const unsigned lane = threadIdx.x;
  const unsigned column = blockIdx.y * NVK_CUDNN_SDPA_THREADS + lane;
  const unsigned row = blockIdx.x;
  const unsigned query = row % p.query_length;
  const unsigned head = row / p.query_length % p.query_heads;
  const uint64_t batch = row / p.query_length / p.query_heads;
  const unsigned key_head = head / (p.query_heads / p.key_heads);
  const unsigned value_head = head / (p.query_heads / p.value_heads);
  const KeyRange keys = key_range(p, batch, query);
  const uint64_t first = keys.first, last = keys.last;
  const float scale = attention_scale(p);
  const DropoutRng rng = dropout_rng(p.dropout);
  dump_dropout(p, rng, batch, head, query, row);
  const uint64_t q_offset = row_offset(p, NVK_SDPA_Q, batch, head, query);
  const bool has_sink = sink && sink->sink_address;
  const float sink_value = has_sink
      ? ((const float *)sink->sink_address)[head * sink->sink_head_stride]
      : -__builtin_inff();
  float row_max = sink_value;
  float row_sum = has_sink ? 1.0f : 0.0f;
  float weighted_value = 0.0f;

  // Merge each tile into the same softmax normalization. Shared storage
  // stays constant as the key sequence grows.
  for (uint64_t tile = first; tile < last; tile += NVK_CUDNN_SDPA_THREADS) {
    const uint64_t token = tile + lane;
    float score = -__builtin_inff();
    bool active = token < last;
    uint64_t offset = 0;
    if (active) {
      if constexpr (Paged) {
        offset = cache_row(p, NVK_SDPA_K, pages->k, batch, key_head, (unsigned)token);
        const uint64_t v = cache_row(p, NVK_SDPA_V, pages->v, batch, value_head, (unsigned)token);
        active = offset != UINT64_MAX && v != UINT64_MAX;
        value_rows[lane] = active ? v : UINT64_MAX;
      } else {
        offset = row_offset(p, NVK_SDPA_K, batch, key_head, (unsigned)token);
      }
    }
    if (active) {
      score = 0.0f;
      for (unsigned d = 0; d < p.qk_depth; ++d) {
        const float q = load_value(p.addresses[NVK_SDPA_Q],
            q_offset + d * p.strides[NVK_SDPA_Q][3], p.types[NVK_SDPA_Q]);
        const float k = load_value(p.addresses[NVK_SDPA_K],
            offset + d * p.strides[NVK_SDPA_K][3], p.types[NVK_SDPA_K]);
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(score) : "f"(q), "f"(k));
      }
      score *= scale;
      if (bias && bias->address) {
        const uint64_t bias_offset = batch * bias->strides[0] +
            head * bias->strides[1] + query * bias->strides[2] +
            token * bias->strides[3];
        score += load_value(bias->address, bias_offset, bias->type);
      }
    }
    const float tile_max = reduce(score, scratch, true);
    const float new_max = max_value(row_max, tile_max);
    const bool empty_row = new_max == -__builtin_inff();
    const float previous_weight = row_sum == 0.0f ? 0.0f : exp_value(row_max - new_max);
    const float weight = active && !empty_row ? exp_value(score - new_max) : 0.0f;
    probabilities[lane] = token < last && dropout_keep(rng, (uint64_t)row * p.kv_length + token)
        ? weight * rng.inverse_keep : 0.0f;
    row_sum = row_sum * previous_weight + reduce(weight, scratch, false);
    row_max = new_max;

    if (column < p.value_depth) {
      weighted_value *= previous_weight;
      for (unsigned i = 0; i < NVK_CUDNN_SDPA_THREADS && tile + i < last; ++i) {
        if constexpr (Paged) {
          if (value_rows[i] == UINT64_MAX)
            continue;
        }
        if ((p.dropout.seed_address || (bias && bias->address)) && probabilities[i] == 0.0f)
          continue;
        const uint64_t offset = Paged ? value_rows[i] :
            row_offset(p, NVK_SDPA_V, batch, value_head, (unsigned)(tile + i));
        const float v = load_value(p.addresses[NVK_SDPA_V],
            offset + column * p.strides[NVK_SDPA_V][3], p.types[NVK_SDPA_V]);
        const float probability = probabilities[i];
        asm("fma.rn.f32 %0, %1, %2, %0;"
            : "+f"(weighted_value) : "f"(probability), "f"(v));
      }
    }
    __syncthreads();
  }

  if (column < p.value_depth) {
    const uint64_t offset = row_offset(p, NVK_SDPA_O, batch, head, query);
    const float value = first >= last || row_sum == 0.0f
        ? 0.0f : weighted_value / row_sum;
    store_value(p.addresses[NVK_SDPA_O], offset + column * p.strides[NVK_SDPA_O][3],
                p.types[NVK_SDPA_O], value);
  }
  if (column == 0) {
    if (p.addresses[NVK_SDPA_STATS]) {
      const float log_sum = log2_value(row_sum);
      const float stats = p.stats_log2 ? row_max * 1.4426950408889634f + log_sum
                                      : row_max + log_sum * 0.6931471805599453f;
      ((float *)p.addresses[NVK_SDPA_STATS])[row_offset(p, NVK_SDPA_STATS, batch, head, query)] = stats;
    }
    if (p.addresses[NVK_SDPA_MAX])
      ((float *)p.addresses[NVK_SDPA_MAX])[row_offset(p, NVK_SDPA_MAX, batch, head, query)] = row_max;
    if (p.addresses[NVK_SDPA_SUM_EXP])
      ((float *)p.addresses[NVK_SDPA_SUM_EXP])[row_offset(p, NVK_SDPA_SUM_EXP, batch, head, query)] = row_sum;
  }
}

/* Fuse the inference-only Frontend QK, softmax and PV chain. Keep the
 * explicit graph's FP32 dot-product order, increasing-key sum, and rounding
 * of probabilities to the declared intermediate storage before PV. */
extern "C" __global__ void nvk_cudnn_sdpa_composite_v1(nvk_cudnn_sdpa_composite_params args) {
  const auto &p = args.base.base;
  const auto &bias = args.base.bias;
  __attribute__((shared)) float scores[NVK_CUDNN_SDPA_COMPOSITE_MAX_KEYS];
  __attribute__((shared)) float scratch[NVK_CUDNN_SDPA_THREADS];
  __attribute__((shared)) float denominator;
  const unsigned lane = threadIdx.x;
  const unsigned query = blockIdx.x % p.query_length;
  const unsigned head = blockIdx.x / p.query_length % p.query_heads;
  const uint64_t batch = blockIdx.x / p.query_length / p.query_heads;
  const unsigned kh = head / (p.query_heads / p.key_heads);
  const unsigned vh = head / (p.query_heads / p.value_heads);
  const uint64_t q = row_offset(p, NVK_SDPA_Q, batch, head, query);
  const float scale = attention_scale(p);
  float maximum = -__builtin_inff();
  for (unsigned key = lane; key < p.kv_length; key += NVK_CUDNN_SDPA_THREADS) {
    float score = args.fill;
    if (!args.causal || key <= query) {
      const uint64_t k = row_offset(p, NVK_SDPA_K, batch, kh, key);
      score = 0.0f;
      for (unsigned d = 0; d < p.qk_depth; ++d) {
        float a = load_value(p.addresses[NVK_SDPA_Q], q + d * p.strides[NVK_SDPA_Q][3],
                             p.types[NVK_SDPA_Q]);
        float b = load_value(p.addresses[NVK_SDPA_K], k + d * p.strides[NVK_SDPA_K][3],
                             p.types[NVK_SDPA_K]);
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(score) : "f"(a), "f"(b));
      }
      score *= scale;
      if (bias.address) {
        const uint64_t pos = batch * bias.strides[0] + head * bias.strides[1] +
                             query * bias.strides[2] + key * bias.strides[3];
        score += load_value(bias.address, pos, bias.type);
      }
    }
    scores[key] = score;
    maximum = max_value(maximum, score);
  }
  maximum = reduce(maximum, scratch, true);
  for (unsigned key = lane; key < p.kv_length; key += NVK_CUDNN_SDPA_THREADS) {
    float weight = 0.0f;
    if (maximum != -__builtin_inff()) {
      const float exponent = (scores[key] - maximum) * 1.4426950408889634f;
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(weight) : "f"(exponent));
    }
    scores[key] = weight;
  }
  __syncthreads();
  if (lane == 0) {
    float sum = 0.0f;
    for (unsigned key = 0; key < p.kv_length; ++key)
      sum += scores[key];
    denominator = sum;
  }
  __syncthreads();
  for (unsigned key = lane; key < p.kv_length; key += NVK_CUDNN_SDPA_THREADS) {
    float prob = 0.0f;
    if (denominator != 0.0f)
      asm("div.rn.f32 %0, %1, %2;" : "=f"(prob) : "f"(scores[key]), "f"(denominator));
    uint16_t bits;
    if (p.types[NVK_SDPA_V] == 2) {
      asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(prob));
      asm("cvt.f32.f16 %0, %1;" : "=f"(prob) : "h"(bits));
    } else {
      asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(prob));
      asm("cvt.f32.bf16 %0, %1;" : "=f"(prob) : "h"(bits));
    }
    scores[key] = prob;
  }
  __syncthreads();
  if (lane < p.value_depth) {
    float value = 0.0f;
    for (unsigned key = 0; key < p.kv_length; ++key) {
      const uint64_t v = row_offset(p, NVK_SDPA_V, batch, vh, key);
      float b = load_value(p.addresses[NVK_SDPA_V], v + lane * p.strides[NVK_SDPA_V][3],
                           p.types[NVK_SDPA_V]);
      asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(value) : "f"(scores[key]), "f"(b));
    }
    const uint64_t out = row_offset(p, NVK_SDPA_O, batch, head, query);
    store_value(p.addresses[NVK_SDPA_O], out + lane * p.strides[NVK_SDPA_O][3],
                p.types[NVK_SDPA_O], value);
  }
}

DEVICE float fp8_scalar(uint64_t address) {
  return ((const float *)address)[0];
}

DEVICE float fp8_tensor_value(uint64_t address, uint64_t element,
                              uint32_t format) {
  const uint8_t encoded = ((const uint8_t *)address)[element];
  return nvk_cudnn_fp8_to_f32(encoded, format);
}

DEVICE void atomic_max_abs_fp32(uint64_t address, float value) {
  if (!address || value != value)
    return;
  union {
    float f;
    uint32_t u;
  } representation = {value};
  const uint32_t bits = representation.u & 0x7fffffffu;
  uint32_t previous;
  asm volatile("atom.global.max.u32 %0, [%1], %2;"
               : "=r"(previous) : "l"(address), "r"(bits));
}

DEVICE uint64_t fp8_key_row(const nvk_cudnn_sdpa_forward_fp8_params &p,
                            uint64_t batch, unsigned head, unsigned token) {
  if (!p.k.address)
    return row_offset(p.base, NVK_SDPA_K, batch, head, token);
  const int32_t block = cache_block(p.k, batch, token);
  if (block < 0)
    return UINT64_MAX;
  return row_offset(p.base, NVK_SDPA_K, (uint32_t)block, head,
                    token % p.k.block_size);
}

DEVICE uint64_t fp8_value_row(const nvk_cudnn_sdpa_forward_fp8_params &p,
                              uint64_t batch, unsigned head, unsigned token) {
  if (!p.v.address)
    return row_offset(p.base, NVK_SDPA_V, batch, head, token);
  const int32_t block = cache_block(p.v, batch, token);
  if (block < 0)
    return UINT64_MAX;
  return row_offset(p.base, NVK_SDPA_V, (uint32_t)block, head,
                    token % p.v.block_size);
}

template<bool Paged>
DEVICE void sdpa_fp8_forward_impl(
    const nvk_cudnn_sdpa_forward_fp8_params &p) {
  const nvk_cudnn_sdpa_forward_params &base = p.base;
  __attribute__((shared)) float scratch[NVK_CUDNN_SDPA_THREADS];
  __attribute__((shared)) float probabilities[NVK_CUDNN_SDPA_THREADS];
  const unsigned lane = threadIdx.x;
  const unsigned column = blockIdx.y * NVK_CUDNN_SDPA_THREADS + lane;
  const unsigned row = blockIdx.x;
  const unsigned query = row % base.query_length;
  const unsigned head = row / base.query_length % base.query_heads;
  const uint64_t batch = row / base.query_length / base.query_heads;
  const unsigned key_head = head / (base.query_heads / base.key_heads);
  const unsigned value_head = head / (base.query_heads / base.value_heads);
  const KeyRange keys = key_range(base, batch, query);
  const uint64_t first = keys.first, last = keys.last;
  const float attention_scale_value = attention_scale(base);
  const float descale_q = fp8_scalar(p.descale_q);
  const float descale_k = fp8_scalar(p.descale_k);
  const float descale_v = fp8_scalar(p.descale_v);
  const float descale_s = fp8_scalar(p.descale_s);
  const float scale_s = fp8_scalar(p.scale_s);
  const float scale_o = fp8_scalar(p.scale_o);
  const uint32_t format = p.format;
  const uint64_t q_offset = row_offset(base, NVK_SDPA_Q, batch, head, query);

  /* First pass computes stable row maximum and denominator in FP32. */
  float row_max = -__builtin_inff();
  float row_sum = 0.0f;
  for (uint64_t tile = first; tile < last; tile += NVK_CUDNN_SDPA_THREADS) {
    const uint64_t token = tile + lane;
    float score = -__builtin_inff();
    bool active = token < last;
    uint64_t key_offset = UINT64_MAX;
    if (active) {
      if constexpr (Paged) {
        key_offset = fp8_key_row(p, batch, key_head, (unsigned)token);
        const uint64_t value_offset =
            fp8_value_row(p, batch, value_head, (unsigned)token);
        active = key_offset != UINT64_MAX && value_offset != UINT64_MAX;
      } else {
        key_offset = row_offset(base, NVK_SDPA_K, batch, key_head,
                                (unsigned)token);
      }
    }
    if (active) {
      score = 0.0f;
      for (unsigned d = 0; d < base.qk_depth; ++d) {
        const float q = fp8_tensor_value(
            base.addresses[NVK_SDPA_Q],
            q_offset + d * base.strides[NVK_SDPA_Q][3], format);
        const float k = fp8_tensor_value(
            base.addresses[NVK_SDPA_K],
            key_offset + d * base.strides[NVK_SDPA_K][3], format);
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(score) : "f"(q), "f"(k));
      }
      score *= attention_scale_value;
      score *= descale_q;
      score *= descale_k;
    }
    const float tile_max = reduce(score, scratch, true);
    const float new_max = max_value(row_max, tile_max);
    const bool empty_row = new_max == -__builtin_inff();
    const float previous_weight =
        row_sum == 0.0f ? 0.0f : exp_value(row_max - new_max);
    const float weight = active && !empty_row
        ? exp_value(score - new_max) : 0.0f;
    row_sum = row_sum * previous_weight + reduce(weight, scratch, false);
    row_max = new_max;
    __syncthreads();
  }

  /* Recompute normalized scores after the final denominator is known. S is
   * quantized with scale_s and dequantized with descale_s before multiplying V. */
  float row_amax_s = 0.0f;
  float weighted_value = 0.0f;
  for (uint64_t tile = first; tile < last; tile += NVK_CUDNN_SDPA_THREADS) {
    const uint64_t token = tile + lane;
    float score = -__builtin_inff();
    bool active = token < last;
    uint64_t key_offset = UINT64_MAX;
    if (active) {
      if constexpr (Paged) {
        key_offset = fp8_key_row(p, batch, key_head, (unsigned)token);
        const uint64_t value_offset =
            fp8_value_row(p, batch, value_head, (unsigned)token);
        active = key_offset != UINT64_MAX && value_offset != UINT64_MAX;
      } else {
        key_offset = row_offset(base, NVK_SDPA_K, batch, key_head,
                                (unsigned)token);
      }
    }
    if (active) {
      score = 0.0f;
      for (unsigned d = 0; d < base.qk_depth; ++d) {
        const float q = fp8_tensor_value(
            base.addresses[NVK_SDPA_Q],
            q_offset + d * base.strides[NVK_SDPA_Q][3], format);
        const float k = fp8_tensor_value(
            base.addresses[NVK_SDPA_K],
            key_offset + d * base.strides[NVK_SDPA_K][3], format);
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(score) : "f"(q), "f"(k));
      }
      score *= attention_scale_value;
      score *= descale_q;
      score *= descale_k;
    }
    const bool empty_row = row_sum == 0.0f || row_max == -__builtin_inff();
    const float probability = active && !empty_row
        ? exp_value(score - row_max) / row_sum : 0.0f;
    probabilities[lane] = nvk_cudnn_fp8_to_f32(
        nvk_cudnn_f32_to_fp8(probability * scale_s, format), format);
    const float tile_amax = reduce(probability, scratch, true);
    row_amax_s = max_value(row_amax_s, tile_amax);
    if (p.amax_s && blockIdx.y == 0 && lane == 0)
      atomic_max_abs_fp32(p.amax_s, row_amax_s);

    if (column < base.value_depth) {
      for (unsigned i = 0;
           i < NVK_CUDNN_SDPA_THREADS && tile + i < last; ++i) {
        if (probabilities[i] == 0.0f)
          continue;
        const uint64_t value_offset = Paged
            ? fp8_value_row(p, batch, value_head, (unsigned)(tile + i))
            : row_offset(base, NVK_SDPA_V, batch, value_head,
                         (unsigned)(tile + i));
        if (value_offset == UINT64_MAX)
          continue;
        const float v = fp8_tensor_value(
            base.addresses[NVK_SDPA_V],
            value_offset + column * base.strides[NVK_SDPA_V][3],
            format);
        asm("fma.rn.f32 %0, %1, %2, %0;"
            : "+f"(weighted_value) : "f"(probabilities[i]), "f"(v));
      }
    }
    __syncthreads();
  }

  if (column < base.value_depth) {
    const uint64_t offset =
        row_offset(base, NVK_SDPA_O, batch, head, query) +
        column * base.strides[NVK_SDPA_O][3];
    const float value = row_sum == 0.0f
        ? 0.0f : weighted_value * descale_s * descale_v;
    atomic_max_abs_fp32(p.amax_o, value);
    ((uint8_t *)base.addresses[NVK_SDPA_O])[offset] =
        nvk_cudnn_f32_to_fp8(value * scale_o, format);
  }
  if (column == 0) {
    if (base.addresses[NVK_SDPA_STATS]) {
      const float log_sum = log2_value(row_sum);
      const float stats = base.stats_log2
          ? row_max * 1.4426950408889634f + log_sum
          : row_max + log_sum * 0.6931471805599453f;
      ((float *)base.addresses[NVK_SDPA_STATS])
          [row_offset(base, NVK_SDPA_STATS, batch, head, query)] = stats;
    }
    if (base.addresses[NVK_SDPA_MAX])
      ((float *)base.addresses[NVK_SDPA_MAX])
          [row_offset(base, NVK_SDPA_MAX, batch, head, query)] = row_max;
    if (base.addresses[NVK_SDPA_SUM_EXP])
      ((float *)base.addresses[NVK_SDPA_SUM_EXP])
          [row_offset(base, NVK_SDPA_SUM_EXP, batch, head, query)] = row_sum;
  }
}

extern "C" __global__ void
nvk_cudnn_sdpa_forward_fp8_v1(nvk_cudnn_sdpa_forward_fp8_params p) {
  const bool paged = p.k.address || p.v.address;
  if (paged)
    sdpa_fp8_forward_impl<true>(p);
  else
    sdpa_fp8_forward_impl<false>(p);
}

extern "C" __global__ void
nvk_cudnn_sdpa_forward(nvk_cudnn_sdpa_forward_params p) {
  sdpa_forward_impl<false>(p, nullptr, nullptr, nullptr);
}

extern "C" __global__ void
nvk_cudnn_sdpa_forward_bias_v1(nvk_cudnn_sdpa_forward_bias_params p) {
  sdpa_forward_impl<false>(p.base, &p.bias, nullptr, nullptr);
}

extern "C" __global__ void
nvk_cudnn_sdpa_forward_sink_v1(nvk_cudnn_sdpa_forward_sink_params p) {
  sdpa_forward_impl<false>(p.base.base, &p.base.bias, &p, nullptr);
}

extern "C" __global__ void
nvk_cudnn_sdpa_forward_paged_v1(nvk_cudnn_sdpa_forward_paged_params p) {
  sdpa_forward_impl<true>(p.base.base.base, &p.base.base.bias, &p.base, &p);
}

extern "C" __global__ void
nvk_cudnn_paged_cache_load(nvk_cudnn_paged_cache_load_params p) {
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < p.elements; i += step) {
    const unsigned d = i % p.depth;
    const uint64_t row = i / p.depth;
    const unsigned token = row % p.tokens;
    const uint64_t group = row / p.tokens;
    const unsigned head = group % p.heads;
    const uint64_t batch = group / p.heads;
    const unsigned valid = sequence_length(p.lengths, p.length_stride, p.length_type, batch, p.tokens, p.tokens);
    uint16_t bits = 0;
    if (token < valid) {
      const int32_t block = cache_block(p.table, batch, token);
      if (block >= 0) {
        const uint64_t source = (uint64_t)block * p.pool_strides[0] + head * p.pool_strides[1] +
            (token % p.table.block_size) * p.pool_strides[2] + d * p.pool_strides[3];
        bits = ((const uint16_t *)p.pool)[source];
      }
    }
    const uint64_t dest = batch * p.output_strides[0] + head * p.output_strides[1] +
        token * p.output_strides[2] + d * p.output_strides[3];
    ((uint16_t *)p.output)[dest] = bits;
  }
}

extern "C" __global__ void
nvk_cudnn_paged_cache_load_fp8(nvk_cudnn_paged_cache_load_fp8_params p) {
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
       i < p.elements; i += step) {
    const unsigned d = i % p.depth;
    const uint64_t row = i / p.depth;
    const unsigned token = row % p.tokens;
    const uint64_t group = row / p.tokens;
    const unsigned head = group % p.heads;
    const uint64_t batch = group / p.heads;
    const unsigned valid = sequence_length(p.lengths, p.length_stride,
        p.length_type, batch, p.tokens, p.tokens);
    uint8_t value = 0;
    if (token < valid) {
      const int32_t block = cache_block(p.table, batch, token);
      if (block >= 0) {
        const uint64_t source = (uint64_t)block * p.pool_strides[0] +
            head * p.pool_strides[1] +
            (token % p.table.block_size) * p.pool_strides[2] +
            d * p.pool_strides[3];
        value = ((const uint8_t *)p.pool)[source];
      }
    }
    const uint64_t dest = batch * p.output_strides[0] +
        head * p.output_strides[1] + token * p.output_strides[2] +
        d * p.output_strides[3];
    ((uint8_t *)p.output)[dest] = value;
  }
}
