#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>

static inline bool ggml_cpu_is_htp_tiled_tensor(const struct ggml_tensor * t) {
    if (!t || !t->buffer) {
        return false;
    }
    const char * bname = ggml_backend_buffer_name(t->buffer);
    if (!bname || bname[0] != 'H' || bname[1] != 'T' || bname[2] != 'P') {
        return false;
    }
    // HTP_TENSOR_TILED = (1U << 1) in ggml-hexagon/htp/htp-ops.h
    return (((uintptr_t) t->extra) & 2u) != 0;
}

static inline float htp_tiled_fp16_to_fp32(uint16_t h) {
    __fp16 f;
    memcpy(&f, &h, 2);
    return (float) f;
}

static inline float32x4_t htp_tiled_ue4m3_to_f32x4(const uint8_t * p) {
    // Bit-exact vector UE4M3 -> FP32 * 0.5f (zero LUT lookups, zero stack spills):
    //   u = x & 0x7F; u==0 or u==127 -> 0.0f
    //   u >= 8 (normal): fp32_bits = (u << 20) + (119u << 23)
    //   1 <= u <= 7 (subnormal): (float)u * (1.0f / 1024.0f)
    uint32_t raw;
    memcpy(&raw, p, 4);
    uint8x8_t  v8  = vreinterpret_u8_u32(vdup_n_u32(raw));
    uint32x4_t vu  = vandq_u32(vmovl_u16(vget_low_u16(vmovl_u8(v8))), vdupq_n_u32(0x7Fu));
    uint32x4_t m_norm = vcgeq_u32(vu, vdupq_n_u32(8u));
    uint32x4_t m_nan  = vceqq_u32(vu, vdupq_n_u32(127u));
    float32x4_t f_norm = vreinterpretq_f32_u32(vaddq_u32(vshlq_n_u32(vu, 20), vdupq_n_u32(119u << 23)));
    float32x4_t f_sub  = vmulq_n_f32(vcvtq_f32_u32(vu), 1.0f / 1024.0f);
    float32x4_t f_val  = vbslq_f32(m_norm, f_norm, f_sub);
    return vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(f_val), m_nan));
}

typedef struct {
    int8_t qs[32];
    float  d;
} htp_act_q8_32;

static inline void htp_tiled_quantize_act_q8(const void * src_row, enum ggml_type src_type, htp_act_q8_32 * out, int64_t K) {
    const int64_t nb = (K + 31) / 32;
    if (src_type == GGML_TYPE_F32 && (K & 31) == 0) {
        const float * fp = (const float *) src_row;
        for (int64_t b = 0; b < nb; b++) {
            const float * p = fp + b * 32;
            float32x4_t v0 = vld1q_f32(p +  0), v1 = vld1q_f32(p +  4);
            float32x4_t v2 = vld1q_f32(p +  8), v3 = vld1q_f32(p + 12);
            float32x4_t v4 = vld1q_f32(p + 16), v5 = vld1q_f32(p + 20);
            float32x4_t v6 = vld1q_f32(p + 24), v7 = vld1q_f32(p + 28);
            float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)), vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
            float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)), vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)));
            float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
            float d  = amax / 127.0f;
            float id = d ? 1.0f / d : 0.0f;
            out[b].d = d;
            float32x4_t vid = vdupq_n_f32(id);
            int16x8_t q01 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v0, vid))),
                                         vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v1, vid))));
            int16x8_t q23 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v2, vid))),
                                         vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v3, vid))));
            int16x8_t q45 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v4, vid))),
                                         vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v5, vid))));
            int16x8_t q67 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v6, vid))),
                                         vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v7, vid))));
            vst1q_s8(out[b].qs +  0, vcombine_s8(vqmovn_s16(q01), vqmovn_s16(q23)));
            vst1q_s8(out[b].qs + 16, vcombine_s8(vqmovn_s16(q45), vqmovn_s16(q67)));
        }
        return;
    }
    for (int64_t b = 0; b < nb; b++) {
        float tmp[32];
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            int64_t k = b * 32 + i;
            float v = 0.0f;
            if (k < K) {
                if (src_type == GGML_TYPE_F32) {
                    v = ((const float *) src_row)[k];
                } else if (src_type == GGML_TYPE_F16) {
                    v = htp_tiled_fp16_to_fp32(((const uint16_t *) src_row)[k]);
                } else {
                    v = GGML_BF16_TO_FP32(((const ggml_bf16_t *) src_row)[k]);
                }
            }
            tmp[i] = v;
            float a = fabsf(v);
            if (a > amax) amax = a;
        }
        float d  = amax / 127.0f;
        float id = d ? 1.0f / d : 0.0f;
        out[b].d = d;
        for (int i = 0; i < 32; i++) {
            int q = (int) lrintf(tmp[i] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out[b].qs[i] = (int8_t) q;
        }
    }
}

static inline void htp_tiled_store_32_scaled(float * dst_base, int64_t ct, int64_t N, const float32x4_t acc[8], float scale) {
    const int64_t r_base = ct * 32;
    const float32x4_t vs = vdupq_n_f32(scale);
    if (r_base + 32 <= N) {
        for (int g = 0; g < 8; g++) {
            vst1q_f32(dst_base + r_base + g * 4, vmulq_f32(acc[g], vs));
        }
    } else {
        float tmp[32];
        for (int g = 0; g < 8; g++) vst1q_f32(tmp + g * 4, vmulq_f32(acc[g], vs));
        const int64_t rem = N - r_base;
        for (int64_t i = 0; i < rem; i++) dst_base[r_base + i] = tmp[i];
    }
}

static inline void htp_tiled_dot_ct_q8_0(
        const uint8_t * ct_ptr, const htp_act_q8_32 * aq,
        float * dst_base, int64_t ct, int64_t N, int64_t n_k_tiles, float out_scale) {
    float32x4_t acc[8];
    for (int g = 0; g < 8; g++) acc[g] = vdupq_n_f32(0.0f);

    for (int64_t kt = 0; kt < n_k_tiles; kt++) {
        const uint8_t  * tile  = ct_ptr + (size_t) kt * 1088;
        if (kt + 2 < n_k_tiles) {
            __builtin_prefetch(tile + 2176, 0, 0);
            __builtin_prefetch(tile + 2176 + 512, 0, 0);
        }
        const uint32_t * a4    = (const uint32_t *) aq[kt].qs;
        const float32x4_t vda  = vdupq_n_f32(aq[kt].d);
        const __fp16   * d_ptr = (const __fp16 *) (tile + 1024);

        const int8x16_t va0 = vreinterpretq_s8_u32(vdupq_n_u32(a4[0]));
        const int8x16_t va1 = vreinterpretq_s8_u32(vdupq_n_u32(a4[1]));
        const int8x16_t va2 = vreinterpretq_s8_u32(vdupq_n_u32(a4[2]));
        const int8x16_t va3 = vreinterpretq_s8_u32(vdupq_n_u32(a4[3]));
        const int8x16_t va4 = vreinterpretq_s8_u32(vdupq_n_u32(a4[4]));
        const int8x16_t va5 = vreinterpretq_s8_u32(vdupq_n_u32(a4[5]));
        const int8x16_t va6 = vreinterpretq_s8_u32(vdupq_n_u32(a4[6]));
        const int8x16_t va7 = vreinterpretq_s8_u32(vdupq_n_u32(a4[7]));

        for (int g = 0; g < 8; g++) {
            const int off = g * 16;
            int32x4_t s = vdupq_n_s32(0);
            s = vdotq_s32(s, vld1q_s8((const int8_t *) (tile + 0 * 128 + off)), va0);
            s = vdotq_s32(s, vld1q_s8((const int8_t *) (tile + 1 * 128 + off)), va1);
            s = vdotq_s32(s, vld1q_s8((const int8_t *) (tile + 2 * 128 + off)), va2);
            s = vdotq_s32(s, vld1q_s8((const int8_t *) (tile + 3 * 128 + off)), va3);
            s = vdotq_s32(s, vld1q_s8((const int8_t *) (tile + 4 * 128 + off)), va4);
            s = vdotq_s32(s, vld1q_s8((const int8_t *) (tile + 5 * 128 + off)), va5);
            s = vdotq_s32(s, vld1q_s8((const int8_t *) (tile + 6 * 128 + off)), va6);
            s = vdotq_s32(s, vld1q_s8((const int8_t *) (tile + 7 * 128 + off)), va7);

            float32x4_t vd = vmulq_f32(vcvt_f32_f16(vld1_f16(d_ptr + g * 4)), vda);
            acc[g] = vmlaq_f32(acc[g], vcvtq_f32_s32(s), vd);
        }
    }
    htp_tiled_store_32_scaled(dst_base, ct, N, acc, out_scale);
}

static inline void htp_tiled_dot_ct_nvfp4(
        const uint8_t * ct_ptr, const htp_act_q8_32 * aq,
        float * dst_base, int64_t ct, int64_t N, int64_t n_k_tiles, float out_scale) {
    static const int8_t kvalues_mxfp4[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    const int8x16_t  v_lut  = vld1q_s8(kvalues_mxfp4);
    const uint8x16_t v_mask = vdupq_n_u8(0x0F);

    float32x4_t acc[8];
    for (int g = 0; g < 8; g++) acc[g] = vdupq_n_f32(0.0f);

    for (int64_t kt = 0; kt < n_k_tiles; kt++) {
        const uint8_t  * tile   = ct_ptr + (size_t) kt * 576;
        if (kt + 2 < n_k_tiles) {
            __builtin_prefetch(tile + 1152, 0, 0);
            __builtin_prefetch(tile + 1152 + 256, 0, 0);
        }
        const uint32_t * a4     = (const uint32_t *) aq[kt].qs;
        const float      da     = aq[kt].d;
        const uint8_t  * d0_ptr = tile + 512;
        const uint8_t  * d1_ptr = tile + 544;

        const int8x16_t va0 = vreinterpretq_s8_u32(vdupq_n_u32(a4[0]));
        const int8x16_t va1 = vreinterpretq_s8_u32(vdupq_n_u32(a4[1]));
        const int8x16_t va2 = vreinterpretq_s8_u32(vdupq_n_u32(a4[2]));
        const int8x16_t va3 = vreinterpretq_s8_u32(vdupq_n_u32(a4[3]));
        const int8x16_t va4 = vreinterpretq_s8_u32(vdupq_n_u32(a4[4]));
        const int8x16_t va5 = vreinterpretq_s8_u32(vdupq_n_u32(a4[5]));
        const int8x16_t va6 = vreinterpretq_s8_u32(vdupq_n_u32(a4[6]));
        const int8x16_t va7 = vreinterpretq_s8_u32(vdupq_n_u32(a4[7]));
        const float32x4_t vda = vdupq_n_f32(da);

        for (int g = 0; g < 8; g++) {
            const int off = g * 16;
            uint8x16_t b0 = vld1q_u8(tile + 0 * 128 + off);
            uint8x16_t b1 = vld1q_u8(tile + 1 * 128 + off);
            int32x4_t s0 = vdupq_n_s32(0);
            s0 = vdotq_s32(s0, vqtbl1q_s8(v_lut, vandq_u8(b0, v_mask)), va0);
            s0 = vdotq_s32(s0, vqtbl1q_s8(v_lut, vshrq_n_u8(b0, 4)),    va1);
            s0 = vdotq_s32(s0, vqtbl1q_s8(v_lut, vandq_u8(b1, v_mask)), va2);
            s0 = vdotq_s32(s0, vqtbl1q_s8(v_lut, vshrq_n_u8(b1, 4)),    va3);

            uint8x16_t b2 = vld1q_u8(tile + 2 * 128 + off);
            uint8x16_t b3 = vld1q_u8(tile + 3 * 128 + off);
            int32x4_t s1 = vdupq_n_s32(0);
            s1 = vdotq_s32(s1, vqtbl1q_s8(v_lut, vandq_u8(b2, v_mask)), va4);
            s1 = vdotq_s32(s1, vqtbl1q_s8(v_lut, vshrq_n_u8(b2, 4)),    va5);
            s1 = vdotq_s32(s1, vqtbl1q_s8(v_lut, vandq_u8(b3, v_mask)), va6);
            s1 = vdotq_s32(s1, vqtbl1q_s8(v_lut, vshrq_n_u8(b3, 4)),    va7);

            const int r0 = g * 4;
            float32x4_t vd0 = htp_tiled_ue4m3_to_f32x4(d0_ptr + r0);
            float32x4_t vd1 = htp_tiled_ue4m3_to_f32x4(d1_ptr + r0);
            float32x4_t t = vmlaq_f32(vmulq_f32(vcvtq_f32_s32(s0), vd0),
                                      vcvtq_f32_s32(s1), vd1);
            acc[g] = vmlaq_f32(acc[g], t, vda);
        }
    }
    htp_tiled_store_32_scaled(dst_base, ct, N, acc, out_scale);
}

static inline void htp_tiled_dot_ct_f16(
        const uint8_t * ct_ptr, const void * act_row, enum ggml_type act_type,
        float * dst_base, int64_t ct, int64_t K, int64_t N, int64_t n_k_tiles, float out_scale) {
    float32x4_t acc[8];
    for (int g = 0; g < 8; g++) acc[g] = vdupq_n_f32(0.0f);

    for (int64_t kt = 0; kt < n_k_tiles; kt++) {
        const __fp16 * tile = (const __fp16 *) (ct_ptr + (size_t) kt * 2048);
        if (kt + 1 < n_k_tiles) {
            __builtin_prefetch(ct_ptr + (size_t) (kt + 1) * 2048, 0, 0);
            __builtin_prefetch(ct_ptr + (size_t) (kt + 1) * 2048 + 1024, 0, 0);
        }
        float a_buf[32];
        const float * a_ptr;
        if (act_type == GGML_TYPE_F32 && kt * 32 + 32 <= K) {
            a_ptr = ((const float *) act_row) + kt * 32;
        } else {
            for (int i = 0; i < 32; i++) {
                int64_t c = kt * 32 + i;
                float v = 0.0f;
                if (c < K) {
                    v = (act_type == GGML_TYPE_F32) ? ((const float *) act_row)[c]
                      : (act_type == GGML_TYPE_F16) ? htp_tiled_fp16_to_fp32(((const uint16_t *) act_row)[c])
                                                    : GGML_BF16_TO_FP32(((const ggml_bf16_t *) act_row)[c]);
                }
                a_buf[i] = v;
            }
            a_ptr = a_buf;
        }
        for (int cp = 0; cp < 16; cp++) {
            const float a0 = a_ptr[cp * 2 + 0];
            const float a1 = a_ptr[cp * 2 + 1];
            const __fp16 * p = tile + cp * 64;
            for (int g = 0; g < 8; g++) {
                float16x4x2_t w = vld2_f16(p + g * 8);
                acc[g] = vmlaq_n_f32(acc[g], vcvt_f32_f16(w.val[0]), a0);
                acc[g] = vmlaq_n_f32(acc[g], vcvt_f32_f16(w.val[1]), a1);
            }
        }
    }
    htp_tiled_store_32_scaled(dst_base, ct, N, acc, out_scale);
}

static inline void htp_tiled_dot_ct_q4_0(
        const uint8_t * ct_ptr, const htp_act_q8_32 * aq,
        float * dst_base, int64_t ct, int64_t N, int64_t n_k_tiles, float out_scale) {
    const uint8x16_t v_mask = vdupq_n_u8(0x0F);
    const int8x16_t  v_8    = vdupq_n_s8(8);

    float32x4_t acc[8];
    for (int g = 0; g < 8; g++) acc[g] = vdupq_n_f32(0.0f);

    for (int64_t kt = 0; kt < n_k_tiles; kt++) {
        const uint8_t  * tile  = ct_ptr + (size_t) kt * 576;
        if (kt + 2 < n_k_tiles) {
            __builtin_prefetch(tile + 1152, 0, 0);
            __builtin_prefetch(tile + 1152 + 256, 0, 0);
        }
        const uint32_t * a4    = (const uint32_t *) aq[kt].qs;
        const float32x4_t vda  = vdupq_n_f32(aq[kt].d);
        const __fp16   * d_ptr = (const __fp16 *) (tile + 512);

        const int8x16_t va0 = vreinterpretq_s8_u32(vdupq_n_u32(a4[0]));
        const int8x16_t va1 = vreinterpretq_s8_u32(vdupq_n_u32(a4[1]));
        const int8x16_t va2 = vreinterpretq_s8_u32(vdupq_n_u32(a4[2]));
        const int8x16_t va3 = vreinterpretq_s8_u32(vdupq_n_u32(a4[3]));
        const int8x16_t va4 = vreinterpretq_s8_u32(vdupq_n_u32(a4[4]));
        const int8x16_t va5 = vreinterpretq_s8_u32(vdupq_n_u32(a4[5]));
        const int8x16_t va6 = vreinterpretq_s8_u32(vdupq_n_u32(a4[6]));
        const int8x16_t va7 = vreinterpretq_s8_u32(vdupq_n_u32(a4[7]));

        for (int g = 0; g < 8; g++) {
            const int off = g * 16;
            uint8x16_t b0 = vld1q_u8(tile + 0 * 128 + off);
            uint8x16_t b1 = vld1q_u8(tile + 1 * 128 + off);
            uint8x16_t b2 = vld1q_u8(tile + 2 * 128 + off);
            uint8x16_t b3 = vld1q_u8(tile + 3 * 128 + off);
            int32x4_t s = vdupq_n_s32(0);
            s = vdotq_s32(s, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b0, v_mask)), v_8), va0);
            s = vdotq_s32(s, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)),    v_8), va1);
            s = vdotq_s32(s, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b1, v_mask)), v_8), va2);
            s = vdotq_s32(s, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)),    v_8), va3);
            s = vdotq_s32(s, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b2, v_mask)), v_8), va4);
            s = vdotq_s32(s, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b2, 4)),    v_8), va5);
            s = vdotq_s32(s, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b3, v_mask)), v_8), va6);
            s = vdotq_s32(s, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b3, 4)),    v_8), va7);

            float32x4_t vd = vmulq_f32(vcvt_f32_f16(vld1_f16(d_ptr + g * 4)), vda);
            acc[g] = vmlaq_f32(acc[g], vcvtq_f32_s32(s), vd);
        }
    }
    htp_tiled_store_32_scaled(dst_base, ct, N, acc, out_scale);
}

static inline void htp_tiled_dot_ct_q2_k(
        const uint8_t * ct_ptr, const htp_act_q8_32 * aq,
        float * dst_base, int64_t ct, int64_t N, int64_t n_k_tiles, float out_scale) {
    const uint8x16_t v_mask2 = vdupq_n_u8(0x03);
    float32x4_t acc[8];
    for (int g = 0; g < 8; g++) acc[g] = vdupq_n_f32(0.0f);

    const int64_t n_sb = n_k_tiles / 8;
    for (int64_t sb = 0; sb < n_sb; sb++) {
        const uint8_t * sb_ptr = ct_ptr + (size_t) (sb * 8) * 336;
        if (sb + 1 < n_sb) {
            __builtin_prefetch(sb_ptr + 8 * 336, 0, 0);
            __builtin_prefetch(sb_ptr + 8 * 336 + 1024, 0, 0);
        }
        float32x4_t vd[8], vndm[8];
        for (int t = 0; t < 4; t++) {
            const __fp16 * d_p  = (const __fp16 *) (sb_ptr + (size_t) t * 336 + 320);
            const __fp16 * dm_p = (const __fp16 *) (sb_ptr + (size_t) (t + 4) * 336 + 320);
            vd[t * 2 + 0]   = vcvt_f32_f16(vld1_f16(d_p  + 0));
            vd[t * 2 + 1]   = vcvt_f32_f16(vld1_f16(d_p  + 4));
            vndm[t * 2 + 0] = vcvt_f32_f16(vld1_f16(dm_p + 0));
            vndm[t * 2 + 1] = vcvt_f32_f16(vld1_f16(dm_p + 4));
        }

        for (int kt_l = 0; kt_l < 8; kt_l++) {
            const uint8_t  * tile = sb_ptr + (size_t) kt_l * 336;
            const int64_t    kt   = sb * 8 + kt_l;
            const uint32_t * a4   = (const uint32_t *) aq[kt].qs;
            const float32x4_t vda = vdupq_n_f32(aq[kt].d);

            // Sum of 16 quantized activations for each sub-block
            int8x16_t a_lo = vld1q_s8(aq[kt].qs + 0);
            int8x16_t a_hi = vld1q_s8(aq[kt].qs + 16);
            const float32x4_t vsa0 = vdupq_n_f32((float) vaddlvq_s8(a_lo));
            const float32x4_t vsa1 = vdupq_n_f32((float) vaddlvq_s8(a_hi));

            const int8x16_t va0 = vreinterpretq_s8_u32(vdupq_n_u32(a4[0]));
            const int8x16_t va1 = vreinterpretq_s8_u32(vdupq_n_u32(a4[1]));
            const int8x16_t va2 = vreinterpretq_s8_u32(vdupq_n_u32(a4[2]));
            const int8x16_t va3 = vreinterpretq_s8_u32(vdupq_n_u32(a4[3]));
            const int8x16_t va4 = vreinterpretq_s8_u32(vdupq_n_u32(a4[4]));
            const int8x16_t va5 = vreinterpretq_s8_u32(vdupq_n_u32(a4[5]));
            const int8x16_t va6 = vreinterpretq_s8_u32(vdupq_n_u32(a4[6]));
            const int8x16_t va7 = vreinterpretq_s8_u32(vdupq_n_u32(a4[7]));

            const uint8_t * sc0_ptr = tile + 256;
            const uint8_t * sc1_ptr = tile + 288;

            for (int g = 0; g < 8; g++) {
                const int off = g * 16;
                uint8x16_t p0 = vld1q_u8(tile +   0 + off);
                uint8x16_t p1 = vld1q_u8(tile + 128 + off);

                int32x4_t s0 = vdupq_n_s32(0);
                s0 = vdotq_s32(s0, vreinterpretq_s8_u8(vandq_u8(p0, v_mask2)),                 va0);
                s0 = vdotq_s32(s0, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p0, 2), v_mask2)),  va1);
                s0 = vdotq_s32(s0, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p0, 4), v_mask2)),  va2);
                s0 = vdotq_s32(s0, vreinterpretq_s8_u8(vshrq_n_u8(p0, 6)),                     va3);

                int32x4_t s1 = vdupq_n_s32(0);
                s1 = vdotq_s32(s1, vreinterpretq_s8_u8(vandq_u8(p1, v_mask2)),                 va4);
                s1 = vdotq_s32(s1, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p1, 2), v_mask2)),  va5);
                s1 = vdotq_s32(s1, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p1, 4), v_mask2)),  va6);
                s1 = vdotq_s32(s1, vreinterpretq_s8_u8(vshrq_n_u8(p1, 6)),                     va7);

                uint32_t raw0, raw1;
                memcpy(&raw0, sc0_ptr + g * 4, 4);
                memcpy(&raw1, sc1_ptr + g * 4, 4);
                uint32x4_t u0 = vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(raw0)))));
                uint32x4_t u1 = vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(raw1)))));
                float32x4_t sc0 = vcvtq_f32_u32(vandq_u32(u0, vdupq_n_u32(0xFu)));
                float32x4_t m0  = vcvtq_f32_u32(vshrq_n_u32(u0, 4));
                float32x4_t sc1 = vcvtq_f32_u32(vandq_u32(u1, vdupq_n_u32(0xFu)));
                float32x4_t m1  = vcvtq_f32_u32(vshrq_n_u32(u1, 4));

                float32x4_t t_q = vmlaq_f32(vmulq_f32(vcvtq_f32_s32(s0), sc0), vcvtq_f32_s32(s1), sc1);
                float32x4_t t_m = vmlaq_f32(vmulq_f32(vsa0, m0), vsa1, m1);
                float32x4_t res = vmlaq_f32(vmulq_f32(t_q, vd[g]), t_m, vndm[g]);
                acc[g] = vmlaq_f32(acc[g], res, vda);
            }
        }
    }
    htp_tiled_store_32_scaled(dst_base, ct, N, acc, out_scale);
}

static inline size_t htp_tiled_tile_bytes(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:  return 1088;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_NVFP4: return 576;
        case GGML_TYPE_Q2_K:  return 336;
        case GGML_TYPE_F16:
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:  return 2048;
        default:              return 0;
    }
}

static bool ggml_compute_forward_mul_mat_htp_tiled(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const size_t tile_sz = htp_tiled_tile_bytes(src0->type);
    if (tile_sz == 0) return false;

    const int64_t K           = src0->ne[0];
    const int64_t N           = src0->ne[1];
    const int64_t n_k_tiles   = (K + 31) / 32;
    const int64_t n_col_tiles = (N + 31) / 32;
    const size_t  ct_bytes    = (size_t) n_k_tiles * tile_sz;
    const size_t  slice_bytes = (size_t) n_col_tiles * ct_bytes;

    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    const int64_t r2   = ne12 / src0->ne[2];
    const int64_t r3   = ne13 / src0->ne[3];

    const int64_t total_cols = ne11 * ne12 * ne13;
    const int64_t total_work = total_cols * n_col_tiles;
    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t w_per = (total_work + nth - 1) / nth;
    const int64_t w0    = (int64_t) ith * w_per;
    const int64_t w1    = (w0 + w_per < total_work) ? (w0 + w_per) : total_work;

    htp_act_q8_32 aq_stack[512];
    int64_t cached_col = -1;

    const uint8_t * w_base = (const uint8_t *) src0->data;
    const bool is_q_dot = (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_Q2_K);

    for (int64_t w = w0; w < w1; w++) {
        const int64_t col = w / n_col_tiles;
        const int64_t ct  = w % n_col_tiles;

        const int64_t i11 = col % ne11;
        const int64_t tmp = col / ne11;
        const int64_t i12 = tmp % ne12;
        const int64_t i13 = tmp / ne12;

        const int64_t i02 = i12 / r2;
        const int64_t i03 = i13 / r3;
        const int64_t slice = i03 * src0->ne[2] + i02;

        const void * act_row = (const uint8_t *) src1->data + i11 * src1->nb[1] + i12 * src1->nb[2] + i13 * src1->nb[3];
        if (is_q_dot && col != cached_col) {
            htp_tiled_quantize_act_q8(act_row, src1->type, aq_stack, K);
            cached_col = col;
        }

        const uint8_t * ct_ptr = w_base + (size_t) slice * slice_bytes + (size_t) ct * ct_bytes;
        float * dst_row = (float *) ((uint8_t *) dst->data + i11 * dst->nb[1] + i12 * dst->nb[2] + i13 * dst->nb[3]);

        if (src0->type == GGML_TYPE_Q8_0) {
            htp_tiled_dot_ct_q8_0(ct_ptr, aq_stack, dst_row, ct, N, n_k_tiles, 1.0f);
        } else if (src0->type == GGML_TYPE_Q4_0) {
            htp_tiled_dot_ct_q4_0(ct_ptr, aq_stack, dst_row, ct, N, n_k_tiles, 1.0f);
        } else if (src0->type == GGML_TYPE_NVFP4) {
            htp_tiled_dot_ct_nvfp4(ct_ptr, aq_stack, dst_row, ct, N, n_k_tiles, 1.0f);
        } else if (src0->type == GGML_TYPE_Q2_K) {
            htp_tiled_dot_ct_q2_k(ct_ptr, aq_stack, dst_row, ct, N, n_k_tiles, 1.0f);
        } else {
            htp_tiled_dot_ct_f16(ct_ptr, act_row, src1->type, dst_row, ct, K, N, n_k_tiles, 1.0f);
        }
    }
    return true;
}

static bool ggml_compute_forward_mul_mat_id_htp_tiled(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * src0  = dst->src[0];
    const struct ggml_tensor * src1  = dst->src[1];
    const struct ggml_tensor * ids   = dst->src[2];
    const struct ggml_tensor * scale = dst->src[3]; // per-expert weight scale (e.g. NVFP4)
    const size_t tile_sz = htp_tiled_tile_bytes(src0->type);
    if (tile_sz == 0) return false;

    const int64_t K           = src0->ne[0];
    const int64_t N           = src0->ne[1];
    const int64_t n_k_tiles   = (K + 31) / 32;
    const int64_t n_col_tiles = (N + 31) / 32;
    const size_t  ct_bytes    = (size_t) n_k_tiles * tile_sz;
    const size_t  exp_bytes   = (size_t) n_col_tiles * ct_bytes;

    const int64_t n_ids = ids->ne[0];
    const int64_t n_tok = ids->ne[1];
    const int64_t ne11  = src1->ne[1];

    const int64_t total_work = n_tok * n_ids * n_col_tiles;
    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t w_per = (total_work + nth - 1) / nth;
    const int64_t w0    = (int64_t) ith * w_per;
    const int64_t w1    = (w0 + w_per < total_work) ? (w0 + w_per) : total_work;

    htp_act_q8_32 aq_stack[512];
    int64_t cached_act_key = -1;

    const uint8_t * w_base = (const uint8_t *) src0->data;
    const float   * sc_f32 = (scale && scale->type == GGML_TYPE_F32) ? (const float *) scale->data : NULL;
    const int64_t   sc_ne0 = scale ? scale->ne[0] : 0;
    const bool is_q_dot = (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_Q2_K);

    for (int64_t w = w0; w < w1; w++) {
        const int64_t ct  = w % n_col_tiles;
        const int64_t tmp = w / n_col_tiles;
        const int64_t i1  = tmp % n_ids;
        const int64_t i2  = tmp / n_ids;

        const int32_t eid = *(const int32_t *) ((const uint8_t *) ids->data + i1 * ids->nb[0] + i2 * ids->nb[1]);
        float * dst_row = (float *) ((uint8_t *) dst->data + i1 * dst->nb[1] + i2 * dst->nb[2]);
        if (eid < 0 || eid >= src0->ne[2]) {
            const int64_t r_base = ct * 32;
            const int64_t rem = (r_base + 32 <= N) ? 32 : (N - r_base);
            memset(dst_row + r_base, 0, (size_t) rem * sizeof(float));
            continue;
        }

        const float exp_sc = sc_f32 ? ((sc_ne0 == 1) ? sc_f32[0] : sc_f32[eid]) : 1.0f;

        const int64_t ir1     = i1 % ne11;
        const int64_t act_key = i2 * ne11 + ir1;
        const void  * act_row = (const uint8_t *) src1->data + ir1 * src1->nb[1] + i2 * src1->nb[2];
        if (is_q_dot && act_key != cached_act_key) {
            htp_tiled_quantize_act_q8(act_row, src1->type, aq_stack, K);
            cached_act_key = act_key;
        }

        const uint8_t * ct_ptr = w_base + (size_t) eid * exp_bytes + (size_t) ct * ct_bytes;
        if (src0->type == GGML_TYPE_Q8_0) {
            htp_tiled_dot_ct_q8_0(ct_ptr, aq_stack, dst_row, ct, N, n_k_tiles, exp_sc);
        } else if (src0->type == GGML_TYPE_Q4_0) {
            htp_tiled_dot_ct_q4_0(ct_ptr, aq_stack, dst_row, ct, N, n_k_tiles, exp_sc);
        } else if (src0->type == GGML_TYPE_NVFP4) {
            htp_tiled_dot_ct_nvfp4(ct_ptr, aq_stack, dst_row, ct, N, n_k_tiles, exp_sc);
        } else if (src0->type == GGML_TYPE_Q2_K) {
            htp_tiled_dot_ct_q2_k(ct_ptr, aq_stack, dst_row, ct, N, n_k_tiles, exp_sc);
        } else {
            htp_tiled_dot_ct_f16(ct_ptr, act_row, src1->type, dst_row, ct, K, N, n_k_tiles, exp_sc);
        }
    }
    return true;
}

static bool ggml_compute_forward_mul_mat_htp_tiled_grouped(
        const struct ggml_compute_params * params,
        struct ggml_tensor * const * dsts,
        int n_group) {
    const struct ggml_tensor * src1 = dsts[0]->src[1];
    const int64_t K = dsts[0]->src[0]->ne[0];
    const int64_t n_k_tiles = (K + 31) / 32;
    if (n_k_tiles > 512) return false;

    int64_t offsets[9];
    offsets[0] = 0;
    for (int m = 0; m < n_group; m++) {
        offsets[m + 1] = offsets[m] + (dsts[m]->src[0]->ne[1] + 31) / 32;
    }
    const int64_t total_work = offsets[n_group];
    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t w_per = (total_work + nth - 1) / nth;
    const int64_t w0 = (int64_t) ith * w_per;
    const int64_t w1 = (w0 + w_per < total_work) ? (w0 + w_per) : total_work;
    if (w0 >= w1) return true;

    htp_act_q8_32 aq_stack[512];
    htp_tiled_quantize_act_q8(src1->data, src1->type, aq_stack, K);

    int m = 0;
    for (int64_t w = w0; w < w1; w++) {
        while (w >= offsets[m + 1]) m++;
        const int64_t ct = w - offsets[m];
        const struct ggml_tensor * s0 = dsts[m]->src[0];
        const size_t tile_sz = htp_tiled_tile_bytes(s0->type);
        const uint8_t * ct_ptr = (const uint8_t *) s0->data + (size_t) ct * (size_t) n_k_tiles * tile_sz;
        float * dst_row = (float *) dsts[m]->data;
        const int64_t N = s0->ne[1];
        if (s0->type == GGML_TYPE_Q4_0) {
            htp_tiled_dot_ct_q4_0(ct_ptr, aq_stack, dst_row, ct, N, n_k_tiles, 1.0f);
        } else if (s0->type == GGML_TYPE_Q8_0) {
            htp_tiled_dot_ct_q8_0(ct_ptr, aq_stack, dst_row, ct, N, n_k_tiles, 1.0f);
        } else if (s0->type == GGML_TYPE_NVFP4) {
            htp_tiled_dot_ct_nvfp4(ct_ptr, aq_stack, dst_row, ct, N, n_k_tiles, 1.0f);
        } else if (s0->type == GGML_TYPE_Q2_K) {
            htp_tiled_dot_ct_q2_k(ct_ptr, aq_stack, dst_row, ct, N, n_k_tiles, 1.0f);
        }
    }
    return true;
}

#else
static inline bool ggml_cpu_is_htp_tiled_tensor(const struct ggml_tensor * t) { (void) t; return false; }
static inline bool ggml_compute_forward_mul_mat_htp_tiled(const struct ggml_compute_params * p, struct ggml_tensor * d) { (void) p; (void) d; return false; }
static inline bool ggml_compute_forward_mul_mat_id_htp_tiled(const struct ggml_compute_params * p, struct ggml_tensor * d) { (void) p; (void) d; return false; }
static inline bool ggml_compute_forward_mul_mat_htp_tiled_grouped(const struct ggml_compute_params * p, struct ggml_tensor * const * d, int n) { (void) p; (void) d; (void) n; return false; }
#endif
