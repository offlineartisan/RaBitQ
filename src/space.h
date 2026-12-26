
#pragma once
#include <queue>
#include <vector>
#include <algorithm>
#include <iostream>
#include <map>
#include <immintrin.h>
#define PORTABLE_ALIGN32 __attribute__((aligned(32)))
#define PORTABLE_ALIGN64 __attribute__((aligned(64)))
#include "matrix.h"
#include "utils.h"
#include <random>


template <uint32_t D, uint32_t B>
class Space{
public:
    // ================================================================================================
    // ********************
    //   Binary Operation
    // ********************
    inline static uint32_t popcount(u_int64_t *d);
    inline static uint32_t ip_bin_bin(uint64_t * q, uint64_t * d);
    inline static uint32_t ip_byte_bin(uint64_t *q, uint64_t *d);
    inline static void     transpose_bin(uint8_t *q, uint64_t *tq);
    
    // ================================================================================================
    inline static void range(float* q, float* c, float &vl, float &vr);
    inline static void  quantize(uint8_t *result, float *q, float* c, float *u, float max_entry, float width, uint32_t & sum_q);
    inline static uint32_t sum(uint8_t* d);
    Space(){};
    ~Space(){};
};


// ==============================================================
// inner product between binary strings
// ==============================================================
template <uint32_t D, uint32_t B>
inline uint32_t Space<D, B>::ip_bin_bin(uint64_t * q, uint64_t * d){
    uint64_t ret = 0;
    for(int i = 0; i < B / 64; i ++){
        ret += __builtin_popcountll((*d) & (*q));
        q ++;
        d ++;
    }
    return ret;
}

// ==============================================================
// popcount (a.k.a, bitcount)
// ==============================================================
template <uint32_t D, uint32_t B>
inline uint32_t Space<D, B>::popcount(u_int64_t *d){
    uint64_t ret = 0;
    for(int i = 0; i < B / 64; i ++){
        ret += __builtin_popcountll((*d));
        d ++;
    }
    return ret;
}

// ==============================================================
// inner product between a decomposed byte string q 
// and a binary string d
// ==============================================================
template <uint32_t D, uint32_t B>
uint32_t Space<D, B>::ip_byte_bin(uint64_t *q, uint64_t *d){
    uint64_t ret = 0;
    for(int i = 0; i < B_QUERY; i++){
        ret += (ip_bin_bin(q, d) << i);
        q += (B / 64);
    }
    return ret;
}

// ==============================================================
// decompose the quantized query vector into B_q binary vector
// ==============================================================
template <uint32_t D, uint32_t B>
void Space<D, B>::transpose_bin(uint8_t *q, uint64_t *tq){
    for(int i=0;i<B;i+=32){
        __m256i v = _mm256_load_si256(reinterpret_cast<__m256i*>(q));
        v = _mm256_slli_epi32(v, (8-B_QUERY));
        for(int j=0;j<B_QUERY;j++){
            uint32_t v1 = _mm256_movemask_epi8(v);
            v1 = reverseBits(v1);
            tq[(B_QUERY - j - 1) * (B / 64) + i / 64] |= ((uint64_t)v1 << ((i / 32 % 2 == 0) ? 32:0));
            v = _mm256_slli_epi32(v, 1);
        }
        q += 32;
    }
}

// ==============================================================
// compute the min and max value of the entries of q
// ==============================================================
template <uint32_t D, uint32_t B>
void Space<D, B>::range(float* q, float* c, float& vl, float &vr){
    constexpr uint32_t num_blk32 = B >> 5;
    constexpr uint32_t rem8 = (B & 31u) >> 3;
    constexpr uint32_t tail = B & 7u;

    __m256 vmin0 = _mm256_set1_ps(+1e20f);
    __m256 vmax0 = _mm256_set1_ps(-1e20f);
    __m256 vmin1 = vmin0;
    __m256 vmax1 = vmax0;
    __m256 vmin2 = vmin0;
    __m256 vmax2 = vmax0;
    __m256 vmin3 = vmin0;
    __m256 vmax3 = vmax0;

    for(uint32_t i = 0; i < num_blk32; ++i){
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(q + 0),  _mm256_loadu_ps(c + 0));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(q + 8),  _mm256_loadu_ps(c + 8));
        __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(q + 16), _mm256_loadu_ps(c + 16));
        __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(q + 24), _mm256_loadu_ps(c + 24));
        vmin0 = _mm256_min_ps(vmin0, d0);
        vmax0 = _mm256_max_ps(vmax0, d0);
        vmin1 = _mm256_min_ps(vmin1, d1);
        vmax1 = _mm256_max_ps(vmax1, d1);
        vmin2 = _mm256_min_ps(vmin2, d2);
        vmax2 = _mm256_max_ps(vmax2, d2);
        vmin3 = _mm256_min_ps(vmin3, d3);
        vmax3 = _mm256_max_ps(vmax3, d3);
        q += 32;
        c += 32;
    }

    __m256 vmin = _mm256_min_ps(_mm256_min_ps(vmin0, vmin1), _mm256_min_ps(vmin2, vmin3));
    __m256 vmax = _mm256_max_ps(_mm256_max_ps(vmax0, vmax1), _mm256_max_ps(vmax2, vmax3));

    for(uint32_t i = 0; i < rem8; ++i){
        __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(q), _mm256_loadu_ps(c));
        vmin = _mm256_min_ps(vmin, diff);
        vmax = _mm256_max_ps(vmax, diff);
        q += 8;
        c += 8;
    }

    __m128 min4 = _mm_min_ps(_mm256_castps256_ps128(vmin), _mm256_extractf128_ps(vmin, 1));
    __m128 min2 = _mm_min_ps(min4, _mm_movehl_ps(min4, min4));
    __m128 min1 = _mm_min_ss(min2, _mm_shuffle_ps(min2, min2, 1));
    vl = _mm_cvtss_f32(min1);

    __m128 max4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    __m128 max2 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
    __m128 max1 = _mm_max_ss(max2, _mm_shuffle_ps(max2, max2, 1));
    vr = _mm_cvtss_f32(max1);

    for(uint32_t i = 0; i < tail; ++i){
        float tmp = (*q) - (*c);
        if(tmp < vl) vl = tmp;
        if(tmp > vr) vr = tmp;
        q ++;
        c ++;
    }
}

// ==============================================================
// quantize the query vector with uniform scalar quantization
// ==============================================================
template <uint32_t D, uint32_t B>
void Space<D, B>::quantize(uint8_t *result, float *q, float* c, float * u, float vl, float width, uint32_t &sum_q){
    float one_over_width = 1.0 / width;
    uint8_t *ptr_res = result;
    uint32_t sum = 0;
    for(int i=0;i<B;i++){
        (*ptr_res) = (uint8_t)((((*q) - (*c)) - vl) * one_over_width + (*u));
        sum += (*ptr_res);
        q ++;
        c ++;
        ptr_res ++;
        u ++;
    }
    sum_q = sum;  
}

// The implementation is based on https://github.com/nmslib/hnswlib/blob/master/hnswlib/space_ip.h
template<uint32_t L>
inline float sqr_dist(float *d, float *q) {
    constexpr uint32_t num_blk32 = L >> 5;
    constexpr uint32_t rem8 = (L & 31u) >> 3;
    constexpr uint32_t tail = L & 7u;

    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();

    for(uint32_t i = 0; i < num_blk32; ++i) {
        __m256 diff0 = _mm256_sub_ps(_mm256_loadu_ps(d + 0),  _mm256_loadu_ps(q + 0));
        __m256 diff1 = _mm256_sub_ps(_mm256_loadu_ps(d + 8),  _mm256_loadu_ps(q + 8));
        __m256 diff2 = _mm256_sub_ps(_mm256_loadu_ps(d + 16), _mm256_loadu_ps(q + 16));
        __m256 diff3 = _mm256_sub_ps(_mm256_loadu_ps(d + 24), _mm256_loadu_ps(q + 24));
#ifdef __FMA__
        sum0 = _mm256_fmadd_ps(diff0, diff0, sum0);
        sum1 = _mm256_fmadd_ps(diff1, diff1, sum1);
        sum2 = _mm256_fmadd_ps(diff2, diff2, sum2);
        sum3 = _mm256_fmadd_ps(diff3, diff3, sum3);
#else
        sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(diff0, diff0));
        sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(diff1, diff1));
        sum2 = _mm256_add_ps(sum2, _mm256_mul_ps(diff2, diff2));
        sum3 = _mm256_add_ps(sum3, _mm256_mul_ps(diff3, diff3));
#endif
        d += 32;
        q += 32;
    }

    __m256 sum = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));

    for(uint32_t i = 0; i < rem8; ++i) {
        __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(d), _mm256_loadu_ps(q));
#ifdef __FMA__
        sum = _mm256_fmadd_ps(diff, diff, sum);
#else
        sum = _mm256_add_ps(sum, _mm256_mul_ps(diff, diff));
#endif
        d += 8;
        q += 8;
    }

    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    float ret = _mm_cvtss_f32(s1);

    for(uint32_t i = 0; i < tail; ++i) {
        float tmp = (*q) - (*d);
        ret += tmp * tmp;
        d ++;
        q ++;
    }
    return ret;
}
