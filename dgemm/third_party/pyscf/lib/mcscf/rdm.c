// Real spin-traced density matrices for the direct_spin1 CI layout.
// Each row block consists of a fixed intermediate string and a tile of
// strings on the other axis. Only the allowed pair columns are packed.
#include <omp.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

enum { ROWS = 96 };

// A band of eight rows stores all blocks through its diagonal, including
// the unused lanes of the diagonal block. Keep full strides for the shared
// symmetry-resolved output, which is consumed as a rectangular array.
static inline double *gram_row(double *gram, int ld, int row, int compact)
{
    int band = row & ~7;
    if (compact)
        return gram + band * (band + 8) / 2 + (row - band) * (band + 8);
    return gram + row * ld;
}

// Accumulate the lower triangle of panel^T panel. Padding the active columns
// to eight lanes keeps the edge blocks identical to internal blocks.
static void gram_update(double *restrict gram, const double *restrict panel, int ld, int rows,
                        int begin, int end, int compact)
{
#ifdef __AVX512F__
    for (int i = begin; i < end; i += 8) {
        int j = 0;
        for (; j + 24 <= i + 8; j += 24) {
            __m512d lo[8], mid[8], hi[8];
            for (int r = 0; r < 8; ++r)
                lo[r] = mid[r] = hi[r] = _mm512_setzero_pd();
            for (int k = 0; k < rows; ++k) {
                const double *row = panel + k * ld;
                __m512d a = _mm512_loadu_pd(row + j);
                __m512d b = _mm512_loadu_pd(row + j + 8);
                __m512d c = _mm512_loadu_pd(row + j + 16);
#pragma GCC unroll 8
                for (int r = 0; r < 8; ++r) {
                    __m512d x = _mm512_set1_pd(row[i + r]);
                    lo[r] = _mm512_fmadd_pd(x, a, lo[r]);
                    mid[r] = _mm512_fmadd_pd(x, b, mid[r]);
                    hi[r] = _mm512_fmadd_pd(x, c, hi[r]);
                }
            }
            for (int r = 0; r < 8; ++r) {
                double *dst = gram_row(gram, ld, i + r, compact) + j;
                _mm512_storeu_pd(dst, _mm512_add_pd(lo[r], _mm512_loadu_pd(dst)));
                _mm512_storeu_pd(dst + 8, _mm512_add_pd(mid[r], _mm512_loadu_pd(dst + 8)));
                _mm512_storeu_pd(dst + 16, _mm512_add_pd(hi[r], _mm512_loadu_pd(dst + 16)));
            }
        }
        for (; j <= i; j += 8) {
            __m512d acc[8];
            for (int r = 0; r < 8; ++r)
                acc[r] = _mm512_setzero_pd();
            for (int k = 0; k < rows; ++k) {
                const double *row = panel + k * ld;
                __m512d a = _mm512_loadu_pd(row + j);
#pragma GCC unroll 8
                for (int r = 0; r < 8; ++r)
                    acc[r] = _mm512_fmadd_pd(_mm512_set1_pd(row[i + r]), a, acc[r]);
            }
            for (int r = 0; r < 8; ++r) {
                double *dst = gram_row(gram, ld, i + r, compact) + j;
                _mm512_storeu_pd(dst, _mm512_add_pd(acc[r], _mm512_loadu_pd(dst)));
            }
        }
    }
#else
    for (int k = 0; k < rows; ++k) {
        const double *row = panel + k * ld;
        for (int i = begin; i < end; ++i) {
            double *dst = gram_row(gram, ld, i, compact);
#pragma omp simd
            for (int j = 0; j <= i; ++j)
                dst[j] += row[i] * row[j];
        }
    }
#endif
}

// A worker owns the entire compact triangle for its intermediate rows.
void pyscf_accumulate_gram(double *gram, const double *panel, int ld, int rows)
{
    gram_update(gram, panel, ld, rows, 0, ld, 1);
}

// Symmetry-resolved PySCF already supplies a bounded E_pq|CI> tile.
// Split the output rows so no thread-private Gram copy is required.
void pyscf_packed_gram(const double *panel, int ld, int rows, int threads, double *out)
{
#pragma omp parallel for num_threads(threads) schedule(static, 1)
    for (int i = 0; i < ld; i += 8) {
        memset(out + i * ld, 0, 8 * ld * sizeof(double));
        for (int k = 0; k < rows; k += ROWS) {
            int len = rows - k < ROWS ? rows - k : ROWS;
            gram_update(out, panel + k * ld, ld, len, i, i + 8, 0);
        }
    }
    for (int i = 0; i < ld; ++i)
        for (int j = 0; j < i; ++j)
            out[j * ld + i] = out[i * ld + j];
}

// A signed one-based address represents the beta source and fermionic
// phase. A missing source has address zero and contributes exactly zero.
static inline void gather_beta(double *dst, const double *src, const int *addr, int n)
{
    int j = 0;
#ifdef __AVX512F__
    for (; j + 8 <= n; j += 8) {
        __m256i code = _mm256_loadu_si256((const __m256i *)(addr + j));
        __m256i ix = _mm256_sub_epi32(_mm256_abs_epi32(code), _mm256_set1_epi32(1));
        __m512i sign = _mm512_cvtepi32_epi64(code);
        __mmask8 valid = _mm512_cmpneq_epi64_mask(sign, _mm512_setzero_si512());
        __m512d v = _mm512_mask_i32gather_pd(_mm512_setzero_pd(), valid, ix, src, 8);
        sign = _mm512_and_si512(sign, _mm512_set1_epi64(INT64_MIN));
        _mm512_storeu_pd(dst + j, _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(v), sign)));
    }
#endif
    for (; j < n; ++j) {
        int a = addr[j];
        dst[j] = a > 0 ? src[a - 1] : (a < 0 ? -src[-a - 1] : 0.);
    }
}

// Columns are (output pair or orbital, input string, phase). In a
// same-spin block the second axis is a spectator. For mixed spin each
// active alpha column is followed by all beta orbitals.
void pyscf_pair_gram_tri(const double *ci, int nb, int transpose, const int *links,
                         int count, int active, int rows, const int *beta, int orbitals,
                         int pairs, int threads, double *work, double *out)
{
    int width = active * orbitals;
    int ld = (width + 7) & ~7;
    int size = (pairs * (pairs + 1) / 2 + 7) & ~7;
    int gram_size = ld * (ld + 8) / 2;
    size_t stride = (size_t)size + gram_size + ROWS * ld;
#pragma omp parallel num_threads(threads)
    {
        double *local = work + stride * omp_get_thread_num();
        double *gram = local + size;
        double *panel = gram + gram_size;
        memset(local, 0, size * sizeof(double));
        memset(panel, 0, ROWS * ld * sizeof(double));
#pragma omp for schedule(static)
        for (int t = 0; t < count; ++t) {
            const int *tab = links + (size_t)t * active * 3;
            memset(gram, 0, gram_size * sizeof(double));
            for (int start = 0; start < rows; start += ROWS) {
                int len = rows - start < ROWS ? rows - start : ROWS;
                if (beta) {
                    for (int k = 0; k < len; ++k) {
                        const int *index = beta + (size_t)(start + k) * orbitals;
                        for (int a = 0; a < active; ++a)
                            gather_beta(panel + k * ld + a * orbitals,
                                        ci + (size_t)tab[3 * a + 1] * nb, index, orbitals);
                    }
                } else if (transpose) {
                    for (int k = 0; k < len; ++k) {
                        const double *src = ci + (size_t)(start + k) * nb;
                        for (int a = 0; a < active; ++a)
                            panel[k * ld + a] = src[tab[3 * a + 1]];
                    }
                } else {
                    for (int a = 0; a < active; ++a) {
                        const double *src = ci + (size_t)tab[3 * a + 1] * nb + start;
                        for (int k = 0; k < len; ++k)
                            panel[k * ld + a] = src[k];
                    }
                }
                gram_update(gram, panel, ld, len, 0, ld, 1);
            }
            // Signs on the fixed axis can be applied once, after contraction.
            for (int i = 0; i < width; ++i) {
                int a = 3 * (i / orbitals);
                int p = tab[a] * orbitals + i % orbitals;
                const double *row = gram_row(gram, ld, i, 1);
                for (int j = 0; j <= i; ++j) {
                    int b = 3 * (j / orbitals);
                    int q = tab[b] * orbitals + j % orbitals;
                    int hi = p > q ? p : q;
                    int lo = p > q ? q : p;
                    local[hi * (hi + 1) / 2 + lo] += tab[a + 2] * tab[b + 2] * row[j];
                }
            }
        }
        // Combine each lower row in thread order, then mirror it once.
        int team = omp_get_num_threads();
#pragma omp for schedule(static, 1)
        for (int i = 0; i < pairs; ++i) {
            double *dst = out + i * pairs;
            memset(dst, 0, (i + 1) * sizeof(double));
            for (int t = 0; t < team; ++t) {
                const double *part = work + stride * t + i * (i + 1) / 2;
#pragma omp simd
                for (int j = 0; j <= i; ++j)
                    dst[j] += part[j];
            }
            for (int j = 0; j < i; ++j)
                out[j * pairs + i] = dst[j];
        }
    }
}
