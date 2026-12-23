// Spin expectation for real PySCF direct_spin1 vectors. For m = |Ms|,
// <S^2> = m(m+1) ||CI||^2 + ||S+/- CI||^2 with the outward spin flip.
#include <stddef.h>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

enum { TILE = 512 };

static inline double squared_norm(const double *x, size_t n)
{
    size_t i = 0;
    double total = 0;
#ifdef __AVX512F__
    __m512d sum = _mm512_setzero_pd();
    for (; i + 8 <= n; i += 8) {
        __m512d v = _mm512_loadu_pd(x + i);
        sum = _mm512_fmadd_pd(v, v, sum);
    }
    total = _mm512_reduce_add_pd(sum);
#endif
    for (; i < n; ++i)
        total += x[i] * x[i];
    return total;
}

static inline void add_beta(double *restrict dst, const double *restrict src,
                            const int *map, int flip)
{
    int valid = map[0];
    if (!valid)
        return;
    int neg = map[1] ^ flip;
    const int *addr = map + 2;
#ifdef __AVX512F__
    __m512d v;
    // Inserting/removing the same bit preserves determinant order.
    // With eight valid lanes spanning seven indices, they are consecutive.
    if (valid == 255 && addr[7] - addr[0] == 7) {
        v = _mm512_loadu_pd(src + addr[0]);
    } else {
        __m256i ids = _mm256_loadu_si256((const __m256i *)addr);
        v = _mm512_mask_i32gather_pd(_mm512_setzero_pd(), valid, ids, src, 8);
    }
    v = _mm512_mask_sub_pd(v, neg, _mm512_setzero_pd(), v);
    _mm512_storeu_pd(dst, _mm512_add_pd(_mm512_loadu_pd(dst), v));
#else
    for (int i = 0; i < 8; ++i)
        if (valid & (1 << i))
            dst[i] += (neg & (1 << i)) ? -src[addr[i]] : src[addr[i]];
#endif
}

// One target spin-flip sector. A rectangular C1 vector has one sector
// and a constant row stride. Packed Abelian sectors use global alpha
// string addresses to index the 64-bit row-offset table instead.
typedef struct {
    size_t rows, blocks;
    const int *alpha, *beta;
} SpinBlock;

static inline double spin_norm(size_t n, size_t cols, const size_t *offset, int threads,
                               double spin_term, const double *ci, int nlinks,
                               int nsector, const SpinBlock *sectors)
{
    double ci2 = 0, flip2 = 0;
#pragma omp parallel num_threads(threads) reduction(+:ci2,flip2)
    {
        if (spin_term != 0) {
#pragma omp for schedule(static) nowait
            for (size_t i = 0; i < n; i += TILE)
                ci2 += squared_norm(ci + i, n - i < TILE ? n - i : TILE);
        }

        // Target tiles are independent. No atomic scatter or full CI scratch.
        for (int g = 0; g < nsector; ++g) {
            const SpinBlock *s = sectors + g;
            size_t blocks = s->blocks;
#pragma omp for collapse(2) schedule(static) nowait
            for (size_t a = 0; a < s->rows; ++a) {
                for (size_t start = 0; start < blocks; start += TILE / 8) {
                    size_t len = blocks - start < TILE / 8 ? blocks - start : TILE / 8;
                    double tile[TILE] = {0};
                    const int *link = s->alpha + 4 * a * nlinks;
                    for (int j = 0; j < nlinks; ++j, link += 4) {
                        // PySCF stores [cre, des, address, sign] with one zero field.
                        size_t orbital = link[0] + link[1];
                        size_t row = offset ? offset[link[2]] : (size_t)link[2] * cols;
                        const int *map = s->beta + 10 * (orbital * blocks + start);
                        int flip = link[3] < 0 ? 255 : 0;
                        for (size_t k = 0; k < len; ++k)
                            add_beta(tile + 8 * k, ci + row, map + 10 * k, flip);
                    }
                    flip2 += squared_norm(tile, 8 * len);
                }
            }
        }
    }
    return spin_term * ci2 + flip2;
}

double pyscf_spin_square(size_t n, size_t cols, int threads, double spin_term,
                         const double *ci, size_t rows, int nlinks,
                         const int *alpha, size_t blocks, const int *beta)
{
    SpinBlock sector = {rows, blocks, alpha, beta};
    return spin_norm(n, cols, NULL, threads, spin_term, ci, nlinks, 1, &sector);
}

double pyscf_packed_spin_square(size_t n, const size_t *offset, int threads, double spin_term,
                                const double *ci, int nlinks, int nsector, const SpinBlock *sectors)
{
    return spin_norm(n, 0, offset, threads, spin_term, ci, nlinks, nsector, sectors);
}
