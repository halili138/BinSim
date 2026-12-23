// In-core equivalent of PySCF mcscf.mc_ao2mo.trans_e1_incore.
#include <omp.h>
#include <stddef.h>
#include <string.h>

#ifdef __AVX512F__
#include <immintrin.h>
#endif

static inline size_t triangle(size_t i)
{
    return i * (i + 1) / 2;
}

// In the half transform at least one index must be core or active.
static inline size_t pair(size_t p, size_t i, size_t nocc)
{
    if (p < i)
        return triangle(i) + p;
    return (p < nocc ? triangle(p) : triangle(nocc) + (p - nocc) * nocc) + i;
}

// Read a column of an s4 matrix, an s8 row, or a contiguous half-transform
// row. Keep the s4 orientation even for inputs without pair-exchange symmetry.
static inline void unpack(size_t n, const double *src, size_t stride, size_t q, double *mat)
{
    size_t k = 0;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j <= i; ++j, ++k) {
            double x = stride ? src[k * stride]
                              : src[k <= q ? triangle(q) + k : triangle(k) + q];
            mat[i * n + j] = x;
            mat[j * n + i] = x;
        }
}

// C = A B, with the upper triangle optional for a symmetric output.
// Each call is local to one OpenMP worker and uses no BLAS thread pool.
static void product(size_t rows, size_t n, size_t cols, const double *restrict a,
                    const double *restrict b, size_t ldb, double *restrict c, int lower)
{
    size_t i = 0;
#ifdef __AVX512F__
    for (; i + 8 <= rows; i += 8) {
        size_t end = lower && i + 8 < cols ? i + 8 : cols;
        for (size_t j = 0; j < end; j += 8) {
            __mmask8 mask = end - j >= 8 ? 0xff : (1u << (end - j)) - 1;
            __m512d sum[8] = {0};
            for (size_t k = 0; k < n; ++k) {
                __m512d x = _mm512_maskz_loadu_pd(mask, b + k * ldb + j);
#pragma GCC unroll 8
                for (size_t r = 0; r < 8; ++r)
                    sum[r] = _mm512_fmadd_pd(_mm512_set1_pd(a[(i + r) * n + k]), x, sum[r]);
            }
            for (size_t r = 0; r < 8; ++r)
                _mm512_mask_storeu_pd(c + (i + r) * cols + j, mask, sum[r]);
        }
    }
#endif
    for (; i < rows; ++i) {
        size_t end = lower && i + 1 < cols ? i + 1 : cols;
        double *dst = c + i * cols;
        memset(dst, 0, end * sizeof(double));
        for (size_t k = 0; k < n; ++k) {
            double x = a[i * n + k];
#pragma omp simd
            for (size_t j = 0; j < end; ++j)
                dst[j] += x * b[k * ldb + j];
        }
    }
}

// (pp|ii) and (pi|pi) only need a quadratic form of each packed AO pair.
static void diagonals(size_t n, const double *pp, const double *ii,
                      const double *jj, const double *kk, double *jout, double *kout)
{
    double j = 0, k = 0;
    for (size_t x = 0; x < n; ++x) {
        size_t off = triangle(x);
        double p = pp[x], i = ii[x];
#pragma omp simd reduction(+:j,k)
        for (size_t y = 0; y < x; ++y) {
            j += 2 * p * pp[y] * jj[off + y];
            k += (p * ii[y] + i * pp[y]) * kk[off + y];
        }
        j += p * p * jj[off + x];
        k += p * i * kk[off + x];
    }
    *jout = j;
    *kout = k;
}

void orbital_ao2mo(size_t n, size_t m, size_t nc, size_t na, int threads, int s8,
                   const double *eri, const double *mo, const double *mt, double *half,
                   double *work, double *jpc, double *kpc, double *ppaa, double *papa)
{
    const size_t no = nc + na, pairs = triangle(n);
#pragma omp parallel num_threads(threads)
    {
        double *mat = work + 2 * n * n * omp_get_thread_num();
        double *tmp = mat + n * n;

        // For each AO pair q transform the other pair. Store the unique
        // (p,i|q) rows directly, avoiding a full transpose and its buffer.
#pragma omp for schedule(static)
        for (size_t q = 0; q < pairs; ++q) {
            unpack(n, s8 ? eri : eri + q, s8 ? 0 : pairs, q, mat);
            product(n, n, no, mat, mo, m, tmp, 0);
            product(m, n, no, mt, tmp, no, mat, 1);
            size_t r = 0;
            for (size_t p = 0; p < m; ++p)
                for (size_t i = 0; i <= p && i < no; ++i)
                    half[r++ * pairs + q] = mat[p * no + i];
        }

        // (ab|pq) is also a row of papa. Compute it once, keep its lower
        // triangle in the now dead (ab|AO) row, and fill both papa rows.
        // The other (pa|qb) rows only require an active ket.
#pragma omp for schedule(dynamic, 1) nowait
        for (size_t t = 0; t < m * na; ++t) {
            size_t p = t / na, a = t % na;
            int active = nc <= p && p < no;
            if (active && p < nc + a)
                continue;
            double *row = half + pair(p, nc + a, no) * pairs;
            unpack(n, row, 1, 0, mat);
            double *dst = papa + t * m * na;
            if (!active) {
                product(n, n, na, mat, mo + nc, m, tmp, 0);
                product(m, n, na, mt, tmp, na, dst, 0);
            } else {
                product(n, n, m, mat, mo, m, tmp, 0);
                product(m, n, m, mt, tmp, m, mat, 1);
                for (size_t q = 0; q < m; ++q) {
                    memcpy(row + triangle(q), mat + q * m, (q + 1) * sizeof(double));
                    for (size_t b = 0; b < na; ++b)
                        dst[q * na + b] = q >= nc + b ? mat[q * m + nc + b]
                                                      : mat[(nc + b) * m + q];
                }
                if (p != nc + a)
                    memcpy(papa + ((nc + a) * na + p - nc) * m * na,
                           dst, m * na * sizeof(double));
            }
        }

        // These core rows are disjoint from the active-active rows above.
#pragma omp for schedule(static)
        for (size_t t = 0; t < m * nc; ++t) {
            size_t p = t / nc, i = t % nc;
            diagonals(n, mt + p * n, mt + i * n, half + pair(i, i, no) * pairs,
                      half + pair(p, i, no) * pairs, jpc + t, kpc + t);
        }

        // Write contiguous ppaa blocks after all (ab|pq) rows are ready.
#pragma omp for schedule(static)
        for (size_t pq = 0; pq < m * m; ++pq) {
            size_t p = pq / m, q = pq % m;
            size_t r = p >= q ? triangle(p) + q : triangle(q) + p;
            double *dst = ppaa + pq * na * na;
            for (size_t a = 0; a < na; ++a) {
                const double *src = half + pair(nc + a, nc, no) * pairs + r;
                for (size_t b = 0; b < a; ++b)
                    dst[a * na + b] = dst[b * na + a] = src[b * pairs];
                dst[a * na + a] = src[a * pairs];
            }
        }
    }
}
