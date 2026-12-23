// Real restricted orbital contractions in PySCF mcscf.mc1step.
// Threads own output blocks. No nested OpenMP or threaded BLAS calls.
#include <omp.h>
#include <stddef.h>
#include <string.h>

#ifdef __AVX512F__
#include <immintrin.h>
#endif

enum { ROWS = 32, COLS = 24 };

static inline size_t smaller(size_t x, size_t y) { return x < y ? x : y; }

// C = A B. A may be transposed. B is either a strided
// matrix or a compact column panel shared by all MO blocks.
static inline void product(size_t m, size_t n, size_t k, const double *a,
                           size_t ar, size_t ac, const double *b, size_t br,
                           double *c, size_t cr)
{
    size_t i = 0;
#ifdef __AVX512F__
    for (; i + 8 <= m; i += 8) {
        size_t j = 0;
        for (; j + 24 <= n; j += 24) {
            __m512d lo[8], mid[8], hi[8];
            for (int r = 0; r < 8; ++r) {
                lo[r] = _mm512_setzero_pd();
                mid[r] = _mm512_setzero_pd();
                hi[r] = _mm512_setzero_pd();
            }
            for (size_t t = 0; t < k; ++t) {
                const double *row = b + t * br + j;
                __m512d l = _mm512_loadu_pd(row), m0 = _mm512_loadu_pd(row + 8);
                __m512d h = _mm512_loadu_pd(row + 16);
#pragma GCC unroll 8
                for (int r = 0; r < 8; ++r) {
                    __m512d x = _mm512_set1_pd(a[(i + r) * ar + t * ac]);
                    lo[r] = _mm512_fmadd_pd(x, l, lo[r]);
                    mid[r] = _mm512_fmadd_pd(x, m0, mid[r]);
                    hi[r] = _mm512_fmadd_pd(x, h, hi[r]);
                }
            }
            for (int r = 0; r < 8; ++r) {
                double *dst = c + (i + r) * cr + j;
                _mm512_storeu_pd(dst, lo[r]);
                _mm512_storeu_pd(dst + 8, mid[r]);
                _mm512_storeu_pd(dst + 16, hi[r]);
            }
        }
        for (; j < n; j += 8) {
            __mmask8 mask = n - j < 8 ? (1u << (n - j)) - 1 : 255;
            __m512d sum[8];
            for (int r = 0; r < 8; ++r)
                sum[r] = _mm512_setzero_pd();
            for (size_t t = 0; t < k; ++t) {
                __m512d y = _mm512_maskz_loadu_pd(mask, b + t * br + j);
#pragma GCC unroll 8
                for (int r = 0; r < 8; ++r)
                    sum[r] = _mm512_fmadd_pd(_mm512_set1_pd(a[(i + r) * ar + t * ac]), y, sum[r]);
            }
            for (int r = 0; r < 8; ++r)
                _mm512_mask_storeu_pd(c + (i + r) * cr + j, mask, sum[r]);
        }
    }
#endif
    for (; i < m; ++i) {
        double *out = c + i * cr;
        memset(out, 0, n * sizeof(double));
        for (size_t t = 0; t < k; ++t) {
            double x = a[i * ar + t * ac];
#pragma omp simd
            for (size_t j = 0; j < n; ++j)
                out[j] += x * b[t * br + j];
        }
    }
}

// The in-core transform writes ppaa with exact symmetry within each
// orbital pair. Fold equivalent active columns in the density once, and
// scatter a single J product to the two MO orders. K stays general.
static void scatter_j(size_t n, size_t a, size_t core, size_t p, size_t q,
                      const double *z, double *hdm, double *active)
{
    for (size_t u = 0; u < a; ++u)
        memcpy(hdm + ((p * a + u) * n + q) * a, z + u * a, a * sizeof(double));
    if (core <= q && q < core + a)
        memcpy(active + (p * a + q - core) * a, z + (q - core) * a, a * sizeof(double));
}

void orbital_gradient_pairs(size_t n, size_t a, size_t core, int threads, int symmetric,
                            const double *j, const double *k, const double *dm,
                            const double *dm2, const double *exchange, double *panels,
                            double *work, double *jkc, double *vhf, double *hdm,
                            double *active)
{
    size_t aa = a * a, nc = core + a;
    size_t width_j = symmetric ? a * (a + 1) / 2 : aa;
    size_t pairs = symmetric ? n * (n + 1) / 2 : n * n;
    double *right = panels + width_j * aa;
#pragma omp parallel num_threads(threads)
    {
        double *x = work + omp_get_thread_num() * 2 * ROWS * aa;
        double *z = x + ROWS * aa;
#pragma omp for schedule(static)
        for (size_t col = 0; col < aa; col += COLS) {
            size_t width = smaller(COLS, aa - col);
            double *l = panels + col * width_j, *r = right + col * aa;
            for (size_t t = 0; t < aa; ++t) {
                memcpy(r + t * width, exchange + t * aa + col, width * sizeof(double));
                size_t u = t / a, v = t % a;
                if (symmetric && v > u)
                    continue;
                const double *src = dm2 + t * aa + col;
                if (symmetric && u != v) {
                    const double *other = dm2 + (v * a + u) * aa + col;
#pragma omp simd
                    for (size_t w = 0; w < width; ++w)
                        l[w] = src[w] + other[w];
                } else {
                    memcpy(l, src, width * sizeof(double));
                }
                l += width;
            }
        }
#pragma omp for schedule(static)
        for (size_t start = 0; start < pairs; start += ROWS) {
            size_t rows = smaller(ROWS, pairs - start);
            size_t p = start / n, q = start % n;
            if (symmetric) {
                p = 0;
                while ((p + 1) * (p + 2) / 2 <= start)
                    ++p;
                q = start - p * (p + 1) / 2;
                size_t i = p, b = q;
                double *dst = x;
                for (size_t t = 0; t < rows; ++t) {
                    const double *src = j + (i * n + b) * aa;
                    for (size_t u = 0; u < a; ++u) {
                        memcpy(dst, src + u * a, (u + 1) * sizeof(double));
                        dst += u + 1;
                    }
                    if (++b > i) {
                        ++i;
                        b = 0;
                    }
                }
            }
            const double *block = symmetric ? x : j + start * aa;
            for (size_t col = 0; col < aa; col += COLS) {
                size_t width = smaller(COLS, aa - col);
                product(rows, width, width_j, block, width_j, 1,
                        panels + col * width_j, width, z + col, aa);
            }
            for (size_t t = 0; t < rows; ++t) {
                scatter_j(n, a, core, p, q, z + t * aa, hdm, active);
                if (symmetric && p != q)
                    scatter_j(n, a, core, q, p, z + t * aa, hdm, active);
                if (++q == (symmetric ? p + 1 : n)) {
                    ++p;
                    q = 0;
                }
            }
        }
#pragma omp for schedule(static)
        for (size_t start = 0; start < n*n; start += ROWS) {
            size_t rows = smaller(ROWS, n*n - start);
            for (size_t r = 0; r < rows; ++r) {
                size_t p = (start + r) / n, q = (start + r) % n;
                const double *jr = j + (start + r) * aa;
                double *kr = x + r * aa;
                double val = 0.;
                for (size_t u = 0; u < a; ++u) {
                    const double *src = k + ((p * a + u) * n + q) * a;
                    memcpy(kr + u * a, src, a * sizeof(double));
                    if (p == q && p < nc) {
                        double d = 0.;
#pragma omp simd reduction(+:d)
                        for (size_t v = 0; v < a; ++v)
                            d += (6 * src[v] - 2 * jr[u * a + v]) * dm[u * a + v];
                        jkc[p * a + u] = d;
                    }
                }
#pragma omp simd reduction(+:val)
                for (size_t t = 0; t < aa; ++t)
                    val += (jr[t] - .5 * kr[t]) * dm[t];
                vhf[start + r] = val;
            }
            for (size_t col = 0; col < aa; col += COLS) {
                size_t width = smaller(COLS, aa - col);
                product(rows, width, aa, x, aa, 1, right + col * aa,
                        width, z + col, aa);
            }
            for (size_t r = 0; r < rows; ++r) {
                size_t p = (start + r) / n, q = (start + r) % n;
                for (size_t u = 0; u < a; ++u) {
                    double *dst = hdm + ((p * a + u) * n + q) * a;
#pragma omp simd
                    for (size_t v = 0; v < a; ++v)
                        dst[v] += z[r * aa + u * a + v];
                }
            }
        }
    }
}

// Form p1aa, paa1, the core response, and the two active projections.
// The last two matrix products are distributed by contiguous output columns.
void orbital_response(size_t n, size_t a, int threads, const double *j, const double *k,
                      const double *ua, const double *ra, const double *ddm,
                      double *jk, double *p1, double *p2, double *aa11, double *a11a)
{
    size_t aa = a * a, aaa = a * aa;
#pragma omp parallel num_threads(threads)
    {
#pragma omp for schedule(static)
        for (size_t p = 0; p < n; ++p) {
            const double *jp = j + p * n * aa, *kp = k + p * n * aa;
            product(a, aa, n, ua, 1, a, jp, aa, p1 + p * aaa, aa);
            for (size_t u = 0; u < a; ++u) {
                const double *ku = kp + u * n * a;
                product(a, a, n, ku, 1, a, ra, a, p2 + p * aaa + u * aa, a);
                double *out = jk + p * aa + u * a;
                memset(out, 0, a * sizeof(double));
                for (size_t q = 0; q < n; ++q) {
                    double d = ddm[p * n + q];
#pragma omp simd
                    for (size_t v = 0; v < a; ++v)
                        out[v] += d * (jp[(q * a + u) * a + v] - .5 * ku[q * a + v]);
                }
            }
        }
#pragma omp for schedule(static)
        for (size_t col = 0; col < aaa; col += 192) {
            size_t width = smaller(192, aaa - col);
            product(a, width, n, ua, 1, a, p1 + col, aaa, aa11 + col, aaa);
            product(a, width, n, ra, 1, a, p2 + col, aaa, a11a + col, aaa);
        }
    }
}

// First contract over the three active indices. Only an n x a result
// remains for the final left multiplication by the orbital rotation.
void orbital_keyframe(size_t n, size_t a, int threads, const double *p1,
                      const double *p2, const double *dm2, double *out)
{
#pragma omp parallel for num_threads(threads) schedule(static)
    for (size_t p = 0; p < n; ++p) {
        double *row = out + p * a;
        memset(row, 0, a * sizeof(double));
        for (size_t u = 0; u < a; ++u)
            for (size_t w = 0; w < a; ++w)
                for (size_t x = 0; x < a; ++x) {
                    size_t base = ((p * a + u) * a + w) * a;
                    double t = p1[base + x] + p2[base + x] + p2[((p * a + u) * a + x) * a + w];
                    const double *d = dm2 + ((w * a + x) * a + u) * a;
#pragma omp simd
                    for (size_t v = 0; v < a; ++v)
                        row[v] += t * d[v];
                }
    }
}

// hdm2[p,u,r,v] is already a contiguous matrix. Give complete rows to
// workers and pack the active slice of the rotation only once per trial.
void orbital_hessian(size_t rows, int threads, const double *h, const double *x, double *out)
{
#pragma omp parallel for schedule(static) num_threads(threads)
    for (size_t row = 0; row < rows; ++row) {
        const double *a = h + row * rows;
        size_t i = 0;
        double sum = 0.;
#ifdef __AVX512F__
        __m512d s0 = _mm512_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
        for (; i + 32 <= rows; i += 32) {
            s0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i), _mm512_loadu_pd(x + i), s0);
            s1 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i + 8), _mm512_loadu_pd(x + i + 8), s1);
            s2 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i + 16), _mm512_loadu_pd(x + i + 16), s2);
            s3 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i + 24), _mm512_loadu_pd(x + i + 24), s3);
        }
        sum = _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(s0, s1), _mm512_add_pd(s2, s3)));
#endif
#pragma omp simd reduction(+:sum)
        for (size_t j = i; j < rows; ++j)
            sum += a[j] * x[j];
        out[row] = sum;
    }
}
