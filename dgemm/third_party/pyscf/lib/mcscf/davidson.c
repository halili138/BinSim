// OpenMP implementation of the real vector operations in PySCF's davidson1.
// Each thread owns a contiguous range of CI coefficients. Keep the working
// set for the two Ritz combinations in L1, independent of the subspace size.
#include <math.h>
#include <omp.h>
#include <stddef.h>
#include <string.h>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

enum { TILE = 512 };

// A single-root direct_spin1 guess selects the first minimum in the
// lower triangle. Scan the diagonal in place, without packed indices.
size_t davidson_tril_argmin(size_t n, int threads, const double *diag)
{
    double best = INFINITY;
    size_t index = 0;
#pragma omp parallel num_threads(threads)
    {
        double local = INFINITY;
        size_t pos = 0;
#pragma omp for schedule(static, 8) nowait
        for (size_t i = 0; i < n; ++i) {
            const double *row = diag + i * n;
            double value = INFINITY;
#pragma omp simd reduction(min:value)
            for (size_t j = 0; j <= i; ++j)
                if (row[j] < value)
                    value = row[j];
            if (value < local) {
                for (size_t j = 0; j <= i; ++j) {
                    if (row[j] == value) {
                        local = value;
                        pos = i * n + j;
                        break;
                    }
                }
            }
        }
#pragma omp critical(davidson_argmin)
        if (local < best || (local == best && pos < index)) {
            best = local;
            index = pos;
        }
    }
    return index;
}

static inline double dot(size_t len, const double *x, const double *y)
{
    size_t start = 0;
#ifdef __AVX512F__
    // Four independent FMA chains shorten the dependency and summation depth.
    __m512d a = _mm512_setzero_pd(), b = a, c = a, d = a;
    for (; start + 32 <= len; start += 32) {
        a = _mm512_fmadd_pd(_mm512_loadu_pd(x + start), _mm512_loadu_pd(y + start), a);
        b = _mm512_fmadd_pd(_mm512_loadu_pd(x + start + 8), _mm512_loadu_pd(y + start + 8), b);
        c = _mm512_fmadd_pd(_mm512_loadu_pd(x + start + 16), _mm512_loadu_pd(y + start + 16), c);
        d = _mm512_fmadd_pd(_mm512_loadu_pd(x + start + 24), _mm512_loadu_pd(y + start + 24), d);
    }
    for (; start + 8 <= len; start += 8)
        a = _mm512_fmadd_pd(_mm512_loadu_pd(x + start), _mm512_loadu_pd(y + start), a);
    double value = _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(a, b), _mm512_add_pd(c, d)));
#else
    double value = 0;
#pragma omp simd reduction(+:value)
#endif
    for (size_t i = start; i < len; ++i)
        value += x[i] * y[i];
    return value;
}

static inline void axpy(size_t len, double *restrict y, double a, const double *restrict x)
{
    size_t start = 0;
#ifdef __AVX512F__
    __m512d scale = _mm512_set1_pd(a);
    for (; start + 8 <= len; start += 8) {
        __m512d v = _mm512_fmadd_pd(scale, _mm512_loadu_pd(x + start), _mm512_loadu_pd(y + start));
        _mm512_storeu_pd(y + start, v);
    }
#else
#pragma omp simd
#endif
    for (size_t i = start; i < len; ++i)
        y[i] += a * x[i];
}

void davidson_scale(size_t n, int threads, const double *x, double a, double *y)
{
    size_t tail = 0;
#ifdef __AVX512F__
    tail = n - n % 8;
    __m512d scale = _mm512_set1_pd(a);
#pragma omp parallel for num_threads(threads) schedule(static)
    for (size_t i = 0; i < tail; i += 8)
        _mm512_storeu_pd(y + i, _mm512_mul_pd(scale, _mm512_loadu_pd(x + i)));
#else
#pragma omp parallel for simd num_threads(threads) schedule(static)
#endif
    for (size_t i = tail; i < n; ++i)
        y[i] = a * x[i];
}

// The caller supplies zeroed partial sums with one cache line of padding
// between rows. Reduce in thread order in Python.
void davidson_project(size_t n, int threads, int m, const double *const *basis,
                      const double *x, double *partial)
{
#pragma omp parallel for num_threads(threads) schedule(static)
    for (size_t start = 0; start < n; start += TILE) {
        size_t len = n - start < TILE ? n - start : TILE;
        double *row = partial + (size_t)omp_get_thread_num() * (m + 8);
        for (int j = 0; j < m; ++j)
            row[j] += dot(len, x + start, basis[j] + start);
    }
}

// Retain both Ritz combinations at a restart. The two destinations replace
// the usual Ritz and correction buffers. Operator results are read-only.
void davidson_restart(size_t n, int threads, int m, const double *const *xs,
                      const double *const *ax, const double *coeff, double energy,
                      double *ritz, double *image, double *partial)
{
#pragma omp parallel for num_threads(threads) schedule(static)
    for (size_t start = 0; start < n; start += TILE) {
        size_t len = n - start < TILE ? n - start : TILE;
        double *row = partial + (size_t)omp_get_thread_num() * (3 + 8);
        double x[TILE] = {0}, hx[TILE] = {0};
        for (int j = 0; j < m; ++j) {
            axpy(len, x, coeff[j], xs[j] + start);
            axpy(len, hx, coeff[j], ax[j] + start);
        }
        memcpy(ritz + start, x, len * sizeof(double));
        memcpy(image + start, hx, len * sizeof(double));
        row[0] += dot(len, x, x);
        row[1] += dot(len, x, hx);
        axpy(len, hx, -energy, x);
        row[2] += dot(len, hx, hx);
    }
}

// Form the Ritz vector and its residual, apply the shifted diagonal
// preconditioner and start Gram-Schmidt while the tile is still in cache.
void davidson_ritz(size_t n, int threads, int m, const double *const *xs,
                   const double *const *ax, const double *coeff, double energy,
                   const double *diag, double shift, double *ritz, double *trial,
                   double *partial)
{
#pragma omp parallel for num_threads(threads) schedule(static)
    for (size_t start = 0; start < n; start += TILE) {
        size_t len = n - start < TILE ? n - start : TILE;
        double *row = partial + (size_t)omp_get_thread_num() * (m + 2 + 8);
        double x[TILE] = {0}, hx[TILE] = {0};
        for (int j = 0; j < m; ++j) {
            axpy(len, x, coeff[j], xs[j] + start);
            axpy(len, hx, coeff[j], ax[j] + start);
        }
        if (ritz)
            memcpy(ritz + start, x, len * sizeof(double));
        size_t tail = 0;
        double r2 = 0, t2 = 0;
#ifdef __AVX512F__
        __m512d e = _mm512_set1_pd(energy), offset = _mm512_set1_pd(energy - shift);
        __m512d floor_d = _mm512_set1_pd(1e-8);
        __m512d rr = _mm512_setzero_pd(), tt = _mm512_setzero_pd();
        for (; tail + 8 <= len; tail += 8) {
            __m512d v = _mm512_loadu_pd(x + tail);
            __m512d r = _mm512_fnmadd_pd(e, v, _mm512_loadu_pd(hx + tail));
            __m512d d = _mm512_sub_pd(_mm512_loadu_pd(diag + start + tail), offset);
            __mmask8 small = _mm512_cmp_pd_mask(_mm512_abs_pd(d), floor_d, _CMP_LT_OQ);
            __m512d t = _mm512_div_pd(r, _mm512_mask_mov_pd(d, small, floor_d));
            _mm512_storeu_pd(trial + start + tail, t);
            rr = _mm512_fmadd_pd(r, r, rr);
            tt = _mm512_fmadd_pd(t, t, tt);
        }
        r2 = _mm512_reduce_add_pd(rr);
        t2 = _mm512_reduce_add_pd(tt);
#else
#pragma omp simd reduction(+:r2,t2)
#endif
        for (size_t i = tail; i < len; ++i) {
            double r = hx[i] - energy * x[i];
            double d = diag[start + i] - (energy - shift);
            double t = r / (fabs(d) < 1e-8 ? 1e-8 : d);
            trial[start + i] = t;
            r2 += r * r;
            t2 += t * t;
        }
        row[m] += r2;
        row[m + 1] += t2;
        for (int j = 0; j < m; ++j)
            row[j] += dot(len, trial + start, xs[j] + start);
    }
}

// Subtract the projection in place and accumulate the remaining norm.
void davidson_orth(size_t n, int threads, int m, const double *const *xs,
                   const double *overlap, double *trial, double *partial)
{
#pragma omp parallel for num_threads(threads) schedule(static)
    for (size_t start = 0; start < n; start += TILE) {
        size_t len = n - start < TILE ? n - start : TILE;
        double *t = trial + start;
        for (int j = 0; j < m; ++j)
            axpy(len, t, -overlap[j], xs[j] + start);
        partial[omp_get_thread_num() * 9] += dot(len, t, t);
    }
}
