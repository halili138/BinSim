// Real-vector operations for PySCF mc1step.CASSCF.solve_approx_ci.
#include <omp.h>
#include <stddef.h>

#ifdef __AVX512F__
#include <immintrin.h>
#endif

enum { TILE = 512 };

// Only the first step needs the gradient. Its energy shift differs from
// that of the Krylov residual. A one-dimensional solve only needs g.
void response_residual_norms(size_t n, int threads, const double *x, const double *hx,
                             double energy, double shifted, double *trial, double *g,
                             double *partial)
{
#pragma omp parallel num_threads(threads)
    {
        double norm2 = 0, grad2 = 0;
#pragma omp for schedule(static) nowait
        for (size_t start = 0; start < n; start += TILE) {
            size_t end = n - start < TILE ? n : start + TILE;
            size_t i = start;
#ifdef __AVX512F__
            __m512d sum = _mm512_setzero_pd(), gsum = _mm512_setzero_pd();
            for (; i + 8 <= end; i += 8) {
                __m512d xi = _mm512_loadu_pd(x + i);
                __m512d hi = _mm512_loadu_pd(hx + i);
                if (g) {
                    __m512d v = _mm512_fnmadd_pd(_mm512_set1_pd(shifted), xi, hi);
                    _mm512_storeu_pd(g + i, v);
                    gsum = _mm512_fmadd_pd(v, v, gsum);
                }
                if (trial) {
                    __m512d r = _mm512_fnmadd_pd(_mm512_set1_pd(energy), xi, hi);
                    _mm512_storeu_pd(trial + i, r);
                    sum = _mm512_fmadd_pd(r, r, sum);
                }
            }
            norm2 += _mm512_reduce_add_pd(sum);
            if (g)
                grad2 += _mm512_reduce_add_pd(gsum);
#endif
#pragma omp simd reduction(+:norm2,grad2)
            for (size_t k = i; k < end; ++k) {
                if (g) {
                    double v = hx[k] - shifted * x[k];
                    g[k] = v;
                    grad2 += v * v;
                }
                if (trial) {
                    double r = hx[k] - energy * x[k];
                    trial[k] = r;
                    norm2 += r * r;
                }
            }
        }
        partial[2 * omp_get_thread_num()] = norm2;
        partial[2 * omp_get_thread_num() + 1] = grad2;
    }
}

void response_combine(size_t n, int threads, int m, const double *const *xs,
                      const double *coeff, double *out)
{
#pragma omp parallel for num_threads(threads) schedule(static)
    for (size_t start = 0; start < n; start += TILE) {
        size_t end = n - start < TILE ? n : start + TILE;
        size_t i = start;
#ifdef __AVX512F__
        for (; i + 8 <= end; i += 8) {
            __m512d value = _mm512_setzero_pd();
            for (int j = 0; j < m; ++j)
                value = _mm512_fmadd_pd(_mm512_set1_pd(coeff[j]), _mm512_loadu_pd(xs[j] + i), value);
            _mm512_storeu_pd(out + i, value);
        }
#endif
#pragma omp simd
        for (size_t k = i; k < end; ++k) {
            double value = 0;
            for (int j = 0; j < m; ++j)
                value += coeff[j] * xs[j][k];
            out[k] = value;
        }
    }
}
