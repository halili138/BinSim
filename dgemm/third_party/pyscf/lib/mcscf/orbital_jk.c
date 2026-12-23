// Real, Hermitian PySCF JK contractions directly on eightfold AO integrals.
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

// Find the row containing a packed entry. The end sentinel maps to n.
static size_t row_index(size_t n, size_t entry)
{
    size_t lo = 0, hi = n + 1;
    while (lo + 1 < hi) {
        size_t mid = (lo + hi) / 2;
        if (triangle(mid) <= entry)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

// Apply both halves of a symmetric matrix row from its strict lower
// triangle. The last row can be truncated before the diagonal.
static inline void add_row(size_t len, size_t k, const double *restrict a,
                           const double *restrict x, double *restrict y)
{
    double scale = x[k];
#ifdef __AVX512F__
    __m512d dot = _mm512_setzero_pd(), b = _mm512_set1_pd(scale);
    for (size_t l = 0; l < len; l += 8) {
        __mmask8 mask = len - l >= 8 ? 0xff : (1u << (len - l)) - 1;
        __m512d v = _mm512_maskz_loadu_pd(mask, a + l);
        dot = _mm512_fmadd_pd(v, _mm512_maskz_loadu_pd(mask, x + l), dot);
        __m512d w = _mm512_fmadd_pd(v, b, _mm512_maskz_loadu_pd(mask, y + l));
        _mm512_mask_storeu_pd(y + l, mask, w);
    }
    y[k] += _mm512_reduce_add_pd(dot);
#else
    double dot = 0;
#pragma omp simd reduction(+:dot)
    for (size_t l = 0; l < len; ++l) {
        dot += a[l] * x[l];
        y[l] += a[l] * scale;
    }
    y[k] += dot;
#endif
}

// For outer pair (i,j), accumulate W[i,l] += (ij|kl) D[j,k] for
// (k,l) <= (i,j), including both orientations of each inner pair.
// Pair exchange contributes W.T, so the equal-pair term has half weight.
static inline void exchange(size_t i, size_t j, const double *a, const double *d, double *w)
{
    for (size_t k = 0; k < i; ++k) {
        add_row(k, k, a, d, w);
        w[k] += a[k] * d[k];
        a += k + 1;
    }
    add_row(j, i, a, d, w);
    double half = .5 * a[j];
    w[j] += half * d[i];
    if (i != j)
        w[i] += half * d[j];
}

void orbital_jk(size_t n, size_t count, int threads, const double *eri, const double *dm,
                double *work, double *vj, double *vk)
{
    size_t nn = n * n, pairs = triangle(n), total = triangle(pairs);
    size_t stride = count * (pairs + nn);
#pragma omp parallel num_threads(threads)
    {
        size_t tid = omp_get_thread_num(), team = omp_get_num_threads();
        double *local = work + tid * stride;
        memset(local, 0, stride * sizeof(double));

        // Borrow the two output buffers for folded and symmetric densities.
        // An AO density C D C.T can be asymmetric by roundoff.
#pragma omp for schedule(static)
        for (size_t row = 0; row < count * n; ++row) {
            size_t i = row % n, off = row / n * nn;
            for (size_t j = 0; j < i; ++j) {
                double sum = dm[off + i * n + j] + dm[off + j * n + i];
                vj[off + triangle(i) + j] = sum;
                vk[off + i * n + j] = vk[off + j * n + i] = .5 * sum;
            }
            vj[off + triangle(i) + i] = vk[off + i * n + i] = dm[off + i * n + i];
        }

        // Contiguous pair ranges with approximately equal integral counts.
        size_t begin = row_index(pairs, total / team * tid);
        size_t end = tid + 1 == team ? pairs : row_index(pairs, total / team * (tid + 1));
        size_t i = row_index(n, begin), j = begin - triangle(i);
        for (size_t p = begin; p < end; ++p) {
            const double *a = eri + triangle(p);
            for (size_t t = 0; t < count; ++t) {
                double *c = local + t * (pairs + nn), *w = c + pairs;
                const double *folded = vj + t * nn, *d = vk + t * nn;
                add_row(p, p, a, folded, c);
                c[p] += a[p] * folded[p];
                exchange(i, j, a, d + j * n, w + i * n);
                if (i != j)
                    exchange(i, j, a, d + i * n, w + j * n);
            }
            if (++j > i) {
                ++i;
                j = 0;
            }
        }
#pragma omp barrier
        // Each output tile has one owner. Sum partials in thread order.
#pragma omp for schedule(static)
        for (size_t off = 0; off < stride; off += 128) {
            size_t stop = off + 128 < stride ? off + 128 : stride;
            for (size_t t = 1; t < team; ++t) {
#pragma omp simd
                for (size_t q = off; q < stop; ++q)
                    work[q] += work[t * stride + q];
            }
        }
#pragma omp for schedule(static)
        for (size_t row = 0; row < count * n; ++row) {
            size_t r = row % n, off = row / n * nn;
            const double *c = work + row / n * (pairs + nn), *w = c + pairs;
            for (size_t s = 0; s < r; ++s) {
                vj[off + r * n + s] = vj[off + s * n + r] = c[triangle(r) + s];
                vk[off + r * n + s] = vk[off + s * n + r] = w[r * n + s] + w[s * n + r];
            }
            vj[off + r * n + r] = c[triangle(r) + r];
            vk[off + r * n + r] = 2 * w[r * n + r];
        }
    }
}
