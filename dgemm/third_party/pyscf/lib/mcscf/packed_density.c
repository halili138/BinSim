// Real Abelian CI blocks. Build short panels of E_pq |CI> directly from
// the two packed source blocks, then reduce their Gram matrices in parallel.
#include <omp.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

enum { ROWS = 96 };

// Keep in sync with _Block in packed_density.py. The alpha and beta links
// are CSR lists of (pair, signed one-based source) for each target string.
typedef struct {
    size_t end_tile, size, cols, stride, a0, b0;
    const int *ap, *al, *bp, *bl;
} Block;

void pyscf_accumulate_gram(double *gram, const double *panel, int ld, int rows);

// One row of the alpha target and a contiguous slice of the beta target.
// At nonzero pair symmetry one of the source blocks may be empty. Never
// form a source row pointer until the corresponding link is present.
static inline void transitions(const Block *s, const double *ci, size_t a, size_t b,
                               int len, double *panel, int ld)
{
    for (int k = s->ap[a]; k < s->ap[a + 1]; ++k) {
        int pair = s->al[2 * k], code = s->al[2 * k + 1];
        const double *x = ci + s->a0 + (abs(code) - 1) * s->cols + b;
        double sign = code > 0 ? 1. : -1.;
        for (int j = 0; j < len; ++j)
            panel[j * ld + pair] = sign * x[j];
    }
    for (int j = 0; j < len; ++j) {
        for (int k = s->bp[b + j]; k < s->bp[b + j + 1]; ++k) {
            int pair = s->bl[2 * k], code = s->bl[2 * k + 1];
            double x = ci[s->b0 + a * s->stride + abs(code) - 1];
            panel[j * ld + pair] += code > 0 ? x : -x;
        }
    }
}

// For an isolated 1-RDM request only the totally symmetric shift is
// needed. Contract against the bra without creating a transition panel.
static inline void rdm1s(const Block *s, const double *ci, size_t a, size_t b,
                         int len, double *dm, int ld)
{
    const double *row = ci + s->b0 + a * s->stride;
    for (int k = s->ap[a]; k < s->ap[a + 1]; ++k) {
        int pair = s->al[2 * k], code = s->al[2 * k + 1];
        const double *x = ci + s->a0 + (abs(code) - 1) * s->cols + b;
        double dot = 0.;
#pragma omp simd reduction(+:dot)
        for (int j = 0; j < len; ++j)
            dot += x[j] * row[b + j];
        dm[pair] += code > 0 ? dot : -dot;
    }
    for (int j = 0; j < len; ++j) {
        for (int k = s->bp[b + j]; k < s->bp[b + j + 1]; ++k) {
            int pair = s->bl[2 * k], code = s->bl[2 * k + 1];
            double x = row[b + j] * row[abs(code) - 1];
            dm[ld + pair] += code > 0 ? x : -x;
        }
    }
}

// One call per orbital-pair symmetry. A null ids selects the standalone
// spin-resolved 1-RDM. Each worker accumulates a single compact triangle.
void pyscf_packed_density(const double *ci, const Block *blocks, size_t tiles, int threads,
                          int width, const int *ids, int n, double *work, double *out)
{
    int ld = (width + 7) & ~7;
    int count = ids ? ld * (ld + 8) / 2 : 2 * ld;
    size_t stride = count + (ids ? ROWS * ld : 0);
#pragma omp parallel num_threads(threads)
    {
        double *local = work + stride * omp_get_thread_num();
        double *panel = local + count;
        memset(local, 0, count * sizeof(double));
#pragma omp for schedule(static)
        for (size_t t = 0; t < tiles; ++t) {
            const Block *s = blocks;
            while (t >= s->end_tile)
                ++s;
            size_t start = (t - (s == blocks ? 0 : s[-1].end_tile)) * ROWS;
            int rows = s->size - start < ROWS ? s->size - start : ROWS;
            if (ids)
                memset(panel, 0, rows * ld * sizeof(double));
            // A short beta sector can share a panel with multiple alpha rows.
            for (int i = 0; i < rows;) {
                size_t a = (start + i) / s->cols, b = (start + i) % s->cols;
                int len = rows - i;
                if (s->cols - b < (size_t)len)
                    len = s->cols - b;
                if (ids)
                    transitions(s, ci, a, b, len, panel + i * ld, ld);
                else
                    rdm1s(s, ci, a, b, len, local, ld);
                i += len;
            }
            if (ids)
                pyscf_accumulate_gram(local, panel, ld, rows);
        }

        int team = omp_get_num_threads();
        if (ids) {
            // Lower triangle of 8-row bands. Scatter both orders using
            // <E_qp CI | E_rs CI> so the returned (pq,rs) needs no copy.
#pragma omp for schedule(static, 1)
            for (int i = 0; i < width; ++i) {
                int band = i & ~7;
                int base = band * (band + 8) / 2 + (i - band) * (band + 8);
                double *row = work + base;
                for (int k = 1; k < team; ++k) {
                    const double *part = row + k * stride;
#pragma omp simd
                    for (int j = 0; j <= i; ++j)
                        row[j] += part[j];
                }
                int p = ids[i], pt = p % n * n + p / n;
                for (int j = 0; j <= i; ++j) {
                    int q = ids[j], qt = q % n * n + q / n;
                    out[pt * n * n + q] = row[j];
                    out[qt * n * n + p] = row[j];
                }
            }
        } else {
#pragma omp for schedule(static)
            for (int i = 0; i < count; ++i) {
                double x = 0.;
                for (int k = 0; k < team; ++k)
                    x += work[k * stride + i];
                out[i] = x;
            }
        }
    }
}
