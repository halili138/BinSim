/* Extracted from PySCF 2.8.0 lib/mcscf/fci_contract.c. */

/* Copyright 2014-2020 The PySCF Developers. All Rights Reserved.

   Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

 *
 * Author: Qiming Sun <osirpt.sun@gmail.com>
 */

#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <assert.h>

#ifdef HAVE_FFS
#include <strings.h>
#endif

//#include <omp.h>
#include "config.h"
#include "vhf/fblas.h"
#include "np_helper/np_helper.h"
#include "fci.h"
#include "fci_profile.h"
// optimized for 512 KB L2 cache, (16e,16o)
#define STRB_BLKSIZE    160

/*
 * CPU timing of single thread can be estimated:
 *      na*nb*nnorb*8(bytes)*5 / (mem_freq*64 (*2 if dual-channel mem))
 *      + na*nb*nnorb**2 (*2 for spin1, *1 for spin0)
 *        / (CPU_freq (*4 for SSE3 blas, or *6-8 for AVX blas))
 * where the 5 times memory accesses are 3 in prog_a_t1, prog0_b_t1,
 * spread_b_t1 and 2 in spread_a_t1
 *
 * multi threads
 *      na*nb*nnorb*8(bytes)*2 / (mem_freq*64 (*2 if dual-channel mem)) due to single thread
 *      + na*nb*nnorb*8(bytes)*3 / max_mem_bandwidth                    due to N-thread
 *      + na*nb*nnorb**2 (*2 for spin1, *1 for spin0)
 *        / (CPU_freq (*4 for SSE3 blas, or *6-8 for AVX blas)) / num_threads
 */

/*
 ***********************************************************
 *
 * Need the permutation symmetry
 * h2e[i,j,k,l] = h2e[j,i,k,l] = h2e[i,j,l,k] = h2e[j,i,l,k]
 *
 ***********************************************************
 */

/*
 * optimize for OpenMP, to reduce memory/CPU data transfer
 * add software prefetch, it's especially important for OpenMP
 */

/*
 * For given stra_id, spread alpha-strings (which can propagate to stra_id)
 * into t1[:nstrb,nnorb]
 *    str1-of-alpha -> create/annihilate -> str0-of-alpha
 * ci0[:nstra,:nstrb] is contiguous in beta-strings
 * bcount control the number of beta strings to be calculated.
 * for spin=0 system, only lower triangle of the intermediate ci vector
 * needs to be calculated
 */
void FCIprog_a_t1(double *ci0, double *t1,
                  int bcount, int stra_id, int strb_id,
                  int norb, int nstrb, int nlinka, _LinkTrilT *clink_indexa)
{
        ci0 += strb_id;
        int j, k, ia, sign;
        size_t str1;
        const _LinkTrilT *tab = clink_indexa + stra_id * nlinka;
        double *pt1, *pci;

        for (j = 0; j < nlinka; j++) {
                ia   = EXTRACT_IA  (tab[j]);
                str1 = EXTRACT_ADDR(tab[j]);
                sign = EXTRACT_SIGN(tab[j]);
                pt1 = t1 + ia*bcount;
                pci = ci0 + str1*nstrb;
                if (sign == 0) {
                        break;
                } else if (sign > 0) {
                        for (k = 0; k < bcount; k++) {
                                pt1[k] += pci[k];
                        }
                } else if (sign < 0) {
                        for (k = 0; k < bcount; k++) {
                                pt1[k] -= pci[k];
                        }
                }
        }
}
/*
 * For given stra_id, spread all beta-strings into t1[:nstrb,nnorb]
 *    all str0-of-beta -> create/annihilate -> str1-of-beta
 * ci0[:nstra,:nstrb] is contiguous in beta-strings
 * bcount control the number of beta strings to be calculated.
 * for spin=0 system, only lower triangle of the intermediate ci vector
 * needs to be calculated
 */
void FCIprog_b_t1(double *ci0, double *t1,
                  int bcount, int stra_id, int strb_id,
                  int norb, int nstrb, int nlinkb, _LinkTrilT *clink_indexb)
{
        int j, ia, str0, str1, sign;
        const _LinkTrilT *tab = clink_indexb + strb_id * nlinkb;
        double *pci = ci0 + stra_id*(size_t)nstrb;

        for (str0 = 0; str0 < bcount; str0++) {
                for (j = 0; j < nlinkb; j++) {
                        ia   = EXTRACT_IA  (tab[j]);
                        str1 = EXTRACT_ADDR(tab[j]);
                        sign = EXTRACT_SIGN(tab[j]);
                        if (sign == 0) {
                                break;
                        }
                        t1[ia*bcount+str0] += sign * pci[str1];
                }
                tab += nlinkb;
        }
}

void FCIspread_b_t1(double *ci1, double *t1,
                    int bcount, int stra_id, int strb_id,
                    int norb, int nstrb, int nlinkb, _LinkTrilT *clink_indexb)
{
        int j, ia, str0, str1, sign;
        const _LinkTrilT *tab = clink_indexb + strb_id * nlinkb;
        double *pci = ci1 + stra_id * (size_t)nstrb;

        for (str0 = 0; str0 < bcount; str0++) {
                for (j = 0; j < nlinkb; j++) {
                        ia   = EXTRACT_IA  (tab[j]);
                        str1 = EXTRACT_ADDR(tab[j]);
                        sign = EXTRACT_SIGN(tab[j]);
                        if (sign == 0) {
                                break;
                        }
                        pci[str1] += sign * t1[ia*bcount+str0];
                }
                tab += nlinkb;
        }
}

/*
 * f1e_tril is the 1e hamiltonian for spin alpha
 */

static void spread_bufa_t1(double *ci1, double *t1, int nrow_t1,
                           int bcount, int stra_id, int strb_id,
                           int norb, int nstrb, int nlinka, _LinkTrilT *clink_indexa,
                           unsigned char *written)
{
        int j, k, ia, sign;
        size_t str1;
        const _LinkTrilT *tab = clink_indexa + stra_id * nlinka;
        double *cp0, *cp1;

        for (j = 0; j < nlinka; j++) {
                ia   = EXTRACT_IA  (tab[j]);
                str1 = EXTRACT_ADDR(tab[j]);
                sign = EXTRACT_SIGN(tab[j]);
                if (sign == 0) {
                        break;
                }
                cp0 = t1 + ia*nrow_t1;
                cp1 = ci1 + str1*nstrb;
                if (written != NULL && !written[str1]) {
                        NPdset0(cp1, bcount);
                        written[str1] = 1;
                }
                if (sign > 0) {
                        for (k = 0; k < bcount; k++) {
                                cp1[k] += cp0[k];
                        }
                } else {
                        for (k = 0; k < bcount; k++) {
                                cp1[k] -= cp0[k];
                        }
                }
        }
}

/*
 * bcount_for_spread_a is different for spin1 and spin0
 */
static void ctr_rhf2e_kern(double *eri, double *ci0, double *ci1,
                           double *ci1buf, double *t1, double *vt1,
                           int bcount_for_spread_a, int ncol_ci1buf,
                           int bcount, int stra_id, int strb_id,
                           int norb, int na, int nb, int nlinka, int nlinkb,
                           _LinkTrilT *clink_indexa, _LinkTrilT *clink_indexb)
{
        const char TRANS_N = 'N';
        const double D0 = 0;
        const double D1 = 1;
        const int nnorb = norb * (norb+1)/2;

        NPdset0(t1, nnorb*bcount);
        FCIprog_a_t1(ci0, t1, bcount, stra_id, strb_id,
                     norb, nb, nlinka, clink_indexa);
        FCIprog_b_t1(ci0, t1, bcount, stra_id, strb_id,
                     norb, nb, nlinkb, clink_indexb);

        dgemm_(&TRANS_N, &TRANS_N, &bcount, &nnorb, &nnorb,
               &D1, t1, &bcount, eri, &nnorb, &D0, vt1, &bcount);
        FCIspread_b_t1(ci1, vt1, bcount, stra_id, strb_id,
                       norb, nb, nlinkb, clink_indexb);
        //FCIspread_a_t1(ci1buf, vt1, bcount_for_spread_a, stra_id, 0,
        //               norb, ncol_ci1buf, nlinka, clink_indexa);
        spread_bufa_t1(ci1buf, vt1, bcount, bcount_for_spread_a, stra_id, 0,
                       norb, ncol_ci1buf, nlinka, clink_indexa, NULL);
}

static void _reduce(double *out, double **in, unsigned char **written,
                    size_t count, size_t no, size_t ni)
{
        unsigned int nthreads = omp_get_num_threads();
        unsigned int thread_id = omp_get_thread_num();
        size_t blksize = (count + nthreads - 1) / nthreads;
        size_t start = thread_id * blksize;
        size_t end = MIN(start + blksize, count);
        double *src;
        size_t it, i, j;

        for (it = 0; it < nthreads; it++) {
                src = in[it];
                const unsigned char *rows = written != NULL ? written[it] : NULL;
                for (i = start; i < end; i++) {
                        if (rows != NULL && !rows[i]) {
                                continue;
                        }
                        for (j = 0; j < ni; j++) {
                                out[i*no+j] += src[i*ni+j];
                        }
                }
        }
}

void FCIcontract_2e_spin1(double *eri, double *ci0, double *ci1,
                          int norb, int na, int nb, int nlinka, int nlinkb,
                          int *link_indexa, int *link_indexb)
{
        _LinkTrilT *clinka = malloc(sizeof(_LinkTrilT) * nlinka * na);
        _LinkTrilT *clinkb = malloc(sizeof(_LinkTrilT) * nlinkb * nb);
        FCIcompress_link_tril(clinka, link_indexa, na, nlinka);
        FCIcompress_link_tril(clinkb, link_indexb, nb, nlinkb);

        NPdset0(ci1, ((size_t)na) * nb);
        double *ci1bufs[MAX_THREADS];
#pragma omp parallel
{
        int strk, ib;
        size_t blen;
        int nnorb = norb*(norb+1)/2;
        double *t1buf = malloc(sizeof(double) * (STRB_BLKSIZE*nnorb*2+2));
        double *tmp;
        double *t1 = t1buf;
        double *vt1 = t1buf + nnorb*STRB_BLKSIZE;
        double *ci1buf = malloc(sizeof(double) * (na*STRB_BLKSIZE+2));
        ci1bufs[omp_get_thread_num()] = ci1buf;
        for (ib = 0; ib < nb; ib += STRB_BLKSIZE) {
                blen = MIN(STRB_BLKSIZE, nb-ib);
                NPdset0(ci1buf, ((size_t)na) * blen);
#pragma omp for schedule(static)
                for (strk = 0; strk < na; strk++) {
                        ctr_rhf2e_kern(eri, ci0, ci1, ci1buf, t1, vt1,
                                       blen, blen, blen, strk, ib,
                                       norb, na, nb, nlinka, nlinkb,
                                       clinka, clinkb);
                        // swap buffer for better cache utilization in next task
                        tmp = t1;
                        t1 = vt1;
                        vt1 = tmp;
                }
#pragma omp barrier
                _reduce(ci1+ib, ci1bufs, NULL, na, nb, blen);
// An explicit barrier to ensure ci1 is updated. Without barrier, there may
// occur race condition between FCIaxpy2d and ctr_rhf2e_kern
#pragma omp barrier
        }
        free(ci1buf);
        free(t1buf);
}
        free(clinka);
        free(clinkb);
}

/***********************************************************************
 *
 * With symmetry
 *
 * Note the ordering in eri and the index in link_index
 * eri is a tril matrix, it should be reordered wrt the irrep of the
 * direct product E_i^j.  The 2D array eri(ij,kl) is a diagonal block
 * matrix.  Each block is associated with an irrep.
 * link_index[str_id,pair_id,0] which is the index of pair_id, should be
 * reordered wrt the irreps accordingly
 *
 * dimirrep stores the number of occurence for each irrep
 *
 ***********************************************************************/
// Each row has one writer. The caller synchronizes after both spin tables.
static void pick_link_by_irrep(_LinkTrilT *table, const int *links,
                               int nstr, int nlink, int eri_irrep)
{
#pragma omp for schedule(static) nowait
        for (int i = 0; i < nstr; i++) {
                _LinkTrilT *clink = table + (size_t)i * nlink;
                const int *link_index = links + (size_t)i * nlink * 4;
                int j, k;
                for (k = 0, j = 0; k < nlink; k++) {
                        if (link_index[k*4+1] == eri_irrep) {
                                clink[j].ia   = link_index[k*4+0];
                                clink[j].addr = link_index[k*4+2];
                                clink[j].sign = link_index[k*4+3];
                                j++;
                        }
                }
                if (j < nlink) {
                        clink[j] = (_LinkTrilT){0};
                }
        }
}

// All alpha rows in a tile use the same beta offsets in both directions.
// Pack positive and negative links from opposite ends of the workspace.
typedef struct {
        uint32_t panel, column;
} BetaOffset;

typedef struct {
        BetaOffset *positive, *negative;
        size_t npositive, nnegative;
} BetaBlock;

static void pack_beta(BetaBlock *blocks, BetaOffset *work, const int *links,
                      int nstr, int nlink, int irrep, int beta_block)
{
        for (int ib = 0; ib < nstr; ib += beta_block) {
                int width = MIN(beta_block, nstr-ib);
                size_t capacity = (size_t)width * nlink;
                BetaBlock block = {work, work + capacity, 0, 0};
                for (int b = 0; b < width; b++, links += 4*nlink) {
                        for (int j = 0; j < nlink; j++) {
                                const int *link = links + 4*j;
                                if (link[1] != irrep) {
                                        continue;
                                }
                                if (!link[3]) {
                                        break;
                                }
                                BetaOffset offset = {link[0] * width + b, link[2]};
                                if (link[3] > 0) {
                                        block.positive[block.npositive++] = offset;
                                } else {
                                        *--block.negative = offset;
                                        block.nnegative++;
                                }
                        }
                }
                *blocks++ = block;
                work += capacity;
        }
}

static void ctr_rhf2esym_kern(double *eri, double *ci0a, double *ci0b,
                              double *ci1a, double *ci1b,
                              double *t1buf, int ncol_ci1buf,
                              int bcount, int intera_id, int interb_id,
                              int nnorb, int nb_intermediate,
                              int na, int nb, int nlinka, int nlinkb,
                              _LinkTrilT *clink_indexa, _LinkTrilT *clink_indexb,
                              unsigned char *written, const BetaBlock *beta
                              FCI_PROFILE_PARAMETER)
{
        const char TRANS_N = 'N';
        const double D0 = 0;
        const double D1 = 1;
        double *t1 = t1buf;
        double *vt1 = t1buf + nnorb*bcount;

        FCI_PROFILE_START(contraction);
        NPdset0(t1, nnorb*bcount);
        if (na > 0) {
                // (stra,interb) * ia(alpha) -> (intera,interb)
                FCIprog_a_t1(ci0a, t1, bcount, intera_id, interb_id,
                             0, nb_intermediate, nlinka, clink_indexa);
        }
        if (beta != NULL) {
                const double *row = ci0b + (size_t)intera_id * nb;
                for (size_t i = 0; i < beta->npositive; i++) {
                        BetaOffset link = beta->positive[i];
                        t1[link.panel] += row[link.column];
                }
                for (size_t i = 0; i < beta->nnegative; i++) {
                        BetaOffset link = beta->negative[i];
                        t1[link.panel] -= row[link.column];
                }
        } else if (nb > 0 && nlinkb > 0) {
                // (intera,strb) * ia(beta) -> (intera,interb)
                FCIprog_b_t1(ci0b, t1, bcount, intera_id, interb_id,
                             0, nb, nlinkb, clink_indexb);
        }
        FCI_PROFILE_NEXT(FCI_PROFILE_GATHER, contraction);
        dgemm_(&TRANS_N, &TRANS_N, &bcount, &nnorb, &nnorb,
               &D1, t1, &bcount, eri, &nnorb, &D0, vt1, &bcount);
        FCI_PROFILE_NEXT(FCI_PROFILE_DGEMM, contraction);

        if (beta != NULL) {
                double *row = ci1b + (size_t)intera_id * nb;
                for (size_t i = 0; i < beta->npositive; i++) {
                        BetaOffset link = beta->positive[i];
                        row[link.column] += vt1[link.panel];
                }
                for (size_t i = 0; i < beta->nnegative; i++) {
                        BetaOffset link = beta->negative[i];
                        row[link.column] -= vt1[link.panel];
                }
        } else if (nb > 0 && nlinkb > 0) {
                // (intera,interb) * ia(beta) -> (intera,strb)
                FCIspread_b_t1(ci1b, vt1, bcount, intera_id, interb_id,
                               0, nb, nlinkb, clink_indexb);
        }
        if (na > 0) {
                // (intera,interb) * ia(alpha) -> (stra,interb)
                spread_bufa_t1(ci1a, vt1, bcount, bcount, intera_id, 0,
                               0, ncol_ci1buf, nlinka, clink_indexa, written);
        }
        FCI_PROFILE_END(FCI_PROFILE_SCATTER, contraction);
}

// ci0a and ci1a ~ (stra,interb)
// ci0b and ci1b ~ (intera,strb)
static void loop_c2e_symm(double *eri, double *ci0a, double *ci0b,
                          double *ci1a, double *ci1b, double *t1buf,
                          double **ci1bufs, unsigned char **written_rows,
                          int nnorb, int beta_block, int na, int nb,
                          int na_intermediate, int nb_intermediate,
                          int nlinka, int nlinkb, _LinkTrilT *clinka, _LinkTrilT *clinkb,
                          const BetaBlock *blocks
                          FCI_PROFILE_PARAMETER)
{
        int strk, ib;
        size_t blen;
        if (omp_get_num_threads() == 1) {
                // Reuse a strip of CI rows across beta tiles. A single writer
                // can scatter alpha contributions with the full CI row stride.
                const int strip = 32;
                for (int first = 0; first < na_intermediate; first += strip) {
                        int end = MIN(first + strip, na_intermediate);
                        for (ib = 0; ib < nb_intermediate; ib += beta_block) {
                                blen = MIN(beta_block, nb_intermediate-ib);
                                const BetaBlock *beta = blocks && nb > 0 ? blocks + ib/beta_block : NULL;
                                for (strk = first; strk < end; strk++) {
                                        ctr_rhf2esym_kern(eri, ci0a, ci0b, na > 0 ? ci1a+ib : ci1a,
                                                          ci1b, t1buf, nb_intermediate, blen, strk, ib,
                                                          nnorb, nb_intermediate, na, nb,
                                                          nlinka, nlinkb, clinka, clinkb, NULL, beta
                                                          FCI_PROFILE_FORWARD);
                                }
                        }
                }
                return;
        }
        int worker = omp_get_thread_num();
        double *ci1buf = ci1bufs[worker];
        unsigned char *written = written_rows[worker];
        if (na > 0) {
                for (ib = 0; ib < nb_intermediate; ib += beta_block) {
                        blen = MIN(beta_block, nb_intermediate-ib);
                        FCI_PROFILE_START(tile);
                        // Initialize the numeric rows as each worker first writes them.
                        memset(written, 0, na);
                        FCI_PROFILE_END(FCI_PROFILE_CLEAR, tile);
#ifdef PYSCF_OPT_PROFILE
#pragma omp for schedule(static) nowait
#else
#pragma omp for schedule(static)
#endif
                        for (strk = 0; strk < na_intermediate; strk++) {
                                ctr_rhf2esym_kern(eri, ci0a, ci0b, ci1buf, ci1b, t1buf,
                                                  blen, blen, strk, ib,
                                                  nnorb, nb_intermediate, na, nb,
                                                  nlinka, nlinkb, clinka, clinkb, written, NULL
                                                  FCI_PROFILE_FORWARD);
                        }
                        FCI_PROFILE_START(sync);
#ifdef PYSCF_OPT_PROFILE
// Time the original worksharing barrier explicitly.
#pragma omp barrier
#endif
#pragma omp barrier
                        FCI_PROFILE_NEXT(FCI_PROFILE_WAIT, sync);
                        _reduce(ci1a+ib, ci1bufs, written_rows, na, nb_intermediate, blen);
                        FCI_PROFILE_NEXT(FCI_PROFILE_REDUCE, sync);
// An explicit barrier to ensure ci1 is updated. Without barrier, there may
// occur race condition between FCIaxpy2d and ctr_rhf2esym_kern
#pragma omp barrier
                        FCI_PROFILE_END(FCI_PROFILE_WAIT, sync);
                }
        } else {
                for (ib = 0; ib < nb_intermediate; ib += beta_block) {
                        blen = MIN(beta_block, nb_intermediate-ib);
#ifdef PYSCF_OPT_PROFILE
#pragma omp for schedule(static) nowait
#else
#pragma omp for schedule(static)
#endif
                        for (strk = 0; strk < na_intermediate; strk++) {
                                ctr_rhf2esym_kern(eri, ci0a, ci0b, ci1buf, ci1b, t1buf,
                                                  blen, blen, strk, ib,
                                                  nnorb, nb_intermediate, na, nb,
                                                  nlinka, nlinkb, clinka, clinkb, written, NULL
                                                  FCI_PROFILE_FORWARD);
                        }
#ifdef PYSCF_OPT_PROFILE
                        FCI_PROFILE_START(sync);
#pragma omp barrier
                        FCI_PROFILE_END(FCI_PROFILE_WAIT, sync);
#endif
                }
        }
}

void FCIcontract_2e_symm1(double *eris, double *ci0, double *ci1,
                          int *eris_ir_dims, int *ci_ir_size,
                          int *nas, int *nbs, int *linka, int *linkb,
                          int norb, int nlinka, int nlinkb, int nirreps, int wfnsym)
{
        int i;
        int na = 0;
        int nb = 0;
        int max_pairs = 1;
        int *linka_loc = malloc(sizeof(int) * (nirreps*3+3));
        int *linkb_loc = linka_loc + nirreps + 1;
        int *eris_loc = linkb_loc + nirreps + 1;
        // Individual blocks fit in int, but their concatenation can exceed INT_MAX.
        size_t ci_loc[nirreps+1];
        linka_loc[0] = 0;
        linkb_loc[0] = 0;
        eris_loc[0] = 0;
        ci_loc[0] = 0;
        for (i = 0; i < nirreps; i++) {
                na = MAX(nas[i], na);
                nb = MAX(nbs[i], nb);
                max_pairs = MAX(eris_ir_dims[i], max_pairs);
                linka_loc[i+1] = linka_loc[i] + nas[i] * nlinka * 4;
                linkb_loc[i+1] = linkb_loc[i] + nbs[i] * nlinkb * 4;
                eris_loc[i+1] = eris_loc[i] + eris_ir_dims[i]*eris_ir_dims[i];
                ci_loc[i+1] = ci_loc[i] + ci_ir_size[i];
        }

        // Widen small DGEMMs only when both intermediate panels fit in 384 KiB.
        const size_t panel_pair_bytes = 2 * sizeof(double) * max_pairs * STRB_BLKSIZE;
        const int block_multiple = MIN(3, MAX(1, (384 * 1024) / panel_pair_bytes));
        const int beta_block = block_multiple * STRB_BLKSIZE;
        _LinkTrilT *clinka, *clinkb;
        double *ci1bufs[MAX_THREADS];
        unsigned char *written_rows[MAX_THREADS];
#ifdef PYSCF_OPT_PROFILE
        double records[MAX_THREADS][FCI_PROFILE_COUNT];
        int profile_threads = 1;
#endif
#pragma omp parallel
{
        int worker = omp_get_thread_num();
#ifdef PYSCF_OPT_PROFILE
        double profile[FCI_PROFILE_COUNT] = {0};
        if (worker == 0) {
                profile_threads = omp_get_num_threads();
        }
#endif
        const int serial = omp_get_num_threads() == 1;
        size_t tiles = ((size_t)nb + beta_block - 1) / beta_block;
        BetaBlock *blocks = serial && nlinkb ? malloc(tiles * sizeof(*blocks)) : NULL;
        BetaOffset *offsets = blocks ? malloc(sizeof(*offsets) * nlinkb * nb) : NULL;
#pragma omp single
        {
                clinka = malloc(sizeof(*clinka) * nlinka * na);
                clinkb = offsets ? NULL : malloc(sizeof(*clinkb) * nlinkb * nb);
        }
        size_t t1_count = (size_t)2 * beta_block * max_pairs + 2;
        double *t1buf = malloc(sizeof(double) * t1_count);
        double *ci1buf = NULL;
        if (!serial) {
                size_t ci1_count = (size_t)na * beta_block + 2;
                ci1buf = malloc(sizeof(double) * ci1_count + na);
                ci1bufs[worker] = ci1buf;
                written_rows[worker] = (unsigned char *)(ci1buf + ci1_count);
        }

        int ai_ir, t1_ir, intera_ir, interb_ir, stra_ir, strb_ir;
        for (intera_ir = 0; intera_ir < nirreps; intera_ir++) {
// TODO: pick_link_by_irrep to extract link_index for all nirreps in one pass
        for (ai_ir = 0; ai_ir < nirreps; ai_ir++) {
                if (eris_ir_dims[ai_ir] > 0) {
                        t1_ir = wfnsym ^ ai_ir;
                        interb_ir = t1_ir ^ intera_ir;
                        stra_ir = ai_ir ^ intera_ir;
                        strb_ir = ai_ir ^ interb_ir;
                        if (nas[intera_ir] > 0 && nbs[interb_ir] > 0 &&
                            (nas[stra_ir] > 0 || nbs[strb_ir] > 0)) {
FCI_PROFILE_START(links);
const int *links_a = linka + linka_loc[intera_ir];
const int *links_b = linkb + linkb_loc[interb_ir];
_LinkTrilT *beta_links = clinkb;
pick_link_by_irrep(clinka, links_a, nas[intera_ir], nlinka, ai_ir);
if (offsets) {
        pack_beta(blocks, offsets, links_b, nbs[interb_ir], nlinkb, ai_ir, beta_block);
} else if (links_a == links_b && nlinka == nlinkb && nas[intera_ir] == nbs[interb_ir]) {
        beta_links = clinka;
} else {
        pick_link_by_irrep(clinkb, links_b, nbs[interb_ir], nlinkb, ai_ir);
}
if (!serial) {
        // Publish both tables. The last tile in loop_c2e_symm synchronizes
        // all readers before the next irrep reuses this storage.
#pragma omp barrier
}
FCI_PROFILE_END(FCI_PROFILE_LINKS, links);
loop_c2e_symm(eris+eris_loc[ai_ir],
              ci0+ci_loc[stra_ir], ci0+ci_loc[wfnsym^strb_ir],
              ci1+ci_loc[stra_ir], ci1+ci_loc[wfnsym^strb_ir], t1buf, ci1bufs, written_rows,
              eris_ir_dims[ai_ir], beta_block, nas[stra_ir], nbs[strb_ir],
              nas[intera_ir], nbs[interb_ir], nlinka, nlinkb, clinka, beta_links,
              offsets ? blocks : NULL
              FCI_PROFILE_FORWARD);
                        }
                }
        } }
        free(ci1buf);
        free(t1buf);
        free(offsets);
        free(blocks);
#ifdef PYSCF_OPT_PROFILE
        memcpy(records[worker], profile, sizeof(profile));
#endif
}
        free(clinka);
        free(clinkb);
        free(linka_loc);
#ifdef PYSCF_OPT_PROFILE
        fci_profile_write(records, profile_threads);
#endif
}
