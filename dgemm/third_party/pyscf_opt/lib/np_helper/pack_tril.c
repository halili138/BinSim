/* Extracted from PySCF 2.8.0 lib/np_helper/pack_tril.c. */

/* Copyright 2014-2018 The PySCF Developers. All Rights Reserved.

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

#include "stdlib.h"
#include <complex.h>
#include "config.h"
#include "np_helper.h"

/* out += in[idx[:,None],idy] */
void NPdtake_2d(double *out, double *in, int *idx, int *idy,
                int odim, int idim, int nx, int ny)
{
#pragma omp parallel default(none) \
        shared(out, in, idx,idy, odim, idim, nx, ny)
{
        size_t i, j;
        double *pin;
#pragma omp for schedule (static)
        for (i = 0; i < nx; i++) {
                pin = in + (size_t)idim * idx[i];
                for (j = 0; j < ny; j++) {
                        out[i*odim+j] = pin[idy[j]];
                }
        }
}
}

void NPztake_2d(double complex *out, double complex *in, int *idx, int *idy,
                int odim, int idim, int nx, int ny)
{
#pragma omp parallel default(none) \
        shared(out, in, idx,idy, odim, idim, nx, ny)
{
        size_t i, j;
        double complex *pin;
#pragma omp for schedule (static)
        for (i = 0; i < nx; i++) {
                pin = in + (size_t)idim * idx[i];
                for (j = 0; j < ny; j++) {
                        out[i*odim+j] = pin[idy[j]];
                }
        }
}
}

/* out[idx[:,None],idy] += in */
void NPdtakebak_2d(double *out, double *in, int *idx, int *idy,
                   int odim, int idim, int nx, int ny, int thread_safe)
{
        if (thread_safe) {
#pragma omp parallel default(none) \
        shared(out, in, idx,idy, odim, idim, nx, ny)
{
        size_t i, j;
        double *pout;
#pragma omp for schedule (static)
        for (i = 0; i < nx; i++) {
                pout = out + (size_t)odim * idx[i];
                for (j = 0; j < ny; j++) {
                        pout[idy[j]] += in[i*idim+j];
                }
        }
}
        } else {
                size_t i, j;
                double *pout;
                for (i = 0; i < nx; i++) {
                        pout = out + (size_t)odim * idx[i];
                        for (j = 0; j < ny; j++) {
                                pout[idy[j]] += in[i*idim+j];
                        }
                }
        }
}

void NPztakebak_2d(double complex *out, double complex *in, int *idx, int *idy,
                   int odim, int idim, int nx, int ny, int thread_safe)
{
        if (thread_safe) {
#pragma omp parallel default(none) \
        shared(out, in, idx,idy, odim, idim, nx, ny)
{
        size_t i, j;
        double complex *pout;
#pragma omp for schedule (static)
        for (i = 0; i < nx; i++) {
                pout = out + (size_t)odim * idx[i];
                for (j = 0; j < ny; j++) {
                        pout[idy[j]] += in[i*idim+j];
                }
        }
}
        } else {
                size_t i, j;
                double complex *pout;
                for (i = 0; i < nx; i++) {
                        pout = out + (size_t)odim * idx[i];
                        for (j = 0; j < ny; j++) {
                                pout[idy[j]] += in[i*idim+j];
                        }
                }
        }
}
