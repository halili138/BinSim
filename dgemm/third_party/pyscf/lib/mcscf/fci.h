/* Extracted from PySCF 2.8.0 lib/mcscf/fci.h. */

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

#include <stdint.h>
#define MAX_THREADS     256

typedef struct {
        unsigned int addr;
        unsigned short ia;
        int8_t sign;
        int8_t _padding;
} _LinkTrilT;

#define EXTRACT_SIGN(I) (I.sign)
#define EXTRACT_ADDR(I) (I.addr)
#define EXTRACT_IA(I)   (I.ia)

void FCIcompress_link_tril(_LinkTrilT *clink, int *link_index,
                           int nstr, int nlink);
