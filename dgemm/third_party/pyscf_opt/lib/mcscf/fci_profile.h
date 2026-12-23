#ifdef PYSCF_OPT_PROFILE
#include <stdio.h>

enum {
        FCI_PROFILE_LINKS,
        FCI_PROFILE_CLEAR,
        FCI_PROFILE_GATHER,
        FCI_PROFILE_DGEMM,
        FCI_PROFILE_SCATTER,
        FCI_PROFILE_REDUCE,
        FCI_PROFILE_WAIT,
        FCI_PROFILE_COUNT
};

#define FCI_PROFILE_PARAMETER , double *profile
#define FCI_PROFILE_FORWARD , profile
#define FCI_PROFILE_START(stamp) double stamp = omp_get_wtime()
#define FCI_PROFILE_END(phase, stamp) profile[phase] += omp_get_wtime() - (stamp)
#define FCI_PROFILE_NEXT(phase, stamp) do { \
        double now = omp_get_wtime(); \
        profile[phase] += now - (stamp); \
        (stamp) = now; \
} while (0)

/* Mean of worker elapsed times, including time blocked at explicit barriers. */
static void fci_profile_write(double records[][FCI_PROFILE_COUNT], int nthreads)
{
        double mean[FCI_PROFILE_COUNT] = {0};
        for (int worker = 0; worker < nthreads; worker++) {
                for (int phase = 0; phase < FCI_PROFILE_COUNT; phase++) {
                        mean[phase] += records[worker][phase] / nthreads;
                }
        }
        fprintf(stderr, "pyscf_opt_profile {\"threads\":%d,\"links_s\":%.9f,"
                "\"clear_s\":%.9f,\"gather_s\":%.9f,\"dgemm_s\":%.9f,"
                "\"scatter_s\":%.9f,\"reduce_s\":%.9f,\"barriers_s\":%.9f}\n",
                nthreads, mean[FCI_PROFILE_LINKS], mean[FCI_PROFILE_CLEAR],
                mean[FCI_PROFILE_GATHER], mean[FCI_PROFILE_DGEMM],
                mean[FCI_PROFILE_SCATTER], mean[FCI_PROFILE_REDUCE],
                mean[FCI_PROFILE_WAIT]);
}
#else
#define FCI_PROFILE_PARAMETER
#define FCI_PROFILE_FORWARD
#define FCI_PROFILE_START(stamp)
#define FCI_PROFILE_END(phase, stamp)
#define FCI_PROFILE_NEXT(phase, stamp)
#endif
