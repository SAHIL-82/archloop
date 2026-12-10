/* Interface between kpc_harness.c and a kernel driver translation unit. */
#ifndef ARCHLOOP_KPC_HARNESS_H
#define ARCHLOOP_KPC_HARNESS_H

#ifdef __cplusplus
extern "C" {
#endif

void archloop_setup(void);        /* allocate and initialise buffers, once */
void archloop_run(long reps);     /* call the kernel `reps` times */
long archloop_elements(void);     /* elements processed by one call */

#ifdef __cplusplus
}
#endif

#endif
