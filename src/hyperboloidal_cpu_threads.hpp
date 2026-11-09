#pragma once
#include <algorithm>
#include <cstdlib>
#ifdef _OPENMP
#include <omp.h>
#endif
// Small independent-point kernels. Honor an explicit OpenMP thread policy;
// otherwise avoid oversubscribing BLAS and concurrent diagnostic processes.
inline int hyperboloidal_cpu_threads() {
#ifdef _OPENMP
  return std::getenv("OMP_NUM_THREADS") ? omp_get_max_threads()
                                      : std::min(4, omp_get_max_threads());
#else
  return 1;
#endif
}
