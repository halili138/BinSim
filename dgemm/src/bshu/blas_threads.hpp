#pragma once
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <omp.h>
#include <stdexcept>

extern "C"
{
	void openblas_set_num_threads(int);
	int openblas_get_num_threads(void);
}

enum class BlasThreadMode
{
	OpenMP,
	Single
};

// OpenBLAS settings are process-wide. These scopes serialize with each other;
// callers must also exclude concurrent BLAS calls or setters outside a scope.
// Use one BLAS thread inside an existing OpenMP team, otherwise select either
// the caller's OpenMP limit or one thread. Restore both settings on every exit.
class ScopedBlasThreads
{
  public:
	explicit ScopedBlasThreads(BlasThreadMode mode = BlasThreadMode::OpenMP)
		: lock(mutex()),
		  previous_blas(openblas_get_num_threads()),
		  previous_omp(omp_get_max_threads())
	{
		const int requested = mode == BlasThreadMode::Single || omp_in_parallel() ? 1 : previous_omp;
		openblas_set_num_threads(requested);
		if (openblas_get_num_threads() != requested)
		{
			restore();
			throw std::runtime_error("OpenBLAS did not accept the requested thread count");
		}
	}

	~ScopedBlasThreads()
	{
		restore();
	}

	ScopedBlasThreads(const ScopedBlasThreads&)			   = delete;
	ScopedBlasThreads& operator=(const ScopedBlasThreads&) = delete;

  private:
	static std::recursive_mutex& mutex()
	{
		static std::recursive_mutex value;
		return value;
	}

	void restore() const
	{
		openblas_set_num_threads(previous_blas);
		// OpenMP builds of OpenBLAS may also change the calling task's ICV.
		omp_set_num_threads(previous_omp);
	}

	std::unique_lock<std::recursive_mutex> lock;
	int previous_blas, previous_omp;
};

// OpenBLAS 的多线程会和外层 OpenMP 叠加, 入口处固定为单线程并回读确认.
// 成功时不输出; 回读失败只写 stderr 并退出.
inline void pin_openblas_single_thread()
{
	openblas_set_num_threads(1);
	const int threads = openblas_get_num_threads();
	if (threads != 1)
	{
		std::fprintf(stderr, "OpenBLAS is not single-threaded (threads=%d)\n", threads);
		std::exit(1);
	}
}
