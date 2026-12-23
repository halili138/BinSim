#include "diagonal.hpp"
#include "bshu/blas_threads.hpp"
#include "common/svd2/prepare.hpp"
#include <array>

namespace svd2
{
	// Only diagonal factors are expanded. No global Runtime preparation, Hvec,
	// or additional determinant-sized temporary is needed. Output is beta-fast.
	void expand_diagonal(const ::Space& space,
						 std::span<const Retained<double>> factors,
						 std::span<const size_t> ids,
						 std::span<double> values)
	{
		for (size_t id : ids)
		{
			const auto& b	   = space.blocks.at(id);
			const size_t count = product(b.na, b.nb);
			require(count <= values.size(), "Local CI diagonal is too short");
			auto* output = values.data();
			if (factors.empty())
			{
#pragma omp parallel for schedule(static)
				for (size_t i = 0; i < count; ++i)
					output[i] = 0;
			}
			bool first = true;
			for (const auto& g : factors)
			{
				Matrix<double> da(b.na, g.wa.cols), db(b.nb, g.wb.cols);
				std::array<svd2::PhaseJob<Mask, double>, 2> jobs{
					svd2::PhaseJob<Mask, double>{ space.alpha.strings.data(),
												  space.alpha.order.data() + space.alpha.offsets[b.ai],
												  nullptr,
												  g.az.data(),
												  g.wa.data.data(),
												  da.data.data(),
												  int64_t(b.na),
												  int64_t(g.az.size()),
												  int64_t(g.wa.cols),
												  int64_t(b.na) },
					svd2::PhaseJob<Mask, double>{ space.beta.strings.data(),
												  space.beta.order.data() + space.beta.offsets[b.bi],
												  nullptr,
												  g.bz.data(),
												  g.wb.data.data(),
												  db.data.data(),
												  int64_t(b.nb),
												  int64_t(g.bz.size()),
												  int64_t(g.wb.cols),
												  int64_t(b.nb) }
				};
				svd2::phases<false>(jobs.data(), jobs.size());
				ScopedBlasThreads threads;
				cblas_dgemm(CblasColMajor,
							CblasNoTrans,
							CblasTrans,
							blas_size(b.nb),
							blas_size(b.na),
							blas_size(g.wa.cols),
							1.,
							db.data.data(),
							blas_size(b.nb),
							da.data.data(),
							blas_size(b.na),
							first ? 0. : 1.,
							output,
							blas_size(b.nb));
				first = false;
			}
			values = values.subspan(count);
		}
		require(values.empty(), "Local CI diagonal is too long");
	}
}
