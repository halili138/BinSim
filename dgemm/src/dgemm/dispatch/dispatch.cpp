#include "dispatch.hpp"

namespace svd2::windowed
{
	namespace
	{
		void require_cpu()
		{
			require(__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq")
						&& __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx2")
						&& __builtin_cpu_supports("fma"),
					"Spectator DGEMM requires AVX-512F/DQ/VL, AVX2 and FMA");
		}
	}

	PreparedHv prepare_hv(const Space& space, const Compiled<double>& op, int workers)
	{
		require(workers > 0, "Expected a positive Hv worker count");
#if !defined(__AVX512F__) || !defined(__AVX512DQ__) || !defined(__FMA__)
		throw std::runtime_error("Single-node DGEMM requires a build with AVX-512F/DQ and FMA");
#endif
		require_cpu();
		PreparedHv result;
		result.pure_placement = ThreadGroups::require_bound(workers);
		precompute::Builder build(result.tables, space, op, workers);
		std::vector<uint8_t> covered(op.groups.size());

		result.mixed = mixed_alpha_lane::Call::prepare(build, covered);
#ifndef BINSIM_CASSCF
		// CASSCF still needs the channel order to refresh weights after orbital rotations.
		result.tables.release_mixed_factors();
#endif
		build.pure_numa(result.pure_placement);
		result.mixed.bind(build, result.pure_placement);
		result.x2	   = x2::SpectatorCall::prepare(build, covered);
		result.subsets = diagonal::SubsetCall::prepare(build);
		if (!result.subsets)
			result.diagonal = diagonal::FactoredCall::prepare(build);
		result.x4 = x4::QuartetCall::prepare(build, covered);
		require(std::ranges::all_of(covered, [](uint8_t value) { return value != 0; }),
				"Uncovered coupling in windowed Hv");
		const bool replicate = result.pure_placement.sockets.size() == 2;
#ifndef BINSIM_CASSCF
		// CASSCF also uses these block indices to locate each table during an update.
		build.release_axis_work(replicate);
#endif
		if (replicate)
			build.socket_replica(result.pure_placement);

		return result;
	}

	size_t PreparedHv::bytes() const
	{
		size_t bytes = x2.binding_bytes() + x4.binding_bytes();
		for (const auto& entry : tables.usage)
			bytes += entry.bytes;
		return bytes;
	}
}
