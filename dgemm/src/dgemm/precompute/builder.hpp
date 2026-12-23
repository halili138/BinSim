#pragma once
#include "bshu/svd2/cache.hpp"

#include "occupation_rows.hpp"
#include "space.hpp"
#include "../common/thread_groups.hpp"
#include "common/svd2/x2_polynomial.hpp"
#include "x4_factor_selection.hpp"
#include <optional>

namespace svd2::windowed::precompute
{
	inline bool mixed_coupling(const Coupling<double>& group)
	{
		return popcnt(group.ax) == 2 && popcnt(group.bx) == 2 && group.core.rows == 1 && group.core.cols == 1;
	}

	inline void mark_coverage(std::span<uint8_t> covered, std::span<const size_t> couplings)
	{
		for (const auto id : couplings)
			covered[id] = 1;
	}

	class Builder
	{
	  public:
		// Borrow the shared preparation input. Only the input Builder reads numerical sections.
		static const Compiled<double>& factors(bshu::InputBuilder& input)
		{
			return input.factors();
		}

		Builder(Space& tables, const ::Space& ci, const Compiled<double>& op, int workers);

		const PureNuma& pure_numa(const ThreadGroups& placement);
		const MixedLaneJobs& mixed_lane_jobs(const ThreadGroups& placement);
		const SocketReplica& socket_replica(const ThreadGroups& placement);

		void release_axis_work(bool keep_panel_indices);

		const DiagonalFactors& diagonal();
		const DiagonalSubsets* diagonal_subsets();
		const x2::Edges& x2_edges();
		const x2::Fields& x2_fields();
		const PureX4Panels& x4_panels();
		const MixedFactors& mixed_factors();
		const MixedAlphaRoutes& mixed_alpha_routes();
		const MixedLaneBeta& mixed_lane_beta();

	  private:
		size_t mixed_pair_count() const;
		BlockRoute mixed_pair(size_t id) const;

		struct X2Terms
		{
			std::array<std::vector<cuda_hv::PureX2Factor>, 2> sides;
			std::vector<size_t> couplings;
		};

		const X2Terms& x2_terms();
		const std::array<OccupationRows, 2>& occupation_rows();

		template <class T>
		const T& publish(Entry entry, auto& slot, std::unique_ptr<T> table)
		{
			const auto bytes			= sizeof(T) + table->dynamic_bytes();
			tables.usage[size_t(entry)] = { 1, bytes };
			slot						= std::move(table);
			return *slot;
		}

		Space& tables;
		const ::Space& space;
		const Compiled<double>& op;
		int workers;
		std::optional<X2Terms> x2_source;
		std::optional<std::array<OccupationRows, 2>> row_index;
	};
}
