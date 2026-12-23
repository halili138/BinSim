#include "builder.hpp"
#include "beta_spans.hpp"
#include "common/svd2/alpha_lane_plan.hpp"
#include <map>

namespace svd2::windowed::precompute
{
	using cuda_hv::parity;

	namespace
	{
		inline Hop read_hop(const Axis& axis, const svd2::Factor<double>& factor)
		{
			const Mask flip = factor.mask, low = flip & -flip, sign_mask = orbitals_between(flip);
			Hop hop{ flip, 0., {} };
			require(popcnt(flip) == 2 && factor.q.cols == 1, "Expected a one-component orbital hop");
			for (Mask state : axis.strings)
			{
				if (popcnt(state & flip) != 1)
					continue;
				const double phase = svd2::cuda_hv::polynomial(state, factor.zs, factor.q.data);
				if (phase == 0. || !std::isfinite(phase))
					throw std::runtime_error("The orbital hop has a zero or nonfinite amplitude");
				const double magnitude = std::abs(phase);
				const int sign		   = phase * parity(sign_mask, state) > 0. ? 1 : -1;
				const bool direction   = (state & low) != 0;
				if (!hop.magnitude)
					hop.magnitude = magnitude;
				if (!hop.direction[direction])
					hop.direction[direction] = sign;
				if (hop.magnitude != magnitude || hop.direction[direction] != sign)
					throw std::runtime_error("Mixed factor is not a signed fermionic hop");
			}
			return hop;
		}

		std::vector<Hop> read_axis(const Axis& axis,
								   const std::vector<Factor<double>>& factors,
								   std::span<const Coupling<double>> groups,
								   decltype(&Coupling<double>::ai) id,
								   std::map<size_t, size_t>& ids,
								   int workers)
		{
			std::vector<size_t> indices;
			for (const auto& group : groups)
				if (mixed_coupling(group) && ids.try_emplace(group.*id, indices.size()).second)
					indices.push_back(group.*id);
			std::vector<Hop> hops(indices.size());
			precompute::parallel_for(indices.size(),
									 workers,
									 [&](size_t p) { hops[p] = read_hop(axis, factors.at(indices[p])); });
			return hops;
		}
	}

	const MixedFactors& Builder::mixed_factors()
	{
		if (tables.mixed_factors)
			return *tables.mixed_factors;
		auto factors = std::make_unique<MixedFactors>();
		std::map<size_t, size_t> pa, qb;
		auto& [alpha, beta, weights, couplings] = *factors;
		alpha = read_axis(space.alpha, op.alpha, op.groups, &Coupling<double>::ai, pa, workers);
		beta  = read_axis(space.beta, op.beta, op.groups, &Coupling<double>::bi, qb, workers);
		if (space.norb > 1)
			require(!alpha.empty() && !beta.empty(), "Expected mixed spectator channels");
		weights.resize(alpha.size() * 2 * beta.size());
		for (size_t id = 0; id < op.groups.size(); ++id)
		{
			const auto& group = op.groups[id];
			if (!mixed_coupling(group))
				continue;
			const size_t p = pa.at(group.ai), q = qb.at(group.bi);
			const double w = group.core(0, 0) * alpha[p].magnitude * beta[q].magnitude;
			weights[(2 * p) * beta.size() + q] += w;
			weights[(2 * p + 1) * beta.size() + q] -= w;
			couplings.push_back(id);
		}
		return publish(Entry::mixed_factors, tables.mixed_factors, std::move(factors));
	}

	const MixedAlphaRoutes& Builder::mixed_alpha_routes()
	{
		if (tables.mixed_alpha_routes)
			return *tables.mixed_alpha_routes;
		const auto& factors		 = mixed_factors();
		const auto& alpha		 = factors.alpha;
		const auto& rows		 = occupation_rows()[0];
		const size_t weight_step = factors.weights.size() <= UINT32_MAX ? factors.beta.size() : 1;
		auto routes				 = std::make_unique<MixedAlphaRoutes>();
		routes->by_pair.resize(mixed_pair_count(), SIZE_MAX);
		std::map<std::pair<size_t, size_t>, size_t> keys;
		std::vector<BlockRoute> distinct;
		for (size_t id = 0; id < routes->by_pair.size(); ++id)
		{
			const auto pair				 = mixed_pair(id);
			const auto& from			 = space.blocks[pair.source];
			const auto& to				 = space.blocks[pair.target];
			const auto [entry, inserted] = keys.try_emplace({ from.ai, to.ai }, distinct.size());
			routes->by_pair[id]			 = entry->second;
			if (inserted)
				distinct.push_back(pair);
		}
		routes->routes.resize(distinct.size());

		std::map<uint64_t, std::vector<size_t>> channels_by_shift;
		for (size_t p = 0; p < alpha.size(); ++p)
			channels_by_shift[space.alpha.label_masks(alpha[p].flip)].push_back(p);
		const auto& shifts = channels_by_shift;
		parallel_for(
			distinct.size(),
			workers,
			[&](size_t id)
			{
				const auto& from = space.blocks[distinct[id].source];
				const auto& to	 = space.blocks[distinct[id].target];
				const auto found = shifts.find(from.ga ^ to.ga);
				const auto channels =
					found == shifts.end() ? std::span<const size_t>{} : std::span<const size_t>(found->second);
				auto& route = routes->routes[id];
				for (size_t a = 0; a < to.na; ++a)
				{
					if (route.edges.size() > UINT32_MAX)
						throw std::overflow_error("Mixed alpha route offsets exceed 32 bits");
					route.offsets.push_back(route.edges.size());
					const Mask target = space.alpha.at(to.ai, a);
					for (size_t p : channels)
					{
						const auto& hop = alpha[p];
						if (popcnt(hop.flip & target) != 1)
							continue;
						const Mask source = target ^ hop.flip;
						const int sign	  = hop.direction[(source & (hop.flip & -hop.flip)) != 0]
									   * parity(orbitals_between(hop.flip), source);
						route.edges.push_back({ rows(from.ai, source), uint32_t((2 * p + (sign < 0)) * weight_step) });
					}
				}
				if (route.edges.size() > UINT32_MAX)
					throw std::overflow_error("Mixed alpha route offsets exceed 32 bits");
				route.offsets.push_back(route.edges.size());
			});
		return publish(Entry::mixed_alpha_routes, tables.mixed_alpha_routes, std::move(routes));
	}

	template <class Emit>
	static void visit_beta(const ::Space& ci,
						   const OccupationRows& rows,
						   BlockRoute pair,
						   const Hop& hop,
						   const Emit& emit)
	{
		const auto& from	 = ci.blocks[pair.source];
		const auto& to		 = ci.blocks[pair.target];
		const auto low		 = hop.flip & -hop.flip;
		const auto sign_mask = orbitals_between(hop.flip);
		for (size_t b = 0; b < from.nb; ++b)
		{
			const Mask state = rows.at(from.bi, b);
			if (popcnt(state & hop.flip) != 1)
				continue;
			const auto column = rows(to.bi, state ^ hop.flip);
			const int sign	  = hop.direction[(state & low) != 0] * cuda_hv::parity(sign_mask, state);
			emit(uint32_t(b), column, sign < 0);
		}
	}

	const MixedLaneBeta& Builder::mixed_lane_beta()
	{
		if (tables.mixed_lane_beta)
			return *tables.mixed_lane_beta;
		const auto& factors	  = mixed_factors();
		const auto& alpha	  = mixed_alpha_routes();
		const auto& beta_rows = occupation_rows()[1];
		auto result			  = std::make_unique<MixedLaneBeta>();

		// Group the signed weight columns once per symmetry shift, across all block pairs.
		std::map<Mask, std::vector<size_t>> channels;
		for (size_t q = 0; q < factors.beta.size(); ++q)
			channels[space.beta.label_masks(factors.beta[q].flip)].push_back(q);
		std::map<Mask, size_t> offsets;
		result->weights.reserve(factors.weights.size());
		for (const auto& [shift, ids] : channels)
		{
			offsets[shift] = result->weights.size();
			for (size_t p = 0; p < 2 * factors.alpha.size(); ++p)
				for (const auto q : ids)
					result->weights.push_back(factors.weights[p * factors.beta.size() + q]);
		}

		std::map<std::pair<size_t, size_t>, size_t> layouts;
		for (size_t id = 0; id < mixed_pair_count(); ++id)
		{
			const auto pair = mixed_pair(id);
			if (alpha.at(id).edges.empty())
				continue;
			const auto& a	 = alpha.at(id);
			const auto& from = space.blocks[pair.source];
			const auto& to	 = space.blocks[pair.target];
			const auto shift = from.gb ^ to.gb;
			const auto found = channels.find(shift);
			if (found == channels.end())
				continue;
			require(from.nb <= INT_MAX && to.nb <= INT_MAX && to.na <= UINT32_MAX,
					"Mixed lane bucket exceeds 32-bit routes");
			require(to.nb <= uint64_t(std::numeric_limits<PureX4SourceIndex>::max()) + 1,
					"Mixed lane bucket exceeds this build's index capacity");
			const auto& ids			  = found->second;
			const auto [it, inserted] = layouts.try_emplace({ from.bi, to.bi }, result->layouts.size());
			if (inserted)
			{
				auto& layout		 = result->layouts.emplace_back();
				layout.channels		 = ids.size();
				layout.weight_offset = offsets.at(shift);
				alpha_lane::build(layout,
								  [&](size_t q, const auto& emit)
								  {
									  visit_beta(space,
												 beta_rows,
												 pair,
												 factors.beta[ids[q]],
												 [&](uint32_t source, uint32_t target, bool negative)
												 { emit(source, PureX4SourceIndex(target), negative); });
								  });
			}
			const auto& layout = result->layouts[it->second];
			if (layout.lane_edges.empty())
				continue;
			size_t max_k = 0;
			for (size_t r = 0; r < to.na; ++r)
				max_k = std::max(max_k, size_t(a.offsets[r + 1] - a.offsets[r]));
			result->useful_madds += uint64_t(a.edges.size()) * layout.lane_edges.size();
			const size_t width = (layout.target_width + 7) / 8 * 8;
			result->max_terms  = std::max(result->max_terms, max_k);
			result->workspace  = std::max(result->workspace, 8 * (width + max_k * (8 + ids.size())) + ids.size());
			result->routes.push_back({ pair.source, pair.target, id, it->second });
		}
		return publish(Entry::mixed_lane_beta, tables.mixed_lane_beta, std::move(result));
	}

}
