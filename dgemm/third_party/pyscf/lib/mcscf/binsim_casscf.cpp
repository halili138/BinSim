// In-process real, spin-free PySCF contractions with a persistent WindowedHv.
#include "dgemm/dispatch/hvec.hpp"
#include "dgemm/precompute/beta_spans.hpp"
#include <cstdio>
#include <map>

namespace svd2::windowed
{
	namespace
	{
		Mask bit(int i)
		{
			return Mask(1) << i;
		}

		struct Pair
		{
			int p, q;

			explicit Pair(Mask flip) : p(std::countr_zero(flip)), q(std::bit_width(flip) - 1)
			{}
		};

		// Unit factors describe support, including coefficients that happen to be zero
		// at the current orbitals. No numerical Hv is allowed before the first update.
		Compiled<double> topology(const Space& space, std::vector<Pair>& singles)
		{
			constexpr size_t width = size_t(std::numeric_limits<PureX4SourceIndex>::max()) + 1;
			for (const auto& block : space.blocks)
				require(std::max(block.na, block.nb) <= width,
						"CASSCF bucket too wide, build with -DBINSIM_DGEMM_WIDE_X4_INDICES=ON");
			const auto doubles = [&](int ne) { return ne >= 2 && ne <= space.norb - 2; };
			Compiled<double> op;
			op.norb	 = space.norb;
			op.order = space.order;
			Matrix<double> unit(1, 1);
			unit(0, 0)	   = 1.;
			auto& diagonal = op.diagonal.emplace_back();
			diagonal.az	   = { 0 };
			diagonal.wa	   = unit;
			diagonal.wb	   = Matrix<double>(space.norb, 1);
			for (int i = 0; i < space.norb; ++i)
				diagonal.bz.push_back(bit(i));

			op.alpha.push_back({ 0, 2, { 0 }, unit });
			op.beta.push_back({ 0, 1, { 0 }, unit });
			const auto pure = [&](Mask flip, Mask phase)
			{
				const auto id = op.alpha.size();
				op.alpha.push_back({ flip, 1, { phase }, unit });
				op.beta.push_back({ flip, 2, { phase }, unit });
				op.groups.push_back({ flip, 0, id, 0, unit });
				op.groups.push_back({ 0, flip, 0, id, unit });
			};
			for (int i = 0; i < space.norb; ++i)
				for (int j = 0; j < i; ++j)
				{
					const Mask flip	 = bit(i) | bit(j);
					const auto phase = precompute::orbitals_between(flip);
					// A mixed factor on each axis declares one entire row and column
					// of the rectangular mixed weight matrix.
					const auto id = op.alpha.size();
					op.alpha.push_back({ flip, 3, { phase }, unit });
					op.beta.push_back({ flip, 3, { phase }, unit });
					op.groups.push_back({ flip, flip, id, id, unit });
					if (!space.a_physical_masks(flip))
					{
						singles.emplace_back(flip);
						pure(flip, phase);
					}
					if (!doubles(space.na) && !doubles(space.nb))
						continue;
					for (int k = 0; k < j; ++k)
						for (int l = 0; l < k; ++l)
						{
							const Mask four = flip | bit(k) | bit(l);
							if (!space.a_physical_masks(four))
								pure(four, 0);
						}
				}
			return op;
		}

		// Chemists' (pq|rs), C order. Exchange of q and s absorbs a minus sign.
		uint32_t index(int n, int p, int q, int r, int s)
		{
			return ((p * n + q) * n + r) * n + s;
		}

		uint32_t double_excitation(int n, Mask from, Mask to)
		{
			const Mask removed = from & ~to, added = to & ~from;
			const Pair r(removed), a(added);
			// Annihilate the lower orbital first and create the higher one first.
			// Each pair contributes the parity of common occupations between its endpoints.
			const Mask between = precompute::orbitals_between(removed) ^ precompute::orbitals_between(added);
			return (popcnt(between & from & to) & 1) ? index(n, a.p, r.q, a.q, r.p) : index(n, a.p, r.p, a.q, r.q);
		}

		struct Integrals
		{
			int n;
			const double *h, *eri;
			std::span<double> antisymmetric;

			Integrals(int n, const double* one, const double* two, std::span<double> buffer)
				: n(n),
				  h(one),
				  eri(two),
				  antisymmetric(buffer)
			{
				for (int p = 0; p < n; ++p)
					for (int q = 0; q < n; ++q)
						for (int r = 0; r < n; ++r)
							for (int s = 0; s < n; ++s)
							{
								const auto i	 = index(n, p, q, r, s);
								antisymmetric[i] = eri[i] - eri[index(n, p, s, r, q)];
							}
			}

			double diagonal(Mask state) const
			{
				double e = 0.;
				for (; state; state &= state - 1)
				{
					const int p = std::countr_zero(state);
					e += h[p * n + p];
					for (Mask rest = state & (state - 1); rest; rest &= rest - 1)
					{
						const int q = std::countr_zero(rest);
						e += antisymmetric[index(n, p, p, q, q)];
					}
				}
				return e;
			}

			double field(Mask state, int p, int q, bool same_spin) const
			{
				const auto* values = same_spin ? antisymmetric.data() : eri;
				double result	   = same_spin ? h[p * n + q] : 0.;
				for (; state; state &= state - 1)
				{
					const int k = std::countr_zero(state);
					result += values[index(n, p, q, k, k)];
				}
				return result;
			}
		};
	}

	class CasscfHv
	{
		const Space space;
		std::vector<Pair> singles;
		WindowedHv hv;
		std::vector<double> antisymmetric;
		std::vector<int32_t> mixed_indices;
		bool ready = false;

		void update_panels(size_t id, size_t side)
		{
			auto& x4		  = *hv.prepared.tables.x4_panels;
			const auto& refs  = x4.by_pair[id];
			const auto& block = space.blocks[id];
			// Shared support alone does not imply identical occupations. Both axes
			// use the same orbital labels, so also check electron count and bucket.
			const bool both = refs[0] == refs[1] && space.na == space.nb && block.ai == block.bi;
			if (both && side)
				return;

			const auto& axis  = side ? space.beta : space.alpha;
			const auto bucket = side ? block.bi : block.ai;
			const auto ref	  = refs[side];
			auto& panels	  = x4.panels[ref];
			precompute::parallel_for(
				panels.size(),
				hv.workers,
				[&](size_t i)
				{
					auto& panel	 = panels[i];
					auto& values = panel.weights[side];
					// Follow the existing quartet order directly. A short final quartet
					// uses panel.rows as a sentinel and never sets those lane bits.
					for (const auto& group : panel.quartets)
					{
						std::array<Mask, 4> targets{};
						for (size_t lane = 0; lane < targets.size(); ++lane)
							if (group.rows[lane] < panel.rows)
								targets[lane] = axis.at(bucket, panel.first + group.rows[lane]);
						auto weight = group.weight;
						for (unsigned mask = 1; mask < 16; ++mask)
							for (auto pos = group.offsets[mask - 1]; pos < group.offsets[mask]; ++pos)
							{
								const auto from = axis.at(bucket, panel.sources[pos]);
								for (unsigned lanes = mask; lanes; lanes &= lanes - 1)
								{
									const auto to	 = targets[std::countr_zero(lanes)];
									values[weight++] = antisymmetric[double_excitation(space.norb, from, to)];
								}
							}
					}
					if (both)
						std::ranges::copy(values, panel.weights[1].begin());
					if (auto& copy = hv.prepared.tables.socket_replica)
					{
						auto& replica = copy->x4.panels[ref][i].weights;
						std::ranges::copy(values, replica[side].begin());
						if (both)
							std::ranges::copy(values, replica[1].begin());
					}
				});
		}

		// Match Builder::mixed_lane_beta's shift-major, signed row layout.
		void bind_mixed()
		{
			const auto& factors = *hv.prepared.tables.mixed_factors;
			std::map<Mask, std::vector<Pair>> columns;
			for (const auto& hop : factors.beta)
				columns[space.beta.label_masks(hop.flip)].emplace_back(hop.flip);
			for (const auto& [shift, pairs] : columns)
				for (const auto& hop : factors.alpha)
				{
					const Pair a(hop.flip);
					// Both pairs are off-diagonal, so the index is nonzero.
					for (int sign : { 1, -1 })
						for (const auto b : pairs)
							mixed_indices.push_back(sign * int(index(space.norb, a.p, a.q, b.p, b.q)));
				}
			require(mixed_indices.size() == hv.prepared.tables.mixed_lane_beta->weights.size(),
					"Inconsistent CASSCF mixed layout");
		}

		void update_axis(size_t id, size_t side, const Integrals& integrals)
		{
			const auto& block = space.blocks[id];
			const auto& axis  = side ? space.beta : space.alpha;
			const auto bucket = side ? block.bi : block.ai;
			const auto rows	  = side ? block.nb : block.na;
			auto& tables	  = hv.prepared.tables;
			auto& diagonal = side ? tables.diagonal_subsets->beta[bucket] : tables.diagonal_subsets->alpha[bucket];
			auto& edges		  = tables.x2_edges->blocks[side][tables.x2_edges->by_pair[side][id]];
			// The same occupation is the spectator for an opposite-spin hop.
			auto& fields		 = tables.x2_fields->blocks[1 - side][tables.x2_fields->by_pair[1 - side][id]];
			constexpr auto width = x2::spectator_window;
			precompute::parallel_for(rows,
									 hv.workers,
									 [&](size_t row)
									 {
										 const Mask state  = axis.at(bucket, row);
										 const auto energy = integrals.diagonal(state);
										 if (side)
											 diagonal.columns[row].scalar = energy;
										 else
										 {
											 diagonal.field[row] = energy;
											 for (int p = 0; p < space.norb; ++p)
												 diagonal.field[(p + 1) * rows + row] =
													 integrals.field(state, p, p, false);
										 }
										 for (size_t k = edges.offsets[row]; k < edges.offsets[row + 1]; ++k)
										 {
											 auto& edge		   = edges.edges[k];
											 const auto [p, q] = singles[(edge.field_sign >> 1) - 1];
											 const double w	   = integrals.field(state, p, q, true);
											 edge.fixed		   = (edge.field_sign & 1) ? -w : w;
										 }
										 const auto base = row / width * (singles.size() + 1) * width + row % width;
										 for (size_t k = 0; k < singles.size(); ++k)
										 {
											 const auto [p, q]				= singles[k];
											 fields[base + (k + 1) * width] = integrals.field(state, p, q, false);
										 }
									 });
		}

	  public:
		CasscfHv(const CasscfHv&)			 = delete;
		CasscfHv& operator=(const CasscfHv&) = delete;

		CasscfHv(int n, int na, int nb, int sector, const std::vector<uint64_t>& labels, int threads)
			: space(n, na, nb, 8, sector, "aabb", labels, labels),
			  hv(space, topology(space, singles), threads),
			  antisymmetric(size_t(n) * n * n * n)
		{
			require(bool(hv.prepared.subsets), "CASSCF requires diagonal occupation tables");
			require(hv.x4_statistics().use_quartets, "CASSCF requires X4 quartet panels");
			bind_mixed();
			hv.prepared.tables.release_mixed_factors();
		}

		void update(const double* h, const double* eri)
		{
			ready = false;
			const Integrals integrals(space.norb, h, eri, antisymmetric);
			for (size_t i = 0; i < space.blocks.size(); ++i)
				for (size_t side = 0; side < 2; ++side)
				{
					update_axis(i, side, integrals);
					update_panels(i, side);
				}
			auto& weights = hv.prepared.tables.mixed_lane_beta->weights;
			std::ranges::transform(mixed_indices, weights.begin(), [&](int i) { return i > 0 ? eri[i] : -eri[-i]; });
			if (auto& copy = hv.prepared.tables.socket_replica)
				std::ranges::copy(weights, copy->beta.weights.begin());
			ready = true;
		}

		void apply(const double* input, double* output, size_t size)
		{
			require(ready, "CASSCF integrals have not been loaded");
			hv.apply({ input, size }, { output, size });
		}
	};
}

using svd2::windowed::CasscfHv;

namespace
{
	// Never propagate C++ exceptions through ctypes.
	const char* checked(const auto& work) noexcept
	{
		try
		{
			work();
			return nullptr;
		}
		catch (const std::exception& e)
		{
			thread_local char message[1024];
			std::snprintf(message, sizeof(message), "%s", e.what());
			return message;
		}
		catch (...)
		{
			return "Unknown BinSim CASSCF error";
		}
	}
}

extern "C"
{
	const char* binsim_casscf_create(CasscfHv** out,
									 int n,
									 int na,
									 int nb,
									 int sector,
									 const uint64_t* labels,
									 int workers)
	{
		return checked(
			[&]
			{
				require(n > 0 && n <= max_orbitals && labels && out, "Invalid CASSCF active space");
				*out = new CasscfHv(n, na, nb, sector, { labels, labels + n }, workers);
			});
	}

	void binsim_casscf_destroy(CasscfHv* plan)
	{
		delete plan;
	}

	const char* binsim_casscf_update(CasscfHv* plan, const double* h, const double* eri)
	{
		return checked(
			[&]
			{
				require(plan && h && eri, "Missing CASSCF plan or integrals");
				plan->update(h, eri);
			});
	}

	const char* binsim_casscf_apply(CasscfHv* plan, const double* input, double* output, size_t size)
	{
		return checked(
			[&]
			{
				require(plan && input && output, "Missing CASSCF plan or vectors");
				plan->apply(input, output, size);
			});
	}
}
