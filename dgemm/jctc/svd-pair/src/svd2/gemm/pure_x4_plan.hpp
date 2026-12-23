#pragma once

#include "svd2/compiler.hpp"
#include "svd2/gemm/pure_x4_kernel.hpp"
#include "space.hpp"
#include <array>
#include <functional>
#include <span>

// CPU Hvec port from v1.12.1 at 57da721.
namespace svd2
{

	struct CpuPureX4PlanInfo
	{
		uint64_t eligible_groups_a				 = 0;
		uint64_t eligible_groups_b				 = 0;
		uint64_t candidate_panels				 = 0;
		uint64_t accepted_panels_a				 = 0;
		uint64_t accepted_panels_b				 = 0;
		uint64_t shape_fallback_panels			 = 0;
		uint64_t density_fallback_panels		 = 0;
		uint64_t candidate_edges				 = 0;
		uint64_t accepted_edges					 = 0;
		uint64_t nonzero_weights				 = 0;
		uint64_t index16_panels					 = 0;
		uint64_t index32_panels					 = 0;
		uint64_t sparse_panels_a				 = 0;
		uint64_t sparse_capacity_fallback_panels = 0;
		size_t sparse_coefficient_bytes			 = 0;
		size_t sparse_index_bytes				 = 0;
		size_t sparse_saved_bytes				 = 0;
		size_t coefficient_bytes				 = 0;
		size_t index_bytes						 = 0;
		size_t metadata_bytes					 = 0;
		size_t preparation_peak_bytes			 = 0;
		size_t temporary_peak_bytes				 = 0;
		double identity_leakage_norm			 = 0;
		double max_identity_leakage				 = 0;
	};

	// An optional cache of selected contributions, not a replacement group list.
	// A disabled panel leaves all of its selected contributions on gather.
	class CpuPureX4Plan
	{
		struct Factor
		{
			Mask mask = 0;
			std::span<const Mask> zs;
			AlignedVector<double> values;

			double coefficient(Mask source) const
			{
				double value = 0;
				for (size_t z = 0; z < zs.size(); ++z)
					value += (std::popcount(zs[z] & source) & 1) ? -values[z] : values[z];
				return value;
			}
		};

		using Buckets = std::vector<std::vector<CpuPureX4Panel>>;
		std::array<Buckets, 2> panels;
		std::vector<const double*> selected_cores;
		CpuPureX4PlanInfo statistics;
		bool measure	 = false;
		size_t retained	 = 0;
		size_t temporary = 0;

		static size_t add(size_t a, size_t b)
		{
			require(b <= std::numeric_limits<size_t>::max() - a, "CPU X4 preparation size overflow");
			return a + b;
		}

		// Pure accounting: the plan is no longer admitted piecewise. A transient
		// allocation shares its lifetime with the retained payload, so the peak is
		// tracked per allocation instead of per panel.
		void account(size_t bytes, bool transient)
		{
			(transient ? temporary : retained) += bytes;
			statistics.preparation_peak_bytes = std::max(statistics.preparation_peak_bytes, add(retained, temporary));
			statistics.temporary_peak_bytes	  = std::max(statistics.temporary_peak_bytes, temporary);
		}

		void compress_alpha(CpuPureX4Panel& panel, size_t nonzero)
		{
			const size_t dense_bytes  = product(panel.weights.capacity(), sizeof(double));
			const size_t value_bytes  = product(nonzero, sizeof(double));
			const size_t column_bytes = product(nonzero, sizeof(uint32_t));
			const size_t row_bytes	  = product(size_t(panel.rows) + 1, sizeof(size_t));
			const size_t sparse_bytes = add(value_bytes, add(column_bytes, row_bytes));
			// This capacity gate is not a measured speed threshold. Keep dense W
			// unless CSR saves payload and fits while the old dense panel is alive.
			if (sparse_bytes >= dense_bytes)
			{
				++statistics.sparse_capacity_fallback_panels;
				return;
			}
			account(sparse_bytes, true);
			{
				AlignedVector<double> values(nonzero);
				std::vector<uint32_t> columns(nonzero);
				std::vector<size_t> offsets(size_t(panel.rows) + 1);
				size_t entry = 0;
				for (uint32_t row = 0; row < panel.rows; ++row)
				{
					offsets[row] = entry;
					for (uint32_t column = 0; column < panel.count; ++column)
					{
						const double value = panel.weights[size_t(row) * panel.count + column];
						if (value != 0.)
						{
							values[entry]	 = value;
							columns[entry++] = column;
						}
					}
				}
				offsets[panel.rows] = entry;
				panel.weights.swap(values);
				panel.columns.swap(columns);
				panel.row_offsets.swap(offsets);
			} // Destroy the old dense W before releasing its admitted bytes.
			temporary -= sparse_bytes;
			retained -= dense_bytes;
			retained = add(retained, sparse_bytes);
			++statistics.sparse_panels_a;
			statistics.sparse_coefficient_bytes += value_bytes;
			statistics.sparse_index_bytes += add(column_bytes, row_bytes);
			statistics.sparse_saved_bytes += dense_bytes - sparse_bytes;
		}

		static int side_of(const Coupling<double>& group, const Compiled<double>& op, const Space& space)
		{
			const bool alpha = group.bx == 0 && std::popcount(group.ax) == 4;
			const bool beta	 = group.ax == 0 && std::popcount(group.bx) == 4;
			if (!alpha && !beta)
				return -1;
			const auto& axis = alpha ? space.alpha : space.beta;
			if (axis.label_masks(alpha ? group.ax : group.bx) != 0)
				return -1;
			const auto& spectator = alpha ? op.beta[group.bi] : op.alpha[group.ai];
			if (!std::binary_search(spectator.zs.begin(), spectator.zs.end(), Mask(0)))
				return -1;
			return alpha ? 0 : 1;
		}

		// Reconstruct one row of Qa * T * Qb^T at a time. This avoids a second
		// group matrix and retains only the spectator identity component.
		bool select(const Coupling<double>& group,
					const Compiled<double>& op,
					int side,
					Factor& result,
					std::span<double> projection,
					long double& leakage2)
		{
			const auto& fa		  = op.alpha[group.ai];
			const auto& fb		  = op.beta[group.bi];
			const auto& spectator = side == 0 ? fb : fa;
			const auto& active	  = side == 0 ? fa : fb;
			const size_t identity =
				std::lower_bound(spectator.zs.begin(), spectator.zs.end(), Mask(0)) - spectator.zs.begin();
			const size_t value_bytes = product(active.zs.size(), sizeof(double));
			account(value_bytes, true);
			AlignedVector<double> values(active.zs.size());
			long double norm2 = 0, residual2 = 0;
			for (size_t a = 0; a < fa.q.rows; ++a)
			{
				for (size_t n = 0; n < group.core.cols; ++n)
				{
					double value = 0;
					for (size_t m = 0; m < group.core.rows; ++m)
						value += fa.q(a, m) * group.core(m, n);
					projection[n] = value;
				}
				for (size_t b = 0; b < fb.q.rows; ++b)
				{
					double value = 0;
					for (size_t n = 0; n < group.core.cols; ++n)
						value += projection[n] * fb.q(b, n);
					require(std::isfinite(value), "nonfinite CPU X4 reconstructed coefficient");
					const long double square = static_cast<long double>(value) * value;
					norm2 += square;
					if ((side == 0 ? b : a) == identity)
						values[side == 0 ? a : b] = value;
					else
						residual2 += square;
				}
			}
			constexpr double roundoff = 64 * std::numeric_limits<double>::epsilon();
			if (std::sqrt(residual2) > roundoff * std::sqrt(norm2))
			{
				temporary -= value_bytes;
				return false;
			}
			result.mask	  = side == 0 ? group.ax : group.bx;
			result.zs	  = active.zs;
			result.values = std::move(values);
			leakage2 += residual2;
			statistics.max_identity_leakage = std::max(statistics.max_identity_leakage, double(std::sqrt(residual2)));
			return true;
		}

		static uint32_t source_position(const Axis& axis, size_t bucket, uint32_t width, Mask source)
		{
			// Axis's stable label partition preserves ascending states in a bucket.
			uint32_t lo = 0, hi = width;
			while (lo < hi)
			{
				const uint32_t mid = lo + (hi - lo) / 2;
				if (axis.at(bucket, mid) < source)
					lo = mid + 1;
				else
					hi = mid;
			}
			return lo < width && axis.at(bucket, lo) == source ? lo : width;
		}

		template <class Visit>
		static void edges(const Axis& axis,
						  size_t bucket,
						  uint32_t width,
						  const CpuPureX4Panel& panel,
						  std::span<const Factor> factors,
						  Visit&& visit)
		{
			for (uint32_t row = 0; row < panel.rows; ++row)
			{
				const Mask target = axis.at(bucket, panel.first + row);
				for (const auto& factor : factors)
				{
					if (std::popcount(target & factor.mask) != 2)
						continue;
					const Mask source		= target ^ factor.mask;
					const uint32_t position = source_position(axis, bucket, width, source);
					if (position != width)
						visit(row, position, source, factor);
				}
			}
		}

		void prepare_side(int side, const Space& space, std::span<const Factor> factors)
		{
			if (factors.empty())
				return;
			const Axis& axis	= side == 0 ? space.alpha : space.beta;
			const uint32_t rows = side == 0 ? cpu_x4_alpha_rows : cpu_x4_beta_rows;
			size_t panel_count	= 0;
			for (size_t bucket = 0; bucket < axis.labels.size(); ++bucket)
			{
				const size_t width = axis.offsets[bucket + 1] - axis.offsets[bucket];
				panel_count		   = add(panel_count, width / rows + (width % rows != 0));
			}
			statistics.candidate_panels += panel_count;
			const size_t metadata = add(product(axis.labels.size(), sizeof(std::vector<CpuPureX4Panel>)),
										product(panel_count, sizeof(CpuPureX4Panel)));
			account(metadata, false);
			statistics.metadata_bytes += metadata;
			auto& buckets = panels[side];
			buckets.resize(axis.labels.size());
			for (size_t bucket = 0; bucket < axis.labels.size(); ++bucket)
			{
				const size_t width_size = axis.offsets[bucket + 1] - axis.offsets[bucket];
				require(width_size <= UINT32_MAX, "CPU X4 axis exceeds UInt32 source capacity");
				const uint32_t width = uint32_t(width_size);
				for (uint32_t row = 1; row < width; ++row)
					require(axis.at(bucket, row - 1) < axis.at(bucket, row),
							"CPU X4 planning requires strictly ordered states within each axis bucket");
				auto& targets = buckets[bucket];
				targets.resize(width / rows + (width % rows != 0));
				for (size_t p = 0; p < targets.size(); ++p)
				{
					targets[p].first = uint32_t(p * rows);
					targets[p].rows	 = std::min(rows, width - targets[p].first);
				}
				size_t spectators = 0;
				for (const auto& block : space.blocks)
					if ((side == 0 ? block.ai : block.bi) == bucket)
						spectators = std::max(spectators, side == 0 ? block.nb : block.na);
				if (spectators < cpu_x4_min_spectators || width < cpu_x4_min_sources)
				{
					statistics.shape_fallback_panels += targets.size();
					continue;
				}

				// One bit per source and one entry per touched word bound temporary
				// storage without materializing an entry for every target/factor pair.
				const size_t words			  = width_size / 64 + (width_size % 64 != 0);
				const size_t touched_capacity = std::min(words, product(size_t(rows), factors.size()));
				const size_t scratch_bytes =
					add(product(words, sizeof(uint64_t)), product(touched_capacity, sizeof(uint32_t)));
				account(scratch_bytes, true);
				{
					std::vector<uint64_t> seen(words, 0);
					std::vector<uint32_t> touched;
					touched.reserve(touched_capacity);
					for (auto& panel : targets)
					{
						if (panel.rows < cpu_x4_min_rows)
						{
							++statistics.shape_fallback_panels;
							continue;
						}
						uint64_t edge_count = 0;
						edges(axis,
							  bucket,
							  width,
							  panel,
							  factors,
							  [&](uint32_t, uint32_t source, Mask, const Factor&)
							  {
								  const uint32_t word = source / 64;
								  if (!seen[word])
									  touched.push_back(word);
								  seen[word] |= uint64_t(1) << (source % 64);
								  ++edge_count;
							  });
						statistics.candidate_edges += edge_count;
						for (uint32_t word : touched)
							panel.count += std::popcount(seen[word]);
						std::sort(touched.begin(), touched.end());
						const size_t cells = product(size_t(panel.rows), size_t(panel.count));
						const bool packed  = width <= UINT16_MAX;
						const size_t index_bytes =
							product(size_t(panel.count), packed ? sizeof(uint16_t) : sizeof(uint32_t));
						const size_t weight_bytes = product(cells, sizeof(double));
						const size_t panel_bytes  = add(index_bytes, weight_bytes);
						if (panel.count < cpu_x4_min_sources)
							++statistics.shape_fallback_panels;
						else if (static_cast<long double>(edge_count) < cpu_x4_min_density * cells)
							++statistics.density_fallback_panels;
						else if (measure)
						{
							// Size dense W plus source indices. The post-fill exact-zero
							// check can only shrink this, so the sum is an upper bound that
							// is available before any panel storage exists.
							account(index_bytes, false);
							account(weight_bytes, false);
							(side == 0 ? statistics.accepted_panels_a : statistics.accepted_panels_b)++;
							(packed ? statistics.index16_panels : statistics.index32_panels)++;
							statistics.accepted_edges += edge_count;
							statistics.index_bytes += index_bytes;
							statistics.coefficient_bytes += weight_bytes;
						}
						else
						{
							account(panel_bytes, false);
							if (packed)
								panel.sources16.resize(panel.count);
							else
								panel.sources32.resize(panel.count);
							uint32_t k = 0;
							for (uint32_t word : touched)
							{
								uint64_t bits = seen[word];
								while (bits)
								{
									const uint32_t source = word * 64 + std::countr_zero(bits);
									if (packed)
										panel.sources16[k++] = uint16_t(source);
									else
										panel.sources32[k++] = source;
									bits &= bits - 1;
								}
							}
							panel.weights.resize(cells, 0.);
							edges(axis,
								  bucket,
								  width,
								  panel,
								  factors,
								  [&](uint32_t row, uint32_t source, Mask state, const Factor& factor)
								  {
									  const size_t column =
										  packed
											  ? std::lower_bound(panel.sources16.begin(),
																 panel.sources16.end(),
																 uint16_t(source))
													- panel.sources16.begin()
											  : std::lower_bound(panel.sources32.begin(), panel.sources32.end(), source)
													- panel.sources32.begin();
									  panel.weights[size_t(row) * panel.count + column] += factor.coefficient(state);
								  });
							uint64_t nonzero = 0;
							for (double value : panel.weights)
							{
								require(std::isfinite(value), "nonfinite CPU X4 panel coefficient");
								nonzero += value != 0.;
							}
							// This is a fixed heuristic, not a measured profitability claim.
							if (static_cast<long double>(nonzero) < cpu_x4_min_density * cells)
							{
								AlignedVector<double>().swap(panel.weights);
								std::vector<uint16_t>().swap(panel.sources16);
								std::vector<uint32_t>().swap(panel.sources32);
								retained -= panel_bytes;
								++statistics.density_fallback_panels;
							}
							else
							{
								if (side == 0)
									compress_alpha(panel, size_t(nonzero));
								(side == 0 ? statistics.accepted_panels_a : statistics.accepted_panels_b)++;
								(packed ? statistics.index16_panels : statistics.index32_panels)++;
								statistics.accepted_edges += edge_count;
								statistics.nonzero_weights += nonzero;
								statistics.coefficient_bytes += product(panel.weights.capacity(), sizeof(double));
								statistics.index_bytes +=
									add(index_bytes,
										add(product(panel.columns.capacity(), sizeof(uint32_t)),
											product(panel.row_offsets.capacity(), sizeof(size_t))));
							}
						}
						for (uint32_t word : touched)
							seen[word] = 0;
						touched.clear();
					}
				}
				temporary -= scratch_bytes;
			}
		}

	  public:
		CpuPureX4Plan(const Compiled<double>& op, const Space& space, bool measure_only) : measure(measure_only)
		{
			std::array<size_t, 2> candidates{};
			size_t projection_size = 0;
			for (const auto& group : op.groups)
			{
				const int side = side_of(group, op, space);
				if (side >= 0)
				{
					++candidates[side];
					projection_size = std::max(projection_size, group.core.cols);
				}
			}
			const size_t count = add(candidates[0], candidates[1]);
			if (!count)
				return;
			const size_t core_bytes		   = product(count, sizeof(const double*));
			const size_t factor_bytes	   = product(count, sizeof(Factor));
			const size_t projection_bytes  = product(projection_size, sizeof(double));
			const size_t preparation_bytes = add(factor_bytes, projection_bytes);
			account(core_bytes, false);
			account(preparation_bytes, true);
			statistics.metadata_bytes += core_bytes;
			selected_cores.resize(count);
			std::array<std::vector<Factor>, 2> factors;
			factors[0].resize(candidates[0]);
			factors[1].resize(candidates[1]);
			AlignedVector<double> projection(projection_size);
			std::array<size_t, 2> eligible{};
			size_t selected_count = 0;
			long double leakage2  = 0;
			for (const auto& group : op.groups)
			{
				const int side = side_of(group, op, space);
				if (side >= 0 && select(group, op, side, factors[side][eligible[side]], projection, leakage2))
				{
					selected_cores[selected_count++] = group.core.data.data();
					++eligible[side];
				}
			}
			selected_cores.resize(selected_count);
			std::sort(selected_cores.begin(), selected_cores.end(), std::less<const double*>{});
			statistics.eligible_groups_a	 = eligible[0];
			statistics.eligible_groups_b	 = eligible[1];
			statistics.identity_leakage_norm = double(std::sqrt(leakage2));
			for (int side = 0; side < 2; ++side)
			{
				factors[side].resize(eligible[side]);
				prepare_side(side, space, factors[side]);
			}
			// Temporary factors, their coefficients and projection die on return.
			temporary = 0;
		}

		bool selected(const double* core) const
		{
			return std::binary_search(selected_cores.begin(), selected_cores.end(), core, std::less<const double*>{});
		}

		CpuPureX4View view(const SpaceBlock& block, std::span<const uint8_t> selected_groups) const
		{
			CpuPureX4View result;
			if (block.nb >= cpu_x4_min_spectators && block.ai < panels[0].size())
				result.alpha = panels[0][block.ai];
			if (block.na >= cpu_x4_min_spectators && block.bi < panels[1].size())
				result.beta = panels[1][block.bi];
			result.selected_groups = selected_groups;
			return result;
		}

		size_t bytes() const
		{
			size_t result = product(selected_cores.capacity(), sizeof(const double*));
			for (const auto& buckets : panels)
			{
				result = add(result, product(buckets.capacity(), sizeof(std::vector<CpuPureX4Panel>)));
				for (const auto& bucket : buckets)
				{
					result = add(result, product(bucket.capacity(), sizeof(CpuPureX4Panel)));
					for (const auto& panel : bucket)
					{
						result = add(result, product(panel.sources16.capacity(), sizeof(uint16_t)));
						result = add(result, product(panel.sources32.capacity(), sizeof(uint32_t)));
						result = add(result, product(panel.weights.capacity(), sizeof(double)));
						result = add(result, product(panel.columns.capacity(), sizeof(uint32_t)));
						result = add(result, product(panel.row_offsets.capacity(), sizeof(size_t)));
					}
				}
			}
			return result;
		}

		const CpuPureX4PlanInfo& info() const
		{
			return statistics;
		}
	};

} // namespace svd2
