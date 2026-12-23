#include "builder.hpp"
#include "common/svd2/prepare.hpp"
#include "common/svd2/diagonal_subset_plan.hpp"
#include <atomic>
#include <bitset>
#include <cblas.h>
#include <limits>
#include <map>

namespace svd2::windowed::precompute
{
	using cuda_hv::PureX2Factor;
	using cuda_hv::X2Polynomial;

	Builder::Builder(Space& result, const ::Space& ci, const Compiled<double>& hamiltonian, int count)
		: tables(result),
		  space(ci),
		  op(hamiltonian),
		  workers(count)
	{
		require(workers > 0, "Expected a positive Hv worker count");
	}

	const std::array<OccupationRows, 2>& Builder::occupation_rows()
	{
		if (!row_index)
			row_index.emplace(std::array{ OccupationRows(space.alpha), OccupationRows(space.beta) });
		return *row_index;
	}

	static Matrix<double> axis_phases(const Axis& axis, const std::vector<Mask>& masks, const Matrix<double>& weights)
	{
		const auto rows = axis.order.size();
		Matrix<double> result(rows, weights.cols);
		const svd2::PhaseJob<Mask, double> job{ axis.strings.data(), axis.order.data(),		nullptr,
												masks.data(),		 weights.data.data(),	result.data.data(),
												int64_t(rows),		 int64_t(masks.size()), int64_t(result.cols),
												int64_t(rows) };
		svd2::phases<false>(&job, 1);
		return result;
	}

	const DiagonalFactors& Builder::diagonal()
	{
		if (tables.diagonal)
			return *tables.diagonal;
		auto factors = std::make_unique<DiagonalFactors>();
		require(op.diagonal.size() <= 1, "Expected at most one factored diagonal");
		if (op.diagonal.empty())
			return publish(Entry::diagonal, tables.diagonal, std::move(factors));
		const auto& g = op.diagonal.front();
		require(g.wa.cols == g.wb.cols && g.wa.cols > 0 && g.wa.cols <= INT_MAX, "Invalid diagonal rank");
		factors->rank	= int(g.wa.cols);
		const auto rank = factors->rank;
		factors->blocks.resize(space.blocks.size());

		// Release each temporary axis matrix before preparing the other axis.
		for (bool alpha : { true, false })
		{
			const auto& axis	= alpha ? space.alpha : space.beta;
			const auto& masks	= alpha ? g.az : g.bz;
			const auto& weights = alpha ? g.wa : g.wb;
			const auto values	= axis_phases(axis, masks, weights);
			auto& buckets		= alpha ? factors->alpha : factors->beta;
			buckets.resize(axis.labels.size());
			for (size_t id = 0; id < space.blocks.size(); ++id)
			{
				const auto& block = space.blocks[id];
				const auto bucket = alpha ? block.ai : block.bi;
				const auto origin = axis.offsets[bucket];
				const size_t n	  = alpha ? block.na : block.nb;
				auto& data		  = buckets[bucket];
				auto& entry		  = factors->blocks[id];
				auto& binding	  = alpha ? entry.alpha : entry.beta;
				if (!data.empty())
				{
					binding = data;
					continue;
				}
				const size_t tiles = (n + diagonal_columns - 1) / diagonal_columns;
				data.resize(product(alpha ? n : tiles * diagonal_columns, size_t(rank)));
				binding = data;
#pragma omp parallel for schedule(static) num_threads(workers)
				for (size_t r = 0; r < size_t(rank); ++r)
					for (size_t row = 0; row < n; ++row)
					{
						const double value = values(origin + row, r);
						if (alpha)
							data[row * rank + r] = value;
						else
							data[((row / diagonal_columns) * rank + r) * diagonal_columns + row % diagonal_columns] =
								value;
					}
			}
		}
		return publish(Entry::diagonal, tables.diagonal, std::move(factors));
	}

	const DiagonalSubsets* Builder::diagonal_subsets()
	{
		if (tables.diagonal_subsets)
			return tables.diagonal_subsets.get();
		if (op.diagonal.size() != 1)
			return nullptr;
		const auto& g = op.diagonal.front();
		if (g.wa.cols != g.wb.cols || !g.wa.cols || g.wa.cols > INT_MAX)
			return nullptr;

		// A subset table always seeds the transposed beta window.
		const auto& rows = space.alpha;
		const auto& cols = space.beta;
		const svd2::diagonal_subsets::Axes axes{ g.az, g.bz, g.wa, g.wb };
		const svd2::diagonal_subsets::Layout layout(svd2::diagonal_subsets::diagonal_orbitals(axes, false));
		if (!layout.orbitals)
			return nullptr;
		for (const auto& b : space.blocks)
			if (!b.na || !b.nb)
				return nullptr;
		auto result = std::make_unique<DiagonalSubsets>();
		result->alpha.resize(rows.labels.size());
		result->beta.resize(cols.labels.size());
		result->blocks.reserve(space.blocks.size());
		const auto serial = [](size_t jobs, const auto& f)
		{
			for (size_t j = 0; j < jobs; ++j)
				f(j);
		};
		// Virtual labels allow multiple CI blocks to share either axis. Build the
		// alpha fields and beta codes independently, releasing each phase matrix in turn.
		{
			const auto a = axis_phases(rows, axes.az, axes.wa);
			for (const auto& block : space.blocks)
			{
				auto& table = result->alpha[block.ai];
				if (table.rows)
					continue;
				layout.build(table,
							 axes,
							 cols,
							 block.bi,
							 block.na,
							 0,
							 a.data.data() + rows.offsets[block.ai],
							 a.rows,
							 nullptr,
							 0,
							 serial);
			}
		}
		const bool identity = !axes.az.empty() && !axes.az.front();
		const auto b		= identity ? axis_phases(cols, axes.bz, axes.wb) : Matrix<double>{};
		for (const auto& block : space.blocks)
		{
			auto& table = result->beta[block.bi];
			result->blocks.push_back({ &result->alpha[block.ai], &table });
			if (!table.columns.empty())
				continue;
			layout.build(table,
						 axes,
						 cols,
						 block.bi,
						 0,
						 block.nb,
						 nullptr,
						 0,
						 identity ? b.data.data() + cols.offsets[block.bi] : nullptr,
						 b.rows,
						 serial);
			result->entries = table.entries;
			if (DiagonalSubsets::compact(table))
			{
				// Recode the three six-bit indices into four smaller keys.
				// The high two keys fit together in offsets[2], leaving offsets[3]
				// for the run length. No extra per-row storage is needed.
				using D					= DiagonalSubsets;
				constexpr size_t values = D::Table::values;
				for (size_t j = table.columns.size(); j-- > 0;)
				{
					auto& offsets	  = table.columns[j].offsets;
					const size_t code = offsets[0] / 8 + values * (offsets[1] / 8 - values)
									  + values * values * (offsets[2] / 8 - 2 * values);
					offsets[0]	  = quartet_columns * (code % D::second);
					offsets[1]	  = quartet_columns * (D::second + (code >> D::low_bits) % D::second);
					const auto k3 = D::third + (code >> (2 * D::low_bits)) % (1 << D::middle_bits);
					const auto k4 = D::fourth + (code >> D::split);
					offsets[2]	  = (k4 << 8) | k3;
					offsets[3]	  = 1;
					if (j + 1 < table.columns.size())
					{
						const auto& next = table.columns[j + 1].offsets;
						if (next[2] == offsets[2] && next[3] < UINT16_MAX)
							offsets[3] += next[3];
					}
				}
				result->entries = D::fourth + (size_t(1) << (table.bits_used - D::split));
			}
		}
		return &publish(Entry::diagonal_subsets, tables.diagonal_subsets, std::move(result));
	}

	static std::optional<PureX2Factor> project(const svd2::Compiled<double>& op,
											   const svd2::Coupling<double>& g,
											   bool alpha)
	{
		const auto& moving	  = alpha ? op.alpha[g.ai] : op.beta[g.bi];
		const auto& spectator = alpha ? op.beta[g.bi] : op.alpha[g.ai];
		// Express the compiled SVD2 core in the moving basis. Folding the two
		// valid endpoint occupations is then identical on the two spins.
		Retained<double> oriented;
		oriented.ax = moving.mask;
		oriented.az = moving.zs;
		oriented.bz = spectator.zs;
		oriented.wa = moving.q;
		oriented.wb = Matrix<double>(spectator.q.rows, moving.q.cols);
		cblas_dgemm(CblasColMajor,
					CblasNoTrans,
					alpha ? CblasTrans : CblasNoTrans,
					blas_size(spectator.q.rows),
					blas_size(moving.q.cols),
					blas_size(spectator.q.cols),
					1.,
					spectator.q.data.data(),
					blas_size(spectator.q.rows),
					g.core.data.data(),
					blas_size(g.core.rows),
					0.,
					oriented.wb.data.data(),
					blas_size(oriented.wb.rows));
		auto folded = X2Polynomial::make(oriented, true);
		if (!folded)
			return std::nullopt;
		return PureX2Factor{ moving.mask, std::move(oriented.az), std::move(oriented.bz), std::move(*folded) };
	}

	const Builder::X2Terms& Builder::x2_terms()
	{
		if (!x2_source)
		{
			X2Terms source;
			for (size_t side = 0; side < 2; ++side)
			{
				const bool alpha   = side == 0;
				const auto& moving = alpha ? space.alpha : space.beta;
				for (size_t id = 0; id < op.groups.size(); ++id)
				{
					const auto& g	= op.groups[id];
					const Mask flip = alpha ? g.ax : g.bx;
					if ((alpha ? g.bx : g.ax) || popcnt(flip) != 2 || moving.label_masks(flip) != 0)
						continue;
					auto term = project(op, g, alpha);
					if (!term)
						continue;
					source.couplings.push_back(id);
					source.sides[side].push_back(std::move(*term));
				}
			}
			x2_source.emplace(std::move(source));
		}
		return *x2_source;
	}

	const x2::Edges& Builder::x2_edges()
	{
		if (tables.x2_edges)
			return *tables.x2_edges;
		auto edges		   = std::make_unique<x2::Edges>();
		const auto& source = x2_terms();
		edges->couplings   = source.couplings;
		const auto& index  = occupation_rows();
		for (size_t side = 0; side < 2; ++side)
		{
			const bool alpha  = side == 0;
			const auto& terms = source.sides[side];
			std::map<size_t, size_t> buckets;
			auto& by_pair = edges->by_pair[side];
			by_pair.resize(space.blocks.size(), SIZE_MAX);
			for (size_t id = 0; id < by_pair.size(); ++id)
			{
				const auto& to				 = space.blocks[id];
				const auto bucket			 = alpha ? to.ai : to.bi;
				const size_t rows			 = alpha ? to.na : to.nb;
				const size_t spectators		 = alpha ? to.nb : to.na;
				const auto [entry, inserted] = buckets.try_emplace(bucket, edges->blocks[side].size());
				by_pair[id]					 = entry->second;
				if (inserted)
				{
					auto& b = edges->blocks[side].emplace_back();
					b.offsets.resize(rows + 1);
					if (terms.empty())
						continue;
					parallel_for(rows,
								 workers,
								 [&](size_t row)
								 {
									 const Mask target	= index[side].at(bucket, row);
									 b.offsets[row + 1] = std::ranges::count_if(
										 terms,
										 [&](const auto& term) { return popcnt(target & term.flip) == 1; });
								 });
					size_t edge_count = 0;
					for (auto& offset : b.offsets)
					{
						edge_count += offset;
						require(edge_count <= UINT32_MAX, "Pure X2 edge offsets exceed 32 bits");
						offset = edge_count;
					}
					b.edges.resize(edge_count);
					parallel_for(
						rows,
						workers,
						[&](size_t row)
						{
							const Mask target = index[side].at(bucket, row);
							size_t next		  = b.offsets[row];
							for (size_t g = 0; g < terms.size(); ++g)
							{
								const auto& term = terms[g];
								if (popcnt(target & term.flip) != 1)
									continue;
								const Mask state	= target ^ term.flip;
								const double w		= cuda_hv::polynomial(state, term.moving_zs, term.polynomial.fixed);
								const bool negative = cuda_hv::parity(term.polynomial.between, state) < 0.;
								b.edges[next++] = { w, index[side](bucket, state), uint32_t(2 * (g + 1) + negative) };
							}
						});
				}
				edges->contributions[side] += uint64_t(edges->blocks[side][entry->second].edges.size()) * spectators;
			}
		}
		return publish(Entry::x2_edges, tables.x2_edges, std::move(edges));
	}

	const x2::Fields& Builder::x2_fields()
	{
		if (tables.x2_fields)
			return *tables.x2_fields;
		auto fields				= std::make_unique<x2::Fields>();
		const auto& source		= x2_terms();
		constexpr size_t window = x2::spectator_window;
		for (size_t side = 0; side < 2; ++side)
		{
			const bool alpha	   = side == 0;
			const auto& spectator  = occupation_rows()[1 - side];
			const auto& terms	   = source.sides[side];
			fields->channels[side] = terms.size();
			const size_t pitch	   = (terms.size() + 1) * window;
			std::map<size_t, size_t> buckets;
			auto& by_pair = fields->by_pair[side];
			by_pair.resize(space.blocks.size(), SIZE_MAX);
			for (size_t id = 0; id < by_pair.size(); ++id)
			{
				const auto& to				 = space.blocks[id];
				const size_t bucket			 = alpha ? to.bi : to.ai;
				const auto [entry, inserted] = buckets.try_emplace(bucket, fields->blocks[side].size());
				by_pair[id]					 = entry->second;
				if (!inserted)
					continue;
				const size_t spectators = alpha ? to.nb : to.na;
				const size_t windows	= (spectators + window - 1) / window;
				auto& values			= fields->blocks[side].emplace_back(product(windows, pitch));
				parallel_for(windows,
							 workers,
							 [&](size_t w)
							 {
								 const size_t first = w * window;
								 const size_t count = std::min(window, spectators - first);
								 auto* output		= values.data() + w * pitch;
								 // Row zero is the constant component of the right GEMM operand.
								 std::fill_n(output, window, 1.);
								 for (size_t g = 0; g < terms.size(); ++g)
								 {
									 const auto& term = terms[g];
									 for (size_t j = 0; j < count; ++j)
										 output[(g + 1) * window + j] =
											 cuda_hv::polynomial(spectator.at(bucket, first + j),
																 term.spectator_zs,
																 term.polynomial.field);
								 }
							 });
			}
		}
		return publish(Entry::x2_fields, tables.x2_fields, std::move(fields));
	}

	namespace
	{
		struct alignas(64) X4PanelScratch
		{
			AlignedVector<double> dense;
			std::array<std::vector<double>, 2> weights;
			std::vector<uint64_t> support;
		};

		template <size_t FirstSide, size_t SideCount>
		void group_quartets(PurePanel& panel,
							const X4PanelScratch& scratch,
							std::span<const size_t> offsets,
							size_t words)
		{
			const auto support = [&](size_t row, size_t word) { return scratch.support[row * words + word]; };
			static_assert(quartet_rows <= UINT8_MAX);
			std::bitset<quartet_rows> used;
			std::vector<uint64_t> sources(words);
			panel.quartets.reserve((panel.rows + 3) / 4);
			panel.sources.reserve(scratch.weights[FirstSide].size());
			for (size_t side = FirstSide; side < FirstSide + SideCount; ++side)
				panel.weights[side].reserve(scratch.weights[FirstSide].size());

			for (size_t first = 0; first < panel.rows; first += 4)
			{
				auto& group = panel.quartets.emplace_back();
				group.rows.fill(uint8_t(panel.rows));
				std::ranges::fill(sources, 0);
				for (size_t lane = 0; lane < 4 && first + lane < panel.rows; ++lane)
				{
					size_t pick = panel.rows, best = 0;
					for (size_t r = 0; r < panel.rows; ++r)
					{
						if (used[r])
							continue;
						size_t hits = 0;
						for (size_t w = 0; w < words; ++w)
							hits += popcnt(sources[w] & support(r, w));
						if (pick == panel.rows || hits > best)
						{
							pick = r;
							best = hits;
						}
						if (!lane)
							break;
					}
					used.set(pick);
					group.rows[lane] = uint8_t(pick);
					for (size_t w = 0; w < words; ++w)
						sources[w] |= support(pick, w);
				}

				// Enumerate the union in CSR order. The sentinel row has an empty support.
				const auto visit = [&](auto emit)
				{
					for (size_t w = 0; w < words; ++w)
						for (auto bits = sources[w]; bits; bits &= bits - 1)
						{
							unsigned mask  = 0;
							const auto bit = bits & -bits;
							for (size_t lane = 0; lane < 4; ++lane)
								if (support(group.rows[lane], w) & bit)
									mask |= 1u << lane;
							emit(mask, PureX4SourceIndex(64 * w + std::countr_zero(bit)));
						}
				};
				std::array<uint32_t, 16> positions{}, weights{};
				visit([&](unsigned mask, auto) { ++group.offsets[mask]; });
				group.offsets[0] = uint32_t(panel.sources.size());
				group.weight	 = uint32_t(panel.weights[FirstSide].size());
				auto end		 = group.weight;
				for (unsigned mask = 1; mask < 16; ++mask)
				{
					positions[mask] = group.offsets[mask - 1];
					weights[mask]	= end;
					end += std::popcount(mask) * group.offsets[mask];
					group.offsets[mask] += positions[mask];
				}
				panel.sources.resize(group.offsets.back());
				for (size_t side = FirstSide; side < FirstSide + SideCount; ++side)
					panel.weights[side].resize(end);
				std::array<size_t, 4> cursor;
				for (size_t lane = 0; lane < 4; ++lane)
					cursor[lane] = offsets[group.rows[lane]];
				visit(
					[&](unsigned mask, PureX4SourceIndex source)
					{
						panel.sources[positions[mask]++] = source;
						for (unsigned lane = 0; lane < 4; ++lane)
							if (mask & (1u << lane))
							{
								const auto edge = cursor[lane]++;
								const auto dest = weights[mask]++;
								for (size_t side = FirstSide; side < FirstSide + SideCount; ++side)
									panel.weights[side][dest] = scratch.weights[side][edge];
							}
					});
			}
		}

		template <size_t FirstSide, size_t SideCount>
		bool build_x4_panel(const SpaceBlock& from,
							const std::array<std::vector<PureX4Factor>, 2>& factors,
							const std::array<precompute::OccupationRows, 2>& index,
							PurePanel& panel,
							X4PanelScratch& scratch)
		{
			const size_t rows  = panel.rows;
			const size_t width = FirstSide == 0 ? from.na : from.nb;
			const size_t words = (width + 63) / 64;
			scratch.dense.resize(SideCount * width);
			for (size_t side = FirstSide; side < FirstSide + SideCount; ++side)
				scratch.weights[side].clear();
			scratch.support.assign((rows + 1) * words, 0);
			std::array<size_t, quartet_rows + 1> offsets{};
			const auto support = [&](size_t r) { return std::span(scratch.support).subspan(r * words, words); };

			// Accumulate one row per spin in factor order.
			// Keep the coefficients and the bitset used to score candidate quartets.
			for (size_t r = 0; r < rows; ++r)
			{
				std::fill(scratch.dense.begin(), scratch.dense.end(), 0.);
				for (size_t s = 0; s < SideCount; ++s)
				{
					const size_t side	= FirstSide + s;
					const auto& axis	= index[side];
					const size_t bucket = side == 0 ? from.ai : from.bi;
					const Mask target	= axis.at(bucket, panel.first + r);
					auto* row			= scratch.dense.data() + s * width;
					for (const auto& factor : factors[side])
					{
						if (popcnt(target & factor.mask) != 2)
							continue;
						const Mask source = target ^ factor.mask;
						row[index[side](bucket, source)] += factor.coefficient(source);
					}
				}
				const auto bits = support(r);
				for (size_t c = 0; c < width; ++c)
				{
					const double value = scratch.dense[c];
					if (!std::isfinite(value))
						throw std::runtime_error("Nonfinite pure X4 coefficient");
					if constexpr (SideCount == 2)
					{
						const double other = scratch.dense[width + c];
						if (!std::isfinite(other))
							throw std::runtime_error("Nonfinite pure X4 coefficient");
						if ((value != 0.) != (other != 0.))
							return false;
					}
					if (value != 0.)
					{
						for (size_t s = 0; s < SideCount; ++s)
							scratch.weights[FirstSide + s].push_back(scratch.dense[s * width + c]);
						bits[c / 64] |= uint64_t(1) << (c % 64);
					}
				}
				offsets[r + 1] = scratch.weights[FirstSide].size();
			}

			require(scratch.weights[FirstSide].size() <= UINT32_MAX, "X4 quartet panel exceeds 32-bit offsets");
			group_quartets<FirstSide, SideCount>(panel, scratch, offsets, words);
			panel.sources.shrink_to_fit();
			return true;
		}
	}

	const PureX4Panels& Builder::x4_panels()
	{
		if (tables.x4_panels)
			return *tables.x4_panels;
		auto panels				= std::make_unique<PureX4Panels>();
		constexpr size_t height = quartet_rows, columns = quartet_columns;
		const PureX4Selection selection(op, space);
		for (size_t g = 0; g < op.groups.size(); ++g)
			if (selection.cores.contains(op.groups[g].core.data.data()))
				panels->couplings.push_back(g);

		const auto& factors = selection.factors;
		const auto& index	= occupation_rows();
		std::vector<X4PanelScratch> scratch(workers);
		using Key = std::pair<size_t, size_t>;
		std::map<Key, size_t> buckets;
		panels->by_pair.resize(space.blocks.size(), { SIZE_MAX, SIZE_MAX });
		constexpr uint64_t max_width = uint64_t(std::numeric_limits<PureX4SourceIndex>::max()) + 1;
		for (size_t id = 0; id < panels->by_pair.size(); ++id)
		{
			const auto& block = space.blocks[id];
			auto& refs		  = panels->by_pair[id];
			const std::array<size_t, 2> rows{ block.na, block.nb };
			const std::array<Key, 2> keys{ Key{ 0, block.ai }, Key{ 1, block.bi } };
			for (size_t side = 0; side < 2; ++side)
			{
				require(rows[side] <= max_width, "Pure X4 bucket exceeds this build's source index capacity");
				const auto cached = buckets.find(keys[side]);
				if (cached != buckets.end())
					refs[side] = cached->second;
			}
			const auto build = [&]<size_t Side, size_t Count>(std::vector<PurePanel>& output)
			{
				output.clear();
				output.resize((rows[Side] + height - 1) / height);
				std::atomic<bool> matched{ true };
				parallel_for(
					output.size(),
					workers,
					[&](size_t p)
					{
						auto& panel = output[p];
						panel.first = p * height;
						panel.rows	= std::min<size_t>(height, rows[Side] - panel.first);
						if (factors[Side].empty() && (Count == 1 || factors[1].empty()))
							return;
						if (!build_x4_panel<Side, Count>(block, factors, index, panel, scratch[omp_get_thread_num()]))
							matched.store(false, std::memory_order_relaxed);
					});
				return matched.load(std::memory_order_relaxed);
			};
			const auto save = [&](std::vector<PurePanel> output, bool shared)
			{
				for (const auto& panel : output)
				{
					const size_t bytes = panel.sources.capacity() * sizeof(PureX4SourceIndex)
									   + panel.quartets.capacity() * sizeof(PurePanel::RowQuartet);
					panels->index_bytes += bytes;
					if (shared)
						panels->shared_index_bytes += bytes;
				}
				const auto ref = panels->panels.size();
				panels->panels.push_back(std::move(output));
				return ref;
			};

			if (refs[0] == SIZE_MAX && refs[1] == SIZE_MAX && rows[0] == rows[1])
			{
				std::vector<PurePanel> output;
				if (build.template operator()<0, 2>(output))
				{
					refs.fill(save(std::move(output), true));
					for (size_t side = 0; side < 2; ++side)
						buckets.emplace(keys[side], refs[side]);
				}
			}
			for (size_t side = 0; side < 2; ++side)
			{
				if (refs[side] == SIZE_MAX)
				{
					std::vector<PurePanel> output;
					if (side == 0)
						build.template operator()<0, 1>(output);
					else
						build.template operator()<1, 1>(output);
					refs[side] = save(std::move(output), false);
					buckets.emplace(keys[side], refs[side]);
				}
				const auto& output		= panels->panels[refs[side]];
				const size_t spectators = rows[1 - side];
				panels->panel_counts[side] += output.size();
				for (const auto& panel : output)
				{
					panels->pure_madds += uint64_t(panel.weights[side].size()) * spectators;
					panels->source_values += uint64_t(panel.sources.size()) * spectators;
				}
				panels->window_entries = std::max(panels->window_entries, product(rows[side], columns));
			}
			panels->shared_blocks += refs[0] != SIZE_MAX && refs[0] == refs[1];
			panels->alpha_windows += (block.nb + columns - 1) / columns;
			panels->beta_windows += (block.na + columns - 1) / columns;
		}
		return publish(Entry::x4_panels, tables.x4_panels, std::move(panels));
	}
}
