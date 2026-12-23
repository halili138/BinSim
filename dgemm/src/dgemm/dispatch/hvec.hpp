#pragma once

#include "../common/pure_buffers.hpp"
#include "../common/pure_numa.hpp"
#include "../common/quartet_windows.hpp"
#include "dispatch.hpp"

namespace svd2::windowed
{
	// Per-thread elapsed work. The diagonal is charged to its enclosing
	// phase until reduction.
	struct PureTimes
	{
		double diagonal_s = 0., alpha_s = 0., beta_s = 0.;
	};

	struct HvTimes
	{
		double alpha_s = 0., beta_s = 0., mixed_s = 0.;
		PureTimes pure_workers;
		double mixed_worker_s	= 0.;
		uint64_t diagonal_calls = 0, seeded_elements = 0, pure_madds = 0, alpha_x2_terms = 0, beta_x2_terms = 0;
	};

	class WindowedHv
	{
#ifdef BINSIM_CASSCF
		friend class CasscfHv;
#endif

		struct alignas(64) WorkerTotals
		{
			uint64_t diagonal = 0, seeded = 0, madds = 0, alpha_x2 = 0, beta_x2 = 0;
			PureTimes pure;
			double mixed_s = 0.;
		};

		template <bool Profile>
		class WorkTimer
		{
			double& total;
			Clock::time_point start;

		  public:
			explicit WorkTimer(double& value) : total(value)
			{
				if constexpr (Profile)
					start = Clock::now();
			}

			~WorkTimer()
			{
				if constexpr (Profile)
					total += seconds(start, Clock::now());
			}
		};

		const Space& space;
		int workers;
		PreparedHv prepared;
		QuartetWindows windows;
		mixed_alpha_lane::QueueState lanes;
		size_t work_elements = 0;
		PageBuffer work{ nullptr, { 0 } };
		const PureNuma& numa;
		std::vector<std::vector<alpha_lane::WeightedRow>> operands;
		std::vector<WorkerTotals> totals;

		// Subset sums can exchange the axes. The general diagonal factors
		// always have alpha rows and must seed the untransposed window.
		bool diagonal_in_beta() const
		{
			return bool(prepared.subsets);
		}

		// The first window of each team uses slot zero. Once every member
		// has published the next pack, the previous slot can be overwritten.
		template <size_t Side, bool Profile>
		void run_quartets(const MixedArgs& args, WorkerTotals& count, size_t tid) const
		{
			auto& elapsed = Side ? count.pure.beta_s : count.pure.alpha_s;
			WorkTimer<Profile> timer(elapsed);
			constexpr size_t W = quartet_columns, T = pure_buffers::transpose_tile;
			static_assert(x2::spectator_window % W == 0 && W == diagonal_columns);
			const bool local	 = numa.socket_count() == 2;
			const bool split	 = Side && local;
			const bool second	 = local && numa.rank(tid).socket == 1;
			const auto team		 = windows.group(tid);
			const size_t threads = split ? numa.socket(second).workers : size_t(workers);
			const size_t home	 = team.first - (split && second ? numa.socket(0).workers : 0);
			const size_t entry	 = prepared.x4.window_entries();
			const size_t slot	 = entry + prepared.subsets.workspace_elements();
			auto* base			 = work.get() + team.leader * windows.stride;
			auto* sums			 = base + (team.size > 1 ? 2 : 1) * slot + team.member * QuartetWindows::tile;
			const auto range	 = [&](size_t i)
			{
				const auto& b = space.blocks[i];
				if (!split)
					return NumaRowRange{ 0, Side ? b.na : b.nb };
				return numa.socket(second).rows[i];
			};
			const auto width = [](NumaRowRange r) { return (r.end - r.first + W - 1) / W; };
			size_t total	 = 0;
			for (size_t i = 0; i < space.blocks.size(); ++i)
				total += width(range(i));
			const size_t step = team.width / team.size;
			size_t next		  = total * home / threads + (team.leader - team.first) / team.size;
			const size_t end  = total * (home + team.width) / threads;
			size_t offset = 0, epoch = 0;
			for (size_t i = 0; i < space.blocks.size() && next < end; ++i)
			{
				const auto& b = space.blocks[i];
				auto panels	  = prepared.x4.panels<Side>(i);
				if (second)
					panels = prepared.tables.socket_replica->x4.panels[prepared.tables.x4_panels->by_pair[i][Side]];
				const size_t lo	   = panels.size() * team.member / team.size,
							 hi	   = panels.size() * (team.member + 1) / team.size;
				const auto span	   = range(i);
				const size_t limit = offset + width(span);
				for (; next < limit && next < end; next += step)
				{
					const size_t first	= span.first + (next - offset) * W;
					const size_t n		= std::min(W, span.end - first);
					const size_t origin = b.offset + (Side ? first * b.nb : first);
					const auto* input	= args.input + origin;
					auto* output		= args.output + origin;
					const auto x2		= prepared.x2.window(Side, i, first);
					auto* packed		= base + (epoch % 2) * slot;
					auto* subsets		= packed + entry;
					if constexpr (!Side)
					{
						const auto row_begin = b.na * team.member / team.size;
						const auto row_end	 = b.na * (team.member + 1) / team.size;
						const auto copy_row	 = [&](size_t r) { std::copy_n(input + r * b.nb, W, packed + r * W); };
						if (n == W)
						{
							size_t r = row_begin;
							// Strided input rows are independent, including on shared windows.
							constexpr size_t lead = 8;
							for (; r + lead < row_end; ++r)
							{
								for (size_t e = 0; e < W; e += 8)
									_mm_prefetch(reinterpret_cast<const char*>(input + (r + lead) * b.nb + e),
												 _MM_HINT_T0);
								copy_row(r);
							}
							for (; r < row_end; ++r)
								copy_row(r);
						}
						else
							for (size_t r = row_begin; r < row_end; ++r)
							{
								auto* row = packed + r * W;
								std::copy_n(input + r * b.nb, n, row);
								std::fill(row + n, row + W, 0.);
							}
					}
					else if (n == W)
					{
						const size_t tiles = (b.nb + T - 1) / T;
						for (size_t c = T * (tiles * team.member / team.size);
							 c < T * (tiles * (team.member + 1) / team.size);
							 c += T)
							pure_buffers::pack_beta_columns(input, packed, W, b.nb, c);
					}
					else
					{
						for (size_t c = team.member; c < b.nb; c += team.size)
						{
							for (size_t a = 0; a < n; ++a)
								packed[c * W + a] = input[a * b.nb + c];
							std::fill(packed + c * W + n, packed + (c + 1) * W, 0.);
						}
					}
					if (Side && !team.member && prepared.subsets)
					{
						WorkTimer<Profile> diag(count.pure.diagonal_s);
						prepared.subsets.expand(i, first, n, subsets);
					}
					if (team.size > 1)
					{
						Clock::time_point before;
						if constexpr (Profile)
							before = Clock::now();
						windows.publish(team, ++epoch);
						if constexpr (Profile)
							elapsed -= seconds(before, Clock::now());
					}
					for (size_t pid = lo; pid < hi; ++pid)
					{
						const auto& panel		= panels[pid];
						const size_t origin_row = size_t(panel.first) * W;
						auto* tile				= sums;
						// While finishing X2 or the last transpose, warm the first input
						// rows of the next panel and the reused portion of this worker's tile.
						const auto warm_next = [&]
						{
							if (pid + 1 == hi)
								return;
							const auto& following = panels[pid + 1];
							if (Side && prepared.subsets)
							{
								prepared.subsets.prefetch(i, following.first, following.rows);
								const size_t limit = std::min<size_t>(prepared.subsets.workspace_elements(), 64 * W);
#pragma GCC unroll 4
								for (size_t v = 0; v < limit; v += W)
									_mm_prefetch(reinterpret_cast<const char*>(subsets + v), _MM_HINT_T0);
							}
							const auto* src	 = packed + size_t(following.first) * W;
							const auto limit = std::min<size_t>(16, following.rows) * W;
#pragma GCC unroll 4
							for (size_t v = 0; v < limit; v += 8)
								_mm_prefetch(reinterpret_cast<const char*>(src + v), _MM_HINT_T0);
							static_assert(quartet_rows >= 48);
#pragma GCC unroll 8
							for (size_t v = 0; v < 48 * W; v += 8)
								__builtin_prefetch(tile + v, 1, 3);
						};

						const bool diagonal = (Side == 1) == diagonal_in_beta();
						if (diagonal)
						{
							WorkTimer<Profile> diag(count.pure.diagonal_s);
							if (prepared.subsets)
							{
								if (pid == lo || n != W)
									prepared.subsets.prefetch(i, panel.first, panel.rows);
								prepared.subsets.contract(i, panel.first, panel.rows, subsets, packed, tile);
							}
							else
								prepared.diagonal
									.contract(i, panel.first, panel.rows, first, W, packed + origin_row, tile);
							++count.diagonal;
							count.seeded += panel.rows * n;
						}
						if (diagonal)
							x4::QuartetCall::contract<Side, false>(panel, packed, tile);
						else
							x4::QuartetCall::contract<Side, true>(panel, packed, tile);
						for (size_t row = 0; row < panel.rows; ++row)
						{
							auto* y = tile + row * W;
							x2.accumulate_fixed<W>(panel.first + row, packed, y);
							if constexpr (!Side)
							{
								if (row + 3 == panel.rows)
									warm_next();
								auto* dst = output + (panel.first + row) * b.nb;
								if (n < W)
									std::copy_n(y, n, dst);
#if defined(__AVX512F__)
								else if (reinterpret_cast<uintptr_t>(dst) % 64 == 0)
								{
									for (size_t j = 0; j < W; j += 8)
										_mm512_stream_pd(dst + j, _mm512_loadu_pd(y + j));
								}
#endif
								else
									std::copy_n(y, W, dst);
							}
						}
						if constexpr (Side)
						{
							if (n == W)
								for (size_t a = 0; a < W; a += 8)
								{
									if (a == W - 8)
										warm_next();
									pure_buffers::finish_beta_tile(output + panel.first, tile, W, panel.rows, a, b.nb);
								}
							else
								pure_buffers::finish_beta_range(output + panel.first, tile, W, panel.rows, 0, n, b.nb);
						}
						count.madds += panel.weights[Side].size() * n;
						(Side ? count.beta_x2 : count.alpha_x2) += x2.edge_count(panel.first, panel.rows) * n;
					}
				}
				offset = limit;
			}
			if constexpr (!Side)
				_mm_sfence();
		}

	  public:
		WindowedHv(const Space& ci, const Compiled<double>& op, int threads)
			: space(ci),
			  workers(threads),
			  prepared(prepare_hv(ci, op, threads)),
			  lanes(*prepared.tables.mixed_lane_jobs),
			  numa(*prepared.tables.pure_numa),
			  operands(workers),
			  totals(workers)
		{
			const auto& mixed = prepared.mixed;
			for (auto& rows : operands)
				rows.resize(mixed.row_operands());
			const auto& placement = prepared.pure_placement;
			windows.prepare(placement,
							workers,
							prepared.x4.window_entries(),
							prepared.subsets.workspace_elements(),
							mixed.workspace_elements(workers));

			work_elements = product(windows.stride, size_t(workers));
			work		  = allocate_pages(work_elements);
			placement.run_team([&](size_t tid)
							   { std::fill_n(work.get() + windows.index(tid) * windows.stride, windows.stride, 0.); });
		}

		template <bool Profile = false>
		HvTimes apply(std::span<const double> input, std::span<double> output)
		{
			if (input.size() != space.dim || output.size() != space.dim || input.data() == output.data())
				throw std::runtime_error("Expected distinct full CI vectors");
			const auto start = Clock::now();
			Clock::time_point alpha_end, pure_end;
			prepared.pure_placement.run_team(
				[&](size_t rank)
				{
					WorkerTotals count;
					windows.reset(rank);
					lanes.reset(*prepared.tables.mixed_lane_jobs, rank);
					MixedArgs args{ space, input.data(), output.data(), { work.get(), work_elements } };
#pragma omp barrier
					run_quartets<0, Profile>(args, count, rank);
#pragma omp barrier
#pragma omp master
					alpha_end = Clock::now();
					windows.reset(rank);
#pragma omp barrier
					run_quartets<1, Profile>(args, count, rank);
#pragma omp barrier
#pragma omp single
					pure_end	  = Clock::now();
					count.mixed_s = prepared.mixed.contract(
						args,
						operands[rank],
						rank,
						windows.stride,
						windows.index(rank),
						lanes,
						numa.rank(rank).socket == 1 ? prepared.tables.socket_replica.get() : nullptr);
					totals[rank] = count;
				});
			const auto end = Clock::now();
			HvTimes result;
			result.alpha_s = seconds(start, alpha_end);
			result.beta_s  = seconds(alpha_end, pure_end);
			result.mixed_s = seconds(pure_end, end);
			for (const auto& count : totals)
			{
				if constexpr (Profile)
				{
					result.pure_workers.diagonal_s += count.pure.diagonal_s;
					const bool beta_seed = diagonal_in_beta();
					result.pure_workers.alpha_s += count.pure.alpha_s - (beta_seed ? 0. : count.pure.diagonal_s);
					result.pure_workers.beta_s += count.pure.beta_s - (beta_seed ? count.pure.diagonal_s : 0.);
				}
				result.diagonal_calls += count.diagonal;
				result.seeded_elements += count.seeded;
				result.pure_madds += count.madds;
				result.alpha_x2_terms += count.alpha_x2;
				result.beta_x2_terms += count.beta_x2;
				result.mixed_worker_s += count.mixed_s;
			}
			return result;
		}

		void first_touch_wavefunction(std::span<double> values) const
		{
			if (pure_numa_sockets() > 1)
				numa.touch_wavefunction(prepared.pure_placement, space, values);
		}

		int worker_count() const
		{
			return workers;
		}

		size_t precomputed_bytes() const
		{
			return prepared.bytes();
		}

		const auto& precomputed_usage() const
		{
			return prepared.tables.usage;
		}

		MixedStatistics mixed_statistics() const
		{
			return prepared.mixed.statistics(workers);
		}

		X4Statistics x4_statistics() const
		{
			return prepared.x4.statistics();
		}

		size_t pure_workspace_elements() const
		{
			return work_elements;
		}

		size_t pure_numa_sockets() const
		{
			return numa.socket_count();
		}

		size_t pure_numa_groups() const
		{
			return prepared.pure_placement.groups.size();
		}

		size_t diagonal_factor_bytes() const
		{
			return prepared.subsets ? prepared.subsets.factor_bytes() : prepared.diagonal.factor_bytes();
		}

		size_t workspace_bytes() const
		{
			return work_elements * sizeof(double)
				 + prepared.tables.mixed_lane_jobs->queues.size() * sizeof(mixed_alpha_lane::Progress)
				 + prepared.tables.mixed_lane_jobs->count * sizeof(std::atomic<bool>);
		}

		const auto& x2_contributions() const
		{
			return prepared.x2.counts();
		}
	};
}
