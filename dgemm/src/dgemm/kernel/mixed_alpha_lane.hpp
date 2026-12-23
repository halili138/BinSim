#pragma once

#include "../precompute/builder.hpp"
#include <atomic>

#ifdef BINSIM_CASSCF
// Bind the lane product and its sign table locally in the shared library.
#include "common/svd2/transpose8.hpp"
#pragma GCC visibility push(hidden)
#endif
#include "common/svd2/alpha_lane_product.hpp"
#ifdef BINSIM_CASSCF
#pragma GCC visibility pop
#endif

namespace svd2::windowed::mixed_alpha_lane
{
	using alpha_lane::Accumulation;

	struct alignas(64) Progress
	{
		std::atomic<size_t> next{};
	};

	struct QueueState
	{
		std::unique_ptr<std::atomic<bool>[]> finished;
		std::unique_ptr<Progress[]> progress;

		explicit QueueState(const MixedLaneJobs& jobs)
			: finished(std::make_unique<std::atomic<bool>[]>(jobs.count)),
			  progress(std::make_unique<Progress[]>(jobs.queues.size()))
		{}

		void reset(const MixedLaneJobs& jobs, size_t tid) const
		{
			if (tid < jobs.queues.size())
				progress[tid].next.store(0, std::memory_order_relaxed);
			for (size_t i = jobs.count * tid / jobs.visit.size(); i < jobs.count * (tid + 1) / jobs.visit.size(); ++i)
				finished[i].store(false, std::memory_order_relaxed);
		}
	};

	class Call
	{
		const MixedAlphaRoutes* alpha = nullptr;
		const MixedLaneBeta* beta	  = nullptr;
		size_t weight_step = 0, couplings = 0;
		const MixedLaneJobs* jobs = nullptr;

		template <class BeforeWrite>
		void batch(const MixedArgs& args,
				   const MixedLaneBeta* columns,
				   const MixedAlphaRoutes* routes,
				   std::span<alpha_lane::WeightedRow> terms,
				   const MixedLaneBeta::Route& route,
				   const uint32_t* picks,
				   size_t count,
				   BeforeWrite before_write,
				   Accumulation pass = Accumulation::single) const
		{
			const auto& from	 = args.space.blocks[route.source];
			const auto& to		 = args.space.blocks[route.target];
			const auto& a		 = routes->at(route.pair);
			const auto& layout	 = columns->layouts[route.layout];
			const auto* input	 = args.input + from.offset;
			const auto* weights	 = columns->weights.data() + layout.weight_offset;
			const size_t q		 = layout.channels;
			auto* scratch		 = args.workspace.data();
			auto* packed_weights = reinterpret_cast<__m512d*>(scratch) + (layout.target_width + 7) / 8 * 8;
			size_t counts[8]{};
			for (size_t i = 0; i < count; ++i)
			{
				const auto row = picks[i];
				for (auto p = a.offsets[row]; p < a.offsets[row + 1]; ++p)
				{
					const auto& edge		   = a.edges[p];
					terms[8 * counts[i]++ + i] = { input + edge.source * from.nb,
												   weights + (edge.weight_index / weight_step) * q };
				}
			}
			const size_t k = *std::max_element(counts, counts + count);
			alpha_lane::prepare_weights(k, q, counts, terms.data(), input, packed_weights);
			alpha_lane::contract(layout,
								 k,
								 terms.data(),
								 scratch,
								 from.nb,
								 args.output + to.offset,
								 to.nb,
								 0,
								 picks,
								 count,
								 before_write,
								 pass);
		}

	  public:
		static Call prepare(precompute::Builder& build, std::span<uint8_t> covered)
		{
			const auto& factors = build.mixed_factors();
			precompute::mark_coverage(covered, factors.couplings);
			Call call;
			call.alpha		 = &build.mixed_alpha_routes();
			call.beta		 = &build.mixed_lane_beta();
			call.weight_step = factors.weights.size() <= UINT32_MAX ? factors.beta.size() : 1;
			call.couplings	 = factors.couplings.size();
			return call;
		}

		void bind(precompute::Builder& build, const ThreadGroups& placement)
		{
			jobs = &build.mixed_lane_jobs(placement);
		}

		size_t row_operands() const
		{
			return 8 * beta->max_terms;
		}

		size_t workspace_elements(size_t workers) const
		{
			return product(workers, (beta->workspace + 7) / 8 * 8);
		}

		MixedStatistics statistics(size_t workers) const
		{
			return { workspace_elements(workers), couplings, beta->useful_madds, jobs->vector_fmas };
		}

		double contract(MixedArgs args,
						std::span<alpha_lane::WeightedRow> terms,
						size_t tid,
						size_t stride,
						size_t scratch_rank,
						const QueueState& state,
						const precompute::SocketReplica* replica) const
		{
			const auto start	= Clock::now();
			const auto* columns = replica ? &replica->beta : beta;
			const auto* routes	= replica ? &replica->alpha : alpha;
			args.workspace		= args.workspace.subspan(scratch_rank * stride, stride);
			double waiting		= 0.;

			const auto run = [&](const MixedLaneJobs::Batch& job)
			{
				// Only the final scatter requires exclusive access to these rows.
				const auto acquire_rows = [&]()
				{
					for (size_t i = 0; i < job.dependencies; ++i)
					{
						const auto& flag = state.finished[job.previous[i]];
						if (!flag.load(std::memory_order_acquire))
						{
							const auto begin = Clock::now();
							while (!flag.load(std::memory_order_acquire))
								_mm_pause();
							waiting += seconds(begin, Clock::now());
						}
					}
				};
				if (job.pair != SIZE_MAX)
					batch(args,
						  columns,
						  routes,
						  terms,
						  columns->routes[job.pair],
						  job.rows.data(),
						  job.count,
						  acquire_rows,
						  Accumulation::first);
				batch(args,
					  columns,
					  routes,
					  terms,
					  columns->routes[job.route],
					  job.rows.data(),
					  job.count,
					  acquire_rows,
					  job.pair == SIZE_MAX ? Accumulation::single : Accumulation::last);
				state.finished[job.index].store(true, std::memory_order_release);
			};
			for (size_t c : jobs->visit[tid])
			{
				auto& next		  = state.progress[c].next;
				const auto& queue = jobs->queues[c];
				while (next.load(std::memory_order_relaxed) < queue.size())
				{
					const size_t i = next.fetch_add(1, std::memory_order_relaxed);
					if (i >= queue.size())
						break;
					run(queue[i]);
				}
			}
			return seconds(start, Clock::now()) - waiting;
		}
	};
}
