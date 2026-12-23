#pragma once
#include "compiler.hpp"
#include "cpu.hpp"
#include "gemm/pure_x4_plan.hpp"
#include "hvec.hpp"
#include "prepare.hpp"
#include "space.hpp"
#include <atomic>
#include <chrono>
#include <limits>
#include <mutex>

// CPU Hvec port from v1.12.1 at 57da721.
namespace svd2
{
	// Optional breakdown of the one-time Runtime construction.
	struct RuntimePreparationTiming
	{
		double masks	  = 0;
		double axis		  = 0;
		double phases	  = 0;
		double diagonal	  = 0;
		double routes	  = 0;
		double targets	  = 0;
		double total	  = 0;
		double alpha_sort = 0, alpha_link_index = 0, alpha_link_count = 0, alpha_link_fill = 0, alpha_bind = 0;
		double beta_sort = 0, beta_link_index = 0, beta_link_count = 0, beta_link_fill = 0, beta_bind = 0;
	};

	// Preparation-only identities and phase permutation never enter Runtime ownership.
	struct AxisPreparation
	{
		std::unique_ptr<int64_t, decltype(&std::free)> geometry_src{ nullptr, &std::free };
		std::unique_ptr<int64_t, decltype(&std::free)> geometry_dst{ nullptr, &std::free };
		std::vector<int64_t> permutation;
		std::vector<uint32_t> alpha_dst;
	};

	struct BoundAxisPreparationTiming
	{
		double sort = 0;
		LinksTiming links;
		double bind = 0;
	};

	struct BoundAxis
	{
		std::vector<Mask> masks;
		std::vector<int64_t> origins;
		std::vector<int64_t> counts;
		std::vector<int64_t> row_offsets;
		std::vector<uint32_t> src;
		std::vector<uint32_t> dst;
		std::vector<int32_t> row_edges;
		std::vector<Range> ranges;

		template <bool IndexRows>
		static BoundAxis prepare(const Axis& a,
								 std::vector<Mask> masks,
								 AxisPreparation& temporary,
								 BoundAxisPreparationTiming* timing = nullptr)
		{
			using Clock		   = std::chrono::steady_clock;
			const auto elapsed = [](const Clock::time_point& begin)
			{ return std::chrono::duration<double>(Clock::now() - begin).count(); };
			BoundAxis bound;
			bound.masks = std::move(masks);
			auto mark	= Clock::now();
			sort_unique(bound.masks);
			if (timing)
				timing->sort = elapsed(mark);
			mark = Clock::now();
			bound.origins.resize(bound.masks.size());
			bound.counts.resize(bound.masks.size());
			int64_t* gs = nullptr;
			int64_t* gd = nullptr;
			links(a.strings.data(),
				  a.strings.size(),
				  bound.masks.data(),
				  bound.masks.size(),
				  bound.origins.data(),
				  bound.counts.data(),
				  &gs,
				  &gd,
				  timing ? &timing->links : nullptr);
			temporary.geometry_src.reset(gs);
			temporary.geometry_dst.reset(gd);
			size_t edges = bound.counts.empty() ? 0 : bound.origins.back() + bound.counts.back();
			bound.ranges.resize(product(bound.masks.size(), a.labels.size()));
			bound.src.resize(edges);
			// Alpha target rows are already encoded in row_edges after binding.
			auto& destinations = IndexRows ? temporary.alpha_dst : bound.dst;
			destinations.resize(edges);
			temporary.permutation.resize(edges);
			if constexpr (IndexRows)
			{
				bound.row_offsets.resize(bound.ranges.size());
				bound.row_edges.resize(product(bound.masks.size(), a.strings.size()));
			}
			mark = Clock::now();
			bind<IndexRows>(a.strings.size(),
							bound.masks.size(),
							a.labels.size(),
							bound.origins.data(),
							bound.counts.data(),
							temporary.geometry_src.get(),
							temporary.geometry_dst.get(),
							a.order.data(),
							a.offsets.data(),
							bound.ranges.data(),
							bound.src.data(),
							destinations.data(),
							temporary.permutation.data(),
							bound.row_offsets.data(),
							bound.row_edges.data());
			if (timing)
				timing->bind = elapsed(mark);
			return bound;
		}

		size_t mask_index(Mask m) const
		{
			auto it = std::lower_bound(masks.begin(), masks.end(), m);
			require(it != masks.end() && *it == m, "missing geometry mask");
			return it - masks.begin();
		}
	};

	template <class T>
	class Runtime
	{
		struct Target
		{
			std::vector<int64_t> route_ids;
			std::vector<int64_t> sources;
			View<T> view{};
			std::unique_ptr<Kernel<T>> kernel;
			bool has_pure		= false;
			int64_t jobs		= 0;
			int64_t stream_jobs = 0;
		};

		std::shared_ptr<const Space> s;
		std::shared_ptr<const Compiled<T>> op;
		BoundAxis a;
		BoundAxis b;
		std::vector<Matrix<T>> ap;
		std::vector<Matrix<T>> bp;
		Matrix<T> da;
		Matrix<T> db;
		std::vector<Group<T>> groups;
		std::vector<Range> routes;
		std::vector<std::pair<uint64_t, uint64_t>> shifts;
		std::unique_ptr<const SharedCompression<T>> compression;
		Workspace<T> workspace;
		CpuContraction cpu_requested;
		uint64_t cpu_budget;
		size_t cpu_reserved_vectors;
		size_t cpu_resident_bytes		   = 0;
		bool cpu_prepared				   = false;
		bool cpu_active					   = false;
		bool needs_pure_workspace		   = false;
		int64_t mixed_workspace_components = 0;
		int cpu_last_workers			   = 0;
		uint64_t cpu_apply_calls		   = 0;
		CpuBackendInfo cpu_report;
		std::unique_ptr<CpuPureX4Plan> cpu_x4;
		std::unique_ptr<uint8_t[]> cpu_selected;
		std::vector<std::unique_ptr<Target>> targets;
		std::vector<int64_t> job_offsets;
		std::vector<uint32_t> widths;
		std::vector<const T*> input_pointers;
		std::mutex guard;

		auto route_groups() const
		{
			std::map<std::pair<uint64_t, uint64_t>, std::vector<size_t>> bucket;
			for (size_t i = 0; i < op->groups.size(); ++i)
			{
				auto& g = op->groups[i];
				bucket[{ s->alpha.label_masks(g.ax), s->beta.label_masks(g.bx) }].push_back(i);
			}
			for (auto& [shift, ids] : bucket)
			{
				// Match v1.11 baseline routing: retain pure-group slots and
				// reorder only the mixed slots to reuse source alpha rows.
				std::sort(ids.begin(),
						  ids.end(),
						  [&](auto i, auto j)
						  {
							  auto& x = op->groups[i];
							  auto& y = op->groups[j];
							  return std::tuple(x.bx, kind(x.ax, x.bx), i) < std::tuple(y.bx, kind(y.ax, y.bx), j);
						  });
				std::vector<size_t> mixed;
				mixed.reserve(std::count_if(ids.begin(),
											ids.end(),
											[&](auto i) { return kind(op->groups[i].ax, op->groups[i].bx) == 3; }));
				for (auto i : ids)
					if (kind(op->groups[i].ax, op->groups[i].bx) == 3)
						mixed.push_back(i);
				std::sort(mixed.begin(),
						  mixed.end(),
						  [&](auto i, auto j)
						  {
							  auto& x = op->groups[i];
							  auto& y = op->groups[j];
							  return std::tuple(x.ax, x.bx, i) < std::tuple(y.ax, y.bx, j);
						  });
				size_t next_mixed = 0;
				for (auto& i : ids)
					if (kind(op->groups[i].ax, op->groups[i].bx) == 3)
						i = mixed[next_mixed++];
			}
			return bucket;
		}

		static size_t add_size(size_t a, size_t b)
		{
			require(b <= std::numeric_limits<size_t>::max() - a, "CPU runtime size overflow");
			return a + b;
		}

		void check_cpu_blas(int workers, bool record = false)
		{
			require(!omp_in_parallel(), "CPU GEMM apply must start outside an OpenMP region");
			int threads		   = openblas_get_num_threads();
			const int parallel = openblas_get_parallel();
			if (threads != 1)
			{
				openblas_set_num_threads(1);
				threads = openblas_get_num_threads();
			}
			require(threads == 1,
					"CPU GEMM requires single-threaded BLAS; configure the linked OpenBLAS before execution (threads="
						+ std::to_string(threads) + ", parallel=" + std::to_string(parallel) + ")");
			require(workers == 1 || parallel == 0 || parallel == 1 || parallel == 2,
					"parallel CPU GEMM requires a thread-safe OpenBLAS build; use one OpenMP worker otherwise");
			require(parallel != 2 || omp_get_max_active_levels() == 1,
					"CPU GEMM with OpenMP OpenBLAS requires OMP_MAX_ACTIVE_LEVELS=1");
			if (record)
			{
				cpu_report.blas_config			   = openblas_get_config();
				cpu_report.blas_core			   = openblas_get_corename();
				cpu_report.counts["blas_threads"]  = threads;
				cpu_report.counts["blas_parallel"] = parallel;
			}
		}

		void prepare_cpu_apply()
		{
			if (cpu_requested == CpuContraction::gather)
			{
				cpu_prepared = true;
				return;
			}
			const int workers = omp_get_max_threads();
			require(workers > 0, "invalid CPU worker count");
			if constexpr (std::is_same_v<T, double>)
				if (workers > 1 && openblas_get_parallel() == 0)
				{
					cpu_report.fallback_reason = "blas_not_thread_safe";
					cpu_prepared			   = true;
					return;
				}
			workspace.prepare(workers, needs_pure_workspace, mixed_workspace_components);
			if (cpu_prepared)
			{
				if constexpr (std::is_same_v<T, double>)
					if (cpu_active)
					{
						check_cpu_blas(workers);
						workspace.prepare_cpu_x4(workers);
					}
				return;
			}
			if constexpr (!std::is_same_v<T, double>)
			{
				cpu_report.fallback_reason = "unsupported_scalar";
				cpu_prepared			   = true;
				return;
			}
			else
			{
				const auto start = std::chrono::steady_clock::now();
				// Size the complete plan before allocating it. The measurement pass counts
				// dense W as an upper bound, so a case that passes this check cannot fail
				// later on panel storage, and one that does not falls back to pure gather.
				const CpuPureX4Plan sizing(*op, *s, true);
				size_t peak = payload_bytes();
				peak		= add_size(peak, sizing.info().preparation_peak_bytes);
				peak		= add_size(peak, cpu_reserved_vectors);
				peak		= add_size(peak, cpu_resident_bytes);
				peak		= add_size(peak, workspace.cpu_x4_growth_bytes(workers));
				peak		= add_size(peak, sizeof(CpuPureX4Plan));

				cpu_report.counts["required_peak_bytes"] = peak;
				if (cpu_budget && peak > cpu_budget)
				{
					cpu_report.fallback_reason = "hvec_budget";
					cpu_prepared			   = true;
					return;
				}
				auto plan	  = std::make_unique<CpuPureX4Plan>(*op, *s, false);
				auto selected = std::make_unique<uint8_t[]>(groups.size());
				for (size_t i = 0; i < groups.size(); ++i)
					selected[i] = plan->selected(groups[i].core);
				const std::span<const uint8_t> mask(selected.get(), groups.size());
				bool active = false;
				for (const auto& block : s->blocks)
					active |= !plan->view(block, mask).empty();
				if (active)
				{
					check_cpu_blas(workers, true);
					workspace.prepare_cpu_x4(workers);
				}
				cpu_selected = std::move(selected);
				cpu_x4		 = std::move(plan);
				for (size_t i = 0; i < targets.size(); ++i)
					if (targets[i]->kernel)
						targets[i]->kernel->set_cpu_x4(cpu_x4->view(s->blocks[i], mask));
				cpu_active			 = active;
				cpu_report.effective = active ? "gemm" : "gather";
				cpu_report.scope =
					active ? "real FP64 pure-X4 hybrid; residual pure and mixed gather" : "complete CPU gather";
				if (active && cpu_x4->info().sparse_panels_a)
					cpu_report.scope =
						cpu_x4->info().accepted_panels_a > cpu_x4->info().sparse_panels_a
								|| cpu_x4->info().accepted_panels_b
							? "real FP64 pure-X4 CSR alpha and DGEMM hybrid; residual pure and mixed gather"
							: "real FP64 pure-X4 CSR alpha; residual pure and mixed gather";
				cpu_report.fallback_reason = active ? "" : "no_admitted_panels";
				cpu_report.values["prepare_s"] =
					std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
				cpu_prepared = true;
			}
		}

		void prepare_kernels_locked(std::span<const size_t> ids)
		{
			if (targets.empty())
				return;
			const int workers = omp_get_max_threads();
			workspace.prepare(workers, needs_pure_workspace, mixed_workspace_components);
			const auto compressed = compression->view();
			auto build			  = [&](size_t id)
			{
				require(id < targets.size(), "target kernel ID is outside the runtime");
				if (!targets[id]->kernel)
					targets[id]->kernel = std::make_unique<Kernel<T>>(targets[id]->view, compressed, workspace, false);
			};
			const size_t count = ids.empty() ? targets.size() : ids.size();
			std::atomic<bool> failed{ false };
			std::exception_ptr error;
#pragma omp parallel for schedule(dynamic)
			for (size_t i = 0; i < count; ++i)
			{
				if (failed.load(std::memory_order_relaxed))
					continue;
				try
				{
					build(ids.empty() ? i : ids[i]);
				}
				catch (...)
				{
					failed.store(true, std::memory_order_relaxed);
#pragma omp critical
					error = std::current_exception();
				}
			}
			if (error)
				std::rethrow_exception(error);
		}

		static std::vector<Matrix<T>> make_phases(const Axis& axis,
												  const BoundAxis& bound,
												  const AxisPreparation& temporary,
												  const std::vector<Factor<T>>& fs)
		{
			std::vector<Matrix<T>> result;
			result.reserve(fs.size());
			std::vector<PhaseJob<Mask, T>> jobs;
			for (auto& f : fs)
			{
				size_t m = bound.mask_index(f.mask);
				size_t n = bound.counts[m];
				result.emplace_back(n, f.q.cols);
				if (n)
					jobs.push_back({ axis.strings.data(),
									 temporary.permutation.data() + bound.origins[m],
									 temporary.geometry_src.get(),
									 f.zs.data(),
									 f.q.data.data(),
									 result.back().data.data(),
									 int64_t(n),
									 int64_t(f.zs.size()),
									 int64_t(f.q.cols),
									 int64_t(n) });
			}
			phases<true>(jobs.data(), jobs.size());
			return result;
		}

		// The caller holds guard and has populated input_pointers.
		template <class Output>
		void apply_bound(Output output)
		{
			prepare_kernels_locked({});
			prepare_cpu_apply();
			const int workers = omp_get_max_threads();
			if constexpr (std::is_same_v<T, double>)
				if (cpu_active)
					workspace.reset_cpu_x4_counters(workers);
			for (size_t i = 0; i < targets.size(); ++i)
				targets[i]->kernel->prepare_block_apply(input_pointers.data(),
														widths.data(),
														input_pointers.size(),
														i,
														output(i),
														workers);
			cpu_last_workers = RowScheduler::for_each(
				job_offsets.back(),
				[&](int tid, int64_t job)
				{
					const size_t i =
						std::upper_bound(job_offsets.begin(), job_offsets.end(), job) - job_offsets.begin() - 1;
					targets[i]->kernel->apply_block_job(job - job_offsets[i],
														tid,
														input_pointers.data(),
														widths.data(),
														i,
														output(i));
				});
			++cpu_apply_calls;
		}

	  public:
		// hvec_budget_bytes bounds one Hvec application: the prepared
		// runtime, the complete CPU GEMM plan, worker scratch, the reserved
		// wavefunction vectors and caller-reported resident memory. Zero disables
		// the check; the plan is otherwise built in full or not at all.
		Runtime(std::shared_ptr<const Space> space,
				std::shared_ptr<const Compiled<T>> compiled,
				CpuContraction backend				  = CpuContraction::gather,
				uint64_t hvec_budget_bytes			  = 0,
				size_t reserved_vector_bytes		  = 0,
				RuntimePreparationTiming* preparation = nullptr)
			: s(std::move(space)),
			  op(std::move(compiled)),
			  cpu_requested(backend),
			  cpu_budget(hvec_budget_bytes),
			  cpu_reserved_vectors(reserved_vector_bytes ? reserved_vector_bytes
														 : product(product(s->dim, sizeof(T)), 2))
		{
			using PreparationClock		 = std::chrono::steady_clock;
			const auto preparation_start = PreparationClock::now();
			const auto elapsed			 = [](const PreparationClock::time_point& begin)
			{ return std::chrono::duration<double>(PreparationClock::now() - begin).count(); };
			require(backend == CpuContraction::gather || backend == CpuContraction::gemm, "invalid CPU backend");
			cpu_report.requested	   = cpu_backend_name(backend);
			cpu_report.fallback_reason = backend == CpuContraction::gemm ? "not_prepared" : "";
			require(s->norb == op->norb && s->order == op->order && s->qubits.kind == op->options.mapping,
					"operator and space encoding differ");
			const auto masks_start = PreparationClock::now();
			std::vector<Mask> am;
			std::vector<Mask> bm;
			am.reserve(op->alpha.size());
			bm.reserve(op->beta.size());
			groups.reserve(op->groups.size());
			widths.reserve(s->blocks.size());
			targets.reserve(s->blocks.size());
			for (auto& f : op->alpha)
				am.push_back(f.mask);
			for (auto& f : op->beta)
				bm.push_back(f.mask);
			// Reject a sector projection that would silently discard physical couplings.
			for (auto& g : op->groups)
				require(s->a_physical_masks(g.ax) == s->b_physical_masks(g.bx),
						"Hamiltonian does not conserve the requested physical labels");
			const double masks_s = elapsed(masks_start);
			double axis_s = 0, phases_s = 0;
			BoundAxisPreparationTiming alpha_timing;
			BoundAxisPreparationTiming beta_timing;
			{
				AxisPreparation temporary;
				auto mark = PreparationClock::now();
				a		  = BoundAxis::prepare<true>(s->alpha, std::move(am), temporary, &alpha_timing);
				axis_s += elapsed(mark);
				mark = PreparationClock::now();
				ap	 = make_phases(s->alpha, a, temporary, op->alpha);
				phases_s += elapsed(mark);
			}
			{
				AxisPreparation temporary;
				auto mark = PreparationClock::now();
				b		  = BoundAxis::prepare<false>(s->beta, std::move(bm), temporary, &beta_timing);
				axis_s += elapsed(mark);
				mark = PreparationClock::now();
				bp	 = make_phases(s->beta, b, temporary, op->beta);
				phases_s += elapsed(mark);
			}
			const auto diagonal_start = PreparationClock::now();
			size_t rank				  = 0;
			for (auto& g : op->diagonal)
				rank += g.wa.cols;
			da = Matrix<T>(s->alpha.strings.size(), rank);
			db = Matrix<T>(s->beta.strings.size(), rank);
			std::vector<PhaseJob<Mask, T>> jobs;
			size_t col = 0;
			for (auto& g : op->diagonal)
			{
				jobs.push_back({ s->alpha.strings.data(),
								 s->alpha.order.data(),
								 nullptr,
								 g.az.data(),
								 g.wa.data.data(),
								 da.data.data() + col * da.rows,
								 int64_t(da.rows),
								 int64_t(g.az.size()),
								 int64_t(g.wa.cols),
								 int64_t(da.rows) });
				jobs.push_back({ s->beta.strings.data(),
								 s->beta.order.data(),
								 nullptr,
								 g.bz.data(),
								 g.wb.data.data(),
								 db.data.data() + col * db.rows,
								 int64_t(db.rows),
								 int64_t(g.bz.size()),
								 int64_t(g.wb.cols),
								 int64_t(db.rows) });
				col += g.wa.cols;
			}
			phases<false>(jobs.data(), jobs.size());
			const double diagonal_s = elapsed(diagonal_start);
			const auto routes_start = PreparationClock::now();
			auto bucket				= route_groups();
			routes.reserve(bucket.size());
			shifts.reserve(bucket.size());
			int64_t max_components = 0;
			for (auto& [shift, ids] : bucket)
			{
				shifts.push_back(shift);
				size_t start = groups.size();

				for (auto i : ids)
				{
					auto& g	  = op->groups[i];
					size_t ai = a.mask_index(g.ax);
					size_t bi = b.mask_index(g.bx);
					groups.push_back({ int64_t(ai * s->alpha.labels.size()),
									   int64_t(bi * s->beta.labels.size()),
									   a.origins[ai],
									   b.origins[bi],
									   a.counts[ai],
									   b.counts[bi],
									   blas_size(ap[g.ai].cols),
									   blas_size(bp[g.bi].cols),
									   kind(g.ax, g.bx),
									   ap[g.ai].data.data(),
									   bp[g.bi].data.data(),
									   g.core.data.data() });
					if (kind(g.ax, g.bx) == 3)
						max_components = std::max(max_components, int64_t(g.core.cols));
				}
				routes.push_back({ int64_t(start), int64_t(groups.size()) });
			}
			for (auto& bl : s->blocks)
				widths.push_back(uint32_t(bl.nb));
			mixed_workspace_components = max_components;
			needs_pure_workspace =
				std::any_of(groups.begin(), groups.end(), [](const auto& g) { return g.kind == 1 || g.kind == 2; });
			input_pointers.resize(s->blocks.size());
			const uint32_t max_beta = widths.empty() ? 0 : *std::max_element(widths.begin(), widths.end());
			compression =
				std::make_unique<const SharedCompression<T>>(groups, std::move(b.src), std::move(b.dst), max_beta);
			const auto compressed = compression->view();
			job_offsets.reserve(s->blocks.size() + 1);
			job_offsets.push_back(0);
			const double routes_s	 = elapsed(routes_start);
			const auto targets_start = PreparationClock::now();
			for (auto& bl : s->blocks)
			{
				auto t = std::make_unique<Target>();
				t->route_ids.reserve(shifts.size());
				t->sources.reserve(shifts.size());
				for (size_t r = 0; r < shifts.size(); ++r)
				{
					auto it = s->block_map.find({ bl.ga ^ shifts[r].first, bl.gb ^ shifts[r].second });
					if (it != s->block_map.end())
					{
						t->route_ids.push_back(r);
						t->sources.push_back(it->second);
					}
				}
				View<T> v{ { uint32_t(bl.na),
							 uint32_t(bl.nb),
							 int64_t(bl.ai),
							 int64_t(bl.bi),
							 s->alpha.offsets[bl.ai],
							 s->beta.offsets[bl.bi] },
						   int64_t(routes.size()),
						   int64_t(t->sources.size()),
						   max_components,
						   int64_t(rank),
						   int64_t(da.rows),
						   int64_t(db.rows),
						   groups.data(),
						   routes.data(),
						   t->route_ids.data(),
						   t->sources.data(),
						   a.ranges.data(),
						   b.ranges.data(),
						   a.row_offsets.data(),
						   a.row_edges.data(),
						   a.src.data(),
						   compressed.beta_src32.data(),
						   compressed.beta_dst32.data(),
						   da.data.data(),
						   db.data.data() };
				t->view = v;
				for (auto route : t->route_ids)
					for (int64_t i = routes[route].begin; i < routes[route].end; ++i)
						t->has_pure |= groups[i].kind == 1 || groups[i].kind == 2;
				t->jobs		   = t->has_pure ? (bl.na + svd2::pure_rows - 1) / svd2::pure_rows : bl.na;
				t->stream_jobs = t->has_pure ? (bl.na + svd2::alpha_grain - 1) / svd2::alpha_grain : bl.na;
				require(t->jobs <= INT64_MAX - job_offsets.back(), "runtime job count overflow");
				job_offsets.push_back(job_offsets.back() + t->jobs);
				targets.push_back(std::move(t));
			}
			if (preparation)
				*preparation = { masks_s,
								 axis_s,
								 phases_s,
								 diagonal_s,
								 routes_s,
								 elapsed(targets_start),
								 elapsed(preparation_start),
								 alpha_timing.sort,
								 alpha_timing.links.index,
								 alpha_timing.links.count,
								 alpha_timing.links.fill,
								 alpha_timing.bind,
								 beta_timing.sort,
								 beta_timing.links.index,
								 beta_timing.links.count,
								 beta_timing.links.fill,
								 beta_timing.bind };
		}

		Runtime(const Runtime&)			   = delete;
		Runtime& operator=(const Runtime&) = delete;

		const Space& space() const
		{
			return *s;
		}

		const Compiled<T>& compiled() const
		{
			return *op;
		}

		CpuContraction requested_backend() const
		{
			return cpu_requested;
		}

		// Admission and allocation may be requested before an externally timed apply.
		// No wavefunction is read or written, and a diagonal-only caller need not call it.
		// Both overrides keep the constructor values when zero. resident_bytes reports
		// caller-owned memory that is live during apply;
		// it is zero for pure OpenMP. The first call decides the plan; later calls only
		// grow the worker workspace.
		void prepare_apply(uint64_t hvec_budget_bytes = 0, size_t reserved_vector_bytes = 0, size_t resident_bytes = 0)
		{
			std::lock_guard lock(guard);
			if (hvec_budget_bytes)
				cpu_budget = hvec_budget_bytes;
			if (reserved_vector_bytes)
				cpu_reserved_vectors = reserved_vector_bytes;
			cpu_resident_bytes = resident_bytes;
			prepare_cpu_apply();
		}

		CpuBackendInfo backend_info() const
		{
			auto result					  = cpu_report;
			result.counts["prepared"]	  = cpu_prepared;
			result.counts["last_workers"] = cpu_last_workers;
			result.counts["apply_calls"]  = cpu_apply_calls;
			if constexpr (std::is_same_v<T, double>)
			{
				const auto executed							   = workspace.cpu_x4_counters();
				result.counts["last_alpha_panel_applications"] = executed.alpha_panels;
				result.counts["last_beta_panel_applications"]  = executed.beta_panels;
				result.counts["last_alpha_blas_calls"]		   = executed.alpha_calls;
				result.counts["last_beta_blas_calls"]		   = executed.beta_calls;
				result.counts["last_alpha_sparse_calls"]	   = executed.alpha_sparse_calls;
				result.counts["last_alpha_sparse_madds"]	   = executed.alpha_sparse_madds;
			}
			result.counts["workspace_bytes"]			 = workspace.bytes();
			result.counts["gemm_workspace_bytes"]		 = workspace.cpu_x4_bytes();
			result.counts["reserved_vector_bytes"]		 = cpu_reserved_vectors;
			result.counts["hvec_budget_bytes"]			 = cpu_budget;
			result.counts["resident_bytes"]				 = cpu_resident_bytes;
			result.counts["alpha_rows"]					 = cpu_x4_alpha_rows;
			result.counts["alpha_width"]				 = cpu_x4_alpha_width;
			result.counts["beta_rows"]					 = cpu_x4_beta_rows;
			result.counts["beta_width"]					 = cpu_x4_beta_width;
			result.counts["k_chunk"]					 = cpu_x4_k;
			result.counts["min_rows"]					 = cpu_x4_min_rows;
			result.counts["min_sources"]				 = cpu_x4_min_sources;
			result.counts["min_spectators"]				 = cpu_x4_min_spectators;
			result.values["min_density"]				 = cpu_x4_min_density;
			result.values["identity_relative_tolerance"] = 64 * std::numeric_limits<double>::epsilon();
			result.counts["omp_dynamic"]				 = omp_get_dynamic() != 0;
			result.counts["omp_proc_bind"]				 = static_cast<uint64_t>(omp_get_proc_bind());
			result.counts["omp_places"]					 = omp_get_num_places();
			result.counts["omp_max_active_levels"]		 = omp_get_max_active_levels();
			if (cpu_x4)
			{
				const auto& p									 = cpu_x4->info();
				result.counts["plan_bytes"]						 = sizeof(CpuPureX4Plan) + cpu_x4->bytes();
				result.counts["eligible_groups_a"]				 = p.eligible_groups_a;
				result.counts["eligible_groups_b"]				 = p.eligible_groups_b;
				result.counts["candidate_panels"]				 = p.candidate_panels;
				result.counts["accepted_panels_a"]				 = p.accepted_panels_a;
				result.counts["accepted_panels_b"]				 = p.accepted_panels_b;
				result.counts["shape_fallback_panels"]			 = p.shape_fallback_panels;
				result.counts["density_fallback_panels"]		 = p.density_fallback_panels;
				result.counts["candidate_edges"]				 = p.candidate_edges;
				result.counts["accepted_edges"]					 = p.accepted_edges;
				result.counts["nonzero_weights"]				 = p.nonzero_weights;
				result.counts["coefficient_bytes"]				 = p.coefficient_bytes;
				result.counts["index_bytes"]					 = p.index_bytes;
				result.counts["metadata_bytes"]					 = p.metadata_bytes;
				result.counts["index16_panels"]					 = p.index16_panels;
				result.counts["index32_panels"]					 = p.index32_panels;
				result.counts["sparse_panels_a"]				 = p.sparse_panels_a;
				result.counts["dense_panels_a"]					 = p.accepted_panels_a - p.sparse_panels_a;
				result.counts["sparse_capacity_fallback_panels"] = p.sparse_capacity_fallback_panels;
				result.counts["sparse_coefficient_bytes"]		 = p.sparse_coefficient_bytes;
				result.counts["sparse_index_bytes"]				 = p.sparse_index_bytes;
				result.counts["sparse_saved_bytes"]				 = p.sparse_saved_bytes;
				result.counts["preparation_peak_bytes"]			 = p.preparation_peak_bytes;
				result.counts["temporary_peak_bytes"]			 = p.temporary_peak_bytes;
				result.values["identity_leakage_norm"]			 = p.identity_leakage_norm;
				result.values["max_identity_leakage"]			 = p.max_identity_leakage;
			}
			return result;
		}

		size_t payload_bytes(bool include_input = true) const
		{
			size_t bytes   = 0;
			auto add_bytes = [&](size_t n)
			{
				require(bytes <= size_t(INT64_MAX) - n, "runtime memory accounting overflow");
				bytes += n;
			};
			auto add = [&](const auto& v)
			{ add_bytes(product(v.capacity(), sizeof(typename std::decay_t<decltype(v)>::value_type))); };
			if (include_input)
			{
				for (const auto* axis : { &s->alpha, &s->beta })
				{
					add(axis->strings);
					add(axis->orbital_labels);
					add(axis->labels);
					add(axis->order);
					add(axis->positions);
					add(axis->offsets);
				}
				add(s->blocks);
				add(s->a_physical);
				add(s->b_physical);
				add(s->a_virtual);
				add(s->b_virtual);
			}
			for (const auto* bound : { &a, &b })
			{
				add(bound->masks);
				add(bound->origins);
				add(bound->counts);
				add(bound->row_offsets);
				add(bound->row_edges);
				add(bound->src);
				add(bound->dst);
				add(bound->ranges);
			}
			add(ap);
			add(bp);
			for (const auto* phases : { &ap, &bp })
				for (const auto& phase : *phases)
					add(phase.data);
			add(da.data);
			add(db.data);
			add(groups);
			add(routes);
			add(shifts);
			add(widths);
			add(input_pointers);
			add(targets);
			add(job_offsets);
			if (compression)
				add_bytes(compression->bytes());
			add_bytes(workspace.bytes());
			if (cpu_x4)
				add_bytes(sizeof(CpuPureX4Plan) + cpu_x4->bytes());
			if (cpu_selected)
				add_bytes(groups.size());
			for (const auto& target : targets)
			{
				if (!target)
					continue;
				add_bytes(sizeof(Target));
				add(target->route_ids);
				add(target->sources);
				if (target->kernel)
					add_bytes(target->kernel->bytes());
			}
			if (include_input)
			{
				add(op->diagonal);
				add(op->alpha);
				add(op->beta);
				add(op->groups);
				for (const auto& g : op->diagonal)
				{
					add(g.az);
					add(g.bz);
					add(g.wa.data);
					add(g.wb.data);
				}
				for (const auto* factors : { &op->alpha, &op->beta })
					for (const auto& factor : *factors)
					{
						add(factor.zs);
						add(factor.q.data);
					}
				for (const auto& g : op->groups)
					add(g.core.data);
			}
			return bytes;
		}

		void prepare_kernels(std::span<const size_t> ids = {})
		{
			std::lock_guard lock(guard);
			prepare_kernels_locked(ids);
		}

		// The input/output are contiguous blocks in Space::blocks order.
		void apply(const T* src, T* dst)
		{
			check_hvec_buffers(src, dst, s->dim);
			std::lock_guard lock(guard);
			for (size_t i = 0; i < s->blocks.size(); ++i)
				input_pointers[i] = src + s->blocks[i].offset;
			apply_bound([&](size_t i) { return dst + s->blocks[i].offset; });
		}

		// Preserve the v1.12.1 block-vector interface without flattening copies.
		void apply(const BlockVector<T>& src, BlockVector<T>& dst)
		{
			check_hvec_vectors(src, dst, *s);
			std::lock_guard lock(guard);
			for (size_t i = 0; i < s->blocks.size(); ++i)
				input_pointers[i] = src.blocks[i].data();
			apply_bound([&](size_t i) { return dst.blocks[i].data(); });
		}

		BlockVector<T> diagonal()
		{
			std::lock_guard lock(guard);
			prepare_kernels_locked({});
			BlockVector<T> d(*s);
			for (size_t i = 0; i < targets.size(); ++i)
				targets[i]->kernel->diagonal(d.blocks[i].data());
			return d;
		}

		std::vector<AlignedVector<T>> diagonal(std::span<const size_t> ids)
		{
			if (ids.empty())
				return {};
			std::lock_guard lock(guard);
			prepare_kernels_locked(ids);
			std::vector<AlignedVector<T>> d;
			d.reserve(ids.size());
			for (auto id : ids)
			{
				require(id < targets.size(), "invalid local diagonal block");
				const size_t n = s->blocks[id].na * s->blocks[id].nb;
				d.emplace_back(n);
				targets[id]->kernel->diagonal(d.back().data());
			}
			return d;
		}
	};

} // namespace svd2
