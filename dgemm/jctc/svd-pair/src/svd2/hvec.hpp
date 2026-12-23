#pragma once

#include "data.hpp"
#include "gather/kernel.hpp"
#include "gemm/validation.hpp"
#include "row_schedule.hpp"
#include "gather/shared_compression.hpp"
#include "workspace.hpp"
#include "svd2/cpu.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <omp.h>
#include <stdexcept>
#include <type_traits>
#include <vector>

// CPU Hvec port from v1.12.1 at 57da721.
namespace svd2
{

	// One validated target-local route entry and one currently available source.
	template <class T>
	struct PairInput
	{
		int64_t route_entry;
		const T* source;
		uint32_t source_nb;
		const T* self = nullptr;
	};

	template <class T>
	class Kernel
	{
		View<T> h;
		static_assert(svd2::beta_window >= 0);
		static_assert(svd2::alpha_grain > 0 && svd2::alpha_grain <= Workspace<T>::pure_rows);
		static constexpr int pure_width		 = Workspace<T>::pure_width;
		static constexpr int pure_rows		 = Workspace<T>::pure_rows;
		static constexpr int pure_components = Workspace<T>::pure_components;
		using PureWorkspace					 = typename Workspace<T>::Pure;
		Workspace<T>& workspace;

		using Gather  = gather::Contractions<T>;
		using TileRow = typename Gather::TileRow;
		bool has_pure = false;
		CpuPureX4View cpu_x4_view;
		bool cpu_x4_active = false;
		CompressionView<T> compression;
		std::vector<std::vector<Range>> segments;

		template <bool Packed, class F>
		void beta_indices(F&& visit) const
		{
			if constexpr (Packed)
				visit(compression.beta_src.data(), compression.beta_dst.data());
			else
				visit(h.b_src, h.b_dst);
		}

		template <class F>
		void dispatch_beta_indices(F&& visit) const
		{
			if constexpr (svd2::allow_beta_index16)
			{
				if (compression.packed)
				{
					beta_indices<true>(visit);
					return;
				}
			}
			beta_indices<false>(visit);
		}

		struct BlockInputs
		{
			const T* self;
			const T* const* blocks;
			const uint32_t* widths;
		};

		int64_t row_count() const
		{
			return h.block.nb ? h.block.na : 0;
		}

		void prepare_workspace(int workers)
		{
			workspace.prepare(workers, has_pure, h.max_components);
		}

		template <bool Multiply, class Index>
		void diagonal_row(const Block& block, uint32_t a, const T* v, T* out) const
		{
			const Index nb = block.nb;
			if (!h.diag_rank)
			{
#pragma omp simd
				for (Index b = 0; b < nb; ++b)
					out[b] = T{};
				return;
			}
			const T* fa = h.diag_fa + block.diag_a_origin + a;
			const T* fb = h.diag_fb + block.diag_b_origin;
#pragma omp simd
			for (Index b = 0; b < nb; ++b)
			{
				// Original diagonal rank dot, using permanent axis factors and
				// 64-bit strides. Complex coefficients use no conjugation.
				const T* fbb = fb + b;
				T value{};
				for (int64_t r = 0; r < h.diag_rank; ++r)
					value += fa[r * h.diag_na] * fbb[r * h.diag_nb];
				if constexpr (Multiply)
					out[b] = value * v[b];
				else
					out[b] = value;
			}
		}

		template <CpuContractionStage Stage = CpuContractionStage::all, class Index, class Input>
		void mixed_row(int64_t job, T* w, T* u, const Index* bsrc, const Index* bdst, const Input& input) const
		{
			constexpr bool SingleRoute = std::is_same_v<Input, PairInput<T>>;
			const auto& target		   = h.block;
			const uint32_t a		   = job;
			const int64_t off		   = int64_t(a) * target.nb;
			T* out					   = w + off;
			if constexpr (!SingleRoute && Stage == CpuContractionStage::all)
				diagonal_row<true, Index>(target, a, input.self + off, out);
			const Index nb	  = target.nb;
			const Index width = Gather::beta_width(nb);
			for (Index lo = 0; lo < nb;)
			{
				const Index hi		= lo + std::min<Index>(width, nb - lo);
				const int64_t begin = [&]
				{
					if constexpr (SingleRoute)
						return input.route_entry;
					else
						return int64_t(0);
				}();
				const int64_t end = SingleRoute ? begin + 1 : h.nconnections;
				for (int64_t ri = begin; ri < end; ++ri)
				{
					const int64_t route = h.route_ids[ri];
					const T* source_v;
					uint32_t source_nb;
					if constexpr (SingleRoute)
					{
						source_v  = input.source;
						source_nb = input.source_nb;
					}
					else
					{
						const int64_t sid = h.sources[ri];
						source_v		  = input.blocks[sid];
						source_nb		  = input.widths[sid];
					}
					const auto run = [&](Range groups)
					{
						const auto& g		= h.groups[groups.begin];
						const int64_t link	= g.a_link + target.a_bucket;
						const int32_t local = h.a_row_edges[h.a_row_offsets[link] + a];
						if (local < 0)
							return;
						const int64_t ae  = h.a_links[link].begin + local;
						const uint32_t sa = h.a_src[ae];
						const T* in		  = source_v + int64_t(sa) * source_nb;
						for (int64_t gi = groups.begin; gi < groups.end; ++gi)
							Gather::accumulate_mixed(h,
													 compression,
													 gi,
													 ae,
													 target.b_bucket,
													 lo,
													 hi,
													 in,
													 out,
													 u,
													 bsrc,
													 bdst);
					};
					if constexpr (svd2::alpha_segments)
						for (const auto& groups : segments[route])
							run(groups);
					else
						for (int64_t gi = h.routes[route].begin; gi < h.routes[route].end; ++gi)
							run({ gi, gi + 1 });
				}
				lo = hi;
			}
		}

		template <CpuContractionStage Stage = CpuContractionStage::all, class Index, class Input>
		void tile(int64_t job,
				  T* w,
				  T* u,
				  PureWorkspace& work,
				  const Index* bsrc,
				  const Index* bdst,
				  const Input& input) const
		{
			constexpr bool SingleRoute	 = std::is_same_v<Input, PairInput<T>>;
			const auto& target			 = h.block;
			constexpr uint32_t row_grain = SingleRoute ? alpha_grain : pure_rows;
			const uint32_t first_row	 = job * row_grain;
			const int count				 = std::min<uint32_t>(row_grain, target.na - first_row);
			std::array<TileRow, pure_rows> rows;
			for (int t = 0; t < count; ++t)
			{
				const uint32_t a  = first_row + t;
				const int64_t off = int64_t(a) * target.nb;
				rows[t].out		  = w + off;
				if constexpr (!SingleRoute && Stage == CpuContractionStage::all)
					diagonal_row<true, Index>(target, a, input.self + off, rows[t].out);
			}
			const Index nb	  = target.nb;
			const Index width = Gather::beta_width(nb);
			for (Index lo = 0; lo < nb;)
			{
				const Index hi		= lo + std::min<Index>(width, nb - lo);
				const int64_t begin = [&]
				{
					if constexpr (SingleRoute)
						return input.route_entry;
					else
						return int64_t(0);
				}();
				const int64_t end = SingleRoute ? begin + 1 : h.nconnections;
				for (int64_t ri = begin; ri < end; ++ri)
				{
					const int64_t route = h.route_ids[ri];
					const T* source_v;
					uint32_t source_nb;
					if constexpr (SingleRoute)
					{
						source_v  = input.source;
						source_nb = input.source_nb;
					}
					else
					{
						const int64_t sid = h.sources[ri];
						source_v		  = input.blocks[sid];
						source_nb		  = input.widths[sid];
					}
					const auto run = [&](Range groups)
					{
						const auto& first  = h.groups[groups.begin];
						const int64_t link = first.a_link + target.a_bucket;
						bool any		   = false;
						for (int t = 0; t < count; ++t)
						{
							const int32_t local = h.a_row_edges[h.a_row_offsets[link] + first_row + t];
							rows[t].edge		= local < 0 ? -1 : h.a_links[link].begin + local;
							if (local >= 0)
							{
								const uint32_t sa = h.a_src[rows[t].edge];
								rows[t].in		  = source_v + int64_t(sa) * source_nb;
								any				  = true;
							}
						}
						if (!any)
							return;
						for (int64_t gi = groups.begin; gi < groups.end; ++gi)
						{
							const auto& g = h.groups[gi];
							if constexpr (Stage != CpuContractionStage::all)
								if (g.kind != int(Stage))
									continue;
							if constexpr (std::is_same_v<T, double>)
							{
								if (cpu_x4_active && input.self && svd2::alpha_grain == pure_rows
									&& cpu_x4_view.selected_groups[size_t(gi)])
								{
									if (g.kind == 1 && !cpu_x4_view.alpha.empty()
										&& cpu_x4_view.alpha[size_t(job)].enabled())
										continue;
									if (g.kind == 2 && !cpu_x4_view.beta.empty())
									{
										// Fallback is per target beta panel. Keep residual
										// clipping even when the gather beta window is off.
										for (uint32_t begin = lo; begin < hi;)
										{
											const uint32_t end =
												begin
												+ std::min<uint32_t>(uint32_t(hi) - begin,
																	 cpu_x4_beta_rows - begin % cpu_x4_beta_rows);
											if (!cpu_x4_view.beta[begin / cpu_x4_beta_rows].enabled())
												Gather::tile_pure_beta(h,
																	   g,
																	   rows,
																	   count,
																	   target.b_bucket,
																	   Index(begin),
																	   Index(end),
																	   work,
																	   bsrc,
																	   bdst,
																	   true);
											begin = end;
										}
										continue;
									}
								}
							}
							if (g.kind == 1)
								Gather::tile_pure_alpha(h, g, rows, count, target.b_bucket, lo, hi, work);
							else if (g.kind == 2)
								Gather::tile_pure_beta(h, g, rows, count, target.b_bucket, lo, hi, work, bsrc, bdst);
							else
								for (int t = 0; t < count; ++t)
									if (rows[t].edge >= 0)
										Gather::accumulate_mixed(h,
																 compression,
																 gi,
																 rows[t].edge,
																 target.b_bucket,
																 lo,
																 hi,
																 rows[t].in,
																 rows[t].out,
																 u,
																 bsrc,
																 bdst);
						}
					};
					if constexpr (svd2::alpha_segments)
						for (const auto& groups : segments[route])
							run(groups);
					else
						for (int64_t gi = h.routes[route].begin; gi < h.routes[route].end; ++gi)
							run({ gi, gi + 1 });
				}
				lo = hi;
			}
		}

	  public:
		Kernel(const View<T>& view, CompressionView<T> shared, Workspace<T>& scratch, bool prepare = true)
			: h(view),
			  workspace(scratch),
			  compression(shared)
		{
			if (h.nroutes < 0 || h.nconnections < 0 || h.max_components < 0 || h.diag_rank < 0 || h.diag_na < 0
				|| h.diag_nb < 0)
				throw std::invalid_argument("invalid full-space target dimensions");
			const auto& b = h.block;
			if (uint64_t(b.na) * b.nb > INT64_MAX)
				throw std::overflow_error("full-space target size overflow");
			if (b.diag_a_origin < 0 || b.diag_b_origin < 0 || b.diag_a_origin > h.diag_na - b.na
				|| b.diag_b_origin > h.diag_nb - b.nb)
				throw std::invalid_argument("invalid diagonal axis range");
			if (compression.packed && b.nb > UINT16_MAX)
				throw std::invalid_argument("packed beta cache cannot represent this block width");
			if constexpr (svd2::alpha_segments)
			{
				segments.resize(h.nroutes);
				for (int64_t r = 0; r < h.nroutes; ++r)
					for (int64_t i = h.routes[r].begin; i < h.routes[r].end;)
					{
						int64_t end = i + 1;
						while (end < h.routes[r].end && h.groups[end].a_link == h.groups[i].a_link)
							++end;
						segments[r].push_back({ i, end });
						i = end;
					}
			}
			const int64_t ng = h.nroutes ? h.routes[h.nroutes - 1].end : 0;
			if (compression.source_groups.data() != h.groups || compression.source_groups.size() != size_t(ng)
				|| compression.beta_src32.data() != h.b_src || compression.beta_dst32.data() != h.b_dst)
				throw std::invalid_argument("shared compression does not match the kernel inputs");
			if (row_count())
				for (int64_t i = 0; i < ng; ++i)
					has_pure |= h.groups[i].kind == 1 || h.groups[i].kind == 2;
			if (prepare)
				prepare_workspace(row_count() ? omp_get_max_threads() : 0);
		}

		// Attach only after the immutable plan is complete. All validation precedes
		// the worker team; the job path borrows validated arrays without allocation.
		void set_cpu_x4(CpuPureX4View view)
		{
			gemm::validate_pure_x4(h, has_pure, view);
			if constexpr (std::is_same_v<T, double>)
			{
				cpu_x4_active = !view.empty();
				cpu_x4_view	  = view;
			}
		}

		int64_t job_count() const
		{
			const int64_t rows = row_count();
			return has_pure ? rows / pure_rows + (rows % pure_rows != 0) : rows;
		}

		// Validate and grow shared worker storage before any team starts. All
		// targets sharing the pool must finish preparation before executing jobs.
		void prepare_block_apply(const T* const* inputs,
								 const uint32_t* widths,
								 int64_t count,
								 int64_t self,
								 T* out,
								 int workers)
		{
			if (!inputs || !widths || self < 0 || self >= count || !out)
				throw std::invalid_argument("invalid full-space block inputs");
			for (int64_t i = 0; i < count; ++i)
				if (!inputs[i] || inputs[i] == out || !widths[i])
					throw std::invalid_argument("invalid full-space source block");
			for (int64_t i = 0; i < h.nconnections; ++i)
				if (h.sources[i] < 0 || h.sources[i] >= count)
					throw std::invalid_argument("full-space block source is missing");
			if (widths[self] != h.block.nb)
				throw std::invalid_argument("full-space diagonal source width differs");
			if constexpr (std::is_same_v<T, double>)
				if (cpu_x4_active && !workspace.cpu_x4_prepared(workers))
					throw std::invalid_argument("CPU X4 worker storage was not prepared");
			prepare_workspace(row_count() ? workers : 0);
		}

		template <CpuContractionStage Stage = CpuContractionStage::all, class Index>
		void block_job(int64_t job,
					   int tid,
					   const T* const* inputs,
					   const uint32_t* widths,
					   int64_t self,
					   T* out,
					   const Index* bsrc,
					   const Index* bdst) const
		{
			const BlockInputs input{ inputs[self], inputs, widths };
			if (has_pure)
				tile<Stage>(job, out, workspace.coefficients[tid].data(), workspace.pure[tid], bsrc, bdst, input);
			else if constexpr (Stage == CpuContractionStage::all || Stage == CpuContractionStage::mixed)
				mixed_row<Stage>(job, out, workspace.coefficients[tid].data(), bsrc, bdst, input);
			if constexpr (std::is_same_v<T, double>
						  && (Stage == CpuContractionStage::all || Stage == CpuContractionStage::pure_a
							  || Stage == CpuContractionStage::pure_b))
				if (cpu_x4_active)
				{
					auto& scratch		 = workspace.cpu_x4(tid);
					const uint32_t first = uint32_t(job * pure_rows);
					const uint32_t rows	 = std::min<uint32_t>(pure_rows, h.block.na - first);
					if constexpr (Stage == CpuContractionStage::all || Stage == CpuContractionStage::pure_a)
						if (!cpu_x4_view.alpha.empty())
						{
							const auto& panel = cpu_x4_view.alpha[size_t(job)];
							if (panel.enabled())
								cpu_pure_x4_alpha(panel, input.self, out, h.block.nb, scratch);
						}
					if constexpr (Stage == CpuContractionStage::all || Stage == CpuContractionStage::pure_b)
						for (const auto& panel : cpu_x4_view.beta)
							if (panel.enabled())
								cpu_pure_x4_beta(panel, input.self, out, h.block.nb, first, rows, scratch);
				}
		}

		// Unchecked single job: call prepare_block_apply first, then use one
		// team with exclusive worker IDs across every target borrowing the pool.
		// This method neither allocates nor starts a nested parallel region.
		void apply_block_job(int64_t job, int tid, const T* const* inputs, const uint32_t* widths, int64_t self, T* out)
			const
		{
			dispatch_beta_indices([&](const auto* src, const auto* dst)
								  { block_job(job, tid, inputs, widths, self, out, src, dst); });
		}

		// Diagnostic-only complete-row pass. The normal entrypoint keeps the all
		// specialization, without per-group clocks or runtime stage selection.
		template <CpuContractionStage Stage>
		void apply_block_stage_job(int64_t job,
								   int tid,
								   const T* const* inputs,
								   const uint32_t* widths,
								   int64_t self,
								   T* out) const
		{
			static_assert(Stage == CpuContractionStage::diagonal || Stage == CpuContractionStage::pure_a
						  || Stage == CpuContractionStage::pure_b || Stage == CpuContractionStage::mixed);
			if constexpr (Stage == CpuContractionStage::diagonal)
				initialize_target_job(job, inputs[self], out);
			else
				dispatch_beta_indices([&](const auto* src, const auto* dst)
									  { block_job<Stage>(job, tid, inputs, widths, self, out, src, dst); });
		}

		// Streaming preparation has no global source-pointer table. Complete it
		// for every participating target before starting the shared worker team.
		void prepare_stream_apply(int workers)
		{
			if (workers <= 0)
				throw std::invalid_argument("invalid full-space stream preparation");
			if constexpr (std::is_same_v<T, double>)
				if (cpu_x4_active && !workspace.cpu_x4_prepared(workers))
					throw std::invalid_argument("CPU X4 worker storage was not prepared");
			prepare_workspace(row_count() ? workers : 0);
		}

		template <class Index>
		void initialize_target_job_indices(int64_t job, const T* self, T* out) const
		{
			const auto& target	 = h.block;
			const uint32_t first = has_pure ? job * pure_rows : job;
			const int count		 = has_pure ? std::min<uint32_t>(pure_rows, target.na - first) : 1;
			for (int t = 0; t < count; ++t)
			{
				const uint32_t a  = first + t;
				const int64_t off = int64_t(a) * target.nb;
				diagonal_row<true, Index>(target, a, self + off, out + off);
			}
		}

		// Unchecked initialization of one existing row/tile job, exactly once
		// per target and Hpsi. No team, full diagonal vector or scratch allocation.
		void initialize_target_job(int64_t job, const T* self, T* out) const
		{
			dispatch_beta_indices([&]<class Index>(const Index*, const Index*)
								  { initialize_target_job_indices<Index>(job, self, out); });
		}

		// The stream grain is validated at instantiation; mixed-only jobs stay one row.
		int64_t stream_job_count() const
		{
			const int64_t rows = row_count();
			return has_pure ? rows / alpha_grain + (rows % alpha_grain != 0) : rows;
		}

		template <class Index>
		void pair_job(int64_t job, int tid, const PairInput<T>& pair, T* out, const Index* bsrc, const Index* bdst)
			const
		{
			if (has_pure)
				tile(job, out, workspace.coefficients[tid].data(), workspace.pure[tid], bsrc, bdst, pair);
			else
				mixed_row(job, out, workspace.coefficients[tid].data(), bsrc, bdst, pair);
			if constexpr (std::is_same_v<T, double>)
				if (cpu_x4_active && pair.self && svd2::alpha_grain == pure_rows)
				{
					auto& scratch		 = workspace.cpu_x4(tid);
					const uint32_t first = uint32_t(job * pure_rows);
					const uint32_t rows	 = std::min<uint32_t>(pure_rows, h.block.na - first);
					if (!cpu_x4_view.alpha.empty() && size_t(job) < cpu_x4_view.alpha.size())
					{
						const auto& panel = cpu_x4_view.alpha[size_t(job)];
						if (panel.enabled())
							cpu_pure_x4_alpha(panel, pair.self, out, h.block.nb, scratch);
					}
					for (const auto& panel : cpu_x4_view.beta)
						if (panel.enabled())
							cpu_pure_x4_beta(panel, pair.self, out, h.block.nb, first, rows, scratch);
				}
		}

		// Unchecked additive job. The caller validates the pair and keeps its
		// source alive until all jobs finish; worker IDs exclusively own scratch.
		void apply_pair_job(int64_t job, int tid, const PairInput<T>& pair, T* out) const
		{
			dispatch_beta_indices([&](const auto* src, const auto* dst) { pair_job(job, tid, pair, out, src, dst); });
		}

		// Standalone single-target entrypoint. Concurrent callers must not share
		// its workspace; Runtime uses the job interface with one common team.
		void apply_block(const T* const* inputs, const uint32_t* widths, int64_t count, int64_t self, T* out)
		{
			prepare_block_apply(inputs, widths, count, self, out, omp_get_max_threads());
			RowScheduler::for_each(job_count(),
								   [&](int tid, int64_t job) { apply_block_job(job, tid, inputs, widths, self, out); });
		}

		template <class Index>
		void diagonal_indices(T* out) const
		{
			const auto& b	   = h.block;
			const int64_t rows = row_count();
			if (!rows)
				return;
#pragma omp parallel
			{
#pragma omp for schedule(dynamic)
				for (int64_t a = 0; a < rows; ++a)
					diagonal_row<false, Index>(b, uint32_t(a), nullptr, out + a * b.nb);
			}
		}

		void diagonal(T* out) const
		{
			dispatch_beta_indices([&]<class Index>(const Index*, const Index*) { diagonal_indices<Index>(out); });
		}

		void info(int64_t* out) const
		{
			int64_t signs = 0;
			for (const auto& p : compression.phases)
				signs += p.signs.size();
			out[0] = compression.compressed_groups;
			out[1] = signs;
			out[2] = compression.packed ? 16 : 32;
			out[3] = (compression.beta_src.size() + compression.beta_dst.size()) * sizeof(uint16_t);
			out[4] = svd2::beta_window;
			out[5] = 0;
			for (const auto& route : segments)
				out[5] += route.size();
		}

		void pure_workspace_info(int64_t* out) const
		{
			if (!out)
				return;
			std::fill_n(out, 7, int64_t(0));
			if (!has_pure)
				return;
			out[0] = pure_width;
			out[1] = pure_rows;
			out[2] = pure_components;
			out[3] = workspace.pure.capacity();
			out[4] = out[3] * pure_width * pure_components * sizeof(T);
			out[5] = out[3] * pure_rows * pure_width * sizeof(T);
			out[6] = out[4] + out[5];
		}

		// Owned per-target metadata only; Runtime counts compression and scratch once.
		int64_t bytes() const
		{
			int64_t n = sizeof(*this);
			n += segments.capacity() * sizeof(std::vector<Range>);
			for (const auto& route : segments)
				n += route.capacity() * sizeof(Range);
			return n;
		}
	};

} // namespace svd2
