#pragma once

#include "svd2/data.hpp"
#include "svd2/gather/config.hpp"
#include "svd2/gather/shared_compression.hpp"
#include "svd2/workspace.hpp"
#include <algorithm>
#include <array>
#include <cstdint>

namespace svd2::gather
{
	// Pure and mixed contractions share the target jobs scheduled by svd2::Kernel.
	template <class T>
	struct Contractions
	{
		static constexpr int pure_width		 = Workspace<T>::pure_width;
		static constexpr int pure_rows		 = Workspace<T>::pure_rows;
		static constexpr int pure_components = Workspace<T>::pure_components;
		using PureWorkspace					 = typename Workspace<T>::Pure;

		struct TileRow
		{
			T* out		 = nullptr;
			const T* in	 = nullptr;
			int64_t edge = -1;
		};

		template <class Index>
		static bool scalar_group(const View<T>& h,
								 const CompressionView<T>& compression,
								 int64_t gi,
								 int64_t ae,
								 Range be,
								 const T* in,
								 T* out,
								 const Index* bsrc,
								 const Index* bdst)
		{
			if constexpr (!svd2::phase_compress)
				return false;
			else
			{
				const auto& e = compression.scalar_groups[gi];
				if (e.a < 0 || e.b < 0)
					return false;
				const auto& g	 = h.groups[gi];
				const T weight	 = e.weight * T(compression.phases[e.a].signs[ae - g.a_origin]);
				const auto* sign = compression.phases[e.b].signs.data() + (be.begin - g.b_origin);
				const auto* src	 = bsrc + be.begin;
				const auto* dst	 = bdst + be.begin;
				const Index n	 = be.end - be.begin;
#pragma omp simd
				for (Index j = 0; j < n; ++j)
					out[dst[j]] += (weight * T(sign[j])) * in[src[j]];
				return true;
			}
		}

		static constexpr T coefficient(const Group<T>& g, const T* fa, int k)
		{
			const T* core = g.core + int64_t(k) * g.ka;
			T value{};
			for (int m = 0; m < g.ka; ++m)
				value += core[m] * fa[int64_t(m) * g.a_stride];
			return value;
		}

		static constexpr T project_alpha_value(const Group<T>& g, const T* fa, int64_t k)
		{
			const T* core = g.core + k * g.ka;
			if (g.ka == 1)
				return core[0] * fa[0];
			if (g.ka == 2)
				return core[0] * fa[0] + core[1] * fa[g.a_stride];
			T value{};
			for (int m = 0; m < g.ka; ++m)
				value += core[m] * fa[int64_t(m) * g.a_stride];
			return value;
		}

		// One group and one bounded beta window are projected at a time. The
		// complete shared beta dimension is contracted into each panel column.
		static void project_beta(const Group<T>& g, const T* fb, int64_t first, int count, int width, T* panel)
		{
			for (int m = 0; m < count; ++m)
			{
				T* column = panel + m * pure_width;
				std::fill_n(column, width, T{});
				const T* core = g.core + first + m;
				for (int64_t k = 0; k < g.kb; ++k)
				{
					const T weight = core[k * g.ka];
					const T* phase = fb + k * g.b_stride;
#pragma omp simd
					for (int j = 0; j < width; ++j)
						column[j] += phase[j] * weight;
				}
			}
		}

		template <class Index>
		static void tile_pure_alpha(const View<T>& h,
									const Group<T>& g,
									const std::array<TileRow, pure_rows>& rows,
									int count,
									int64_t bucket,
									Index lo,
									Index hi,
									PureWorkspace& work)
		{
			const auto be = h.b_links[g.b_link + bucket];
			if (be.begin == be.end)
				return;
			for (Index first = lo; first < hi;)
			{
				const Index last = first + std::min<Index>(pure_width, hi - first);
				const int width	 = last - first;
				const T* fb		 = g.b_phi + (be.begin + first - g.b_origin);
				if (g.ka <= pure_components)
				{
					project_beta(g, fb, 0, g.ka, width, work.panel.data());
					for (int t = 0; t < count; ++t)
					{
						if (rows[t].edge < 0)
							continue;
						const T* fa = g.a_phi + (rows[t].edge - g.a_origin);
						const T* in = rows[t].in + first;
						T* out		= rows[t].out + first;
						if (g.ka == 1)
						{
							const T a0 = fa[0];
#pragma omp simd
							for (int j = 0; j < width; ++j)
								out[j] += (a0 * work.panel[j]) * in[j];
						}
						else if (g.ka == 2)
						{
							const T a0 = fa[0];
							const T a1 = fa[g.a_stride];
#pragma omp simd
							for (int j = 0; j < width; ++j)
								out[j] += (a0 * work.panel[j] + a1 * work.panel[pure_width + j]) * in[j];
						}
						else
						{
#pragma omp simd
							for (int j = 0; j < width; ++j)
							{
								T value{};
								for (int m = 0; m < g.ka; ++m)
									value += fa[int64_t(m) * g.a_stride] * work.panel[m * pure_width + j];
								out[j] += value * in[j];
							}
						}
					}
				}
				else
				{
					std::fill_n(work.sum.data(), count * pure_width, T{});
					for (int64_t component = 0; component < g.ka; component += pure_components)
					{
						const int nc = std::min<int64_t>(pure_components, g.ka - component);
						project_beta(g, fb, component, nc, width, work.panel.data());
						for (int t = 0; t < count; ++t)
						{
							if (rows[t].edge < 0)
								continue;
							const T* fa = g.a_phi + (rows[t].edge - g.a_origin);
							T* sum		= work.sum.data() + t * pure_width;
#pragma omp simd
							for (int j = 0; j < width; ++j)
							{
								T value = sum[j];
								for (int m = 0; m < nc; ++m)
									value += fa[(component + m) * g.a_stride] * work.panel[m * pure_width + j];
								sum[j] = value;
							}
						}
					}
					for (int t = 0; t < count; ++t)
					{
						if (rows[t].edge < 0)
							continue;
						const T* in	 = rows[t].in + first;
						T* out		 = rows[t].out + first;
						const T* sum = work.sum.data() + t * pure_width;
#pragma omp simd
						for (int j = 0; j < width; ++j)
							out[j] += sum[j] * in[j];
					}
				}
				first = last;
			}
		}

		static constexpr void project_alpha(const Group<T>& g,
											const std::array<TileRow, pure_rows>& rows,
											int count,
											int64_t first,
											int components,
											T* panel)
		{
			for (int t = 0; t < count; ++t)
			{
				if (rows[t].edge < 0)
					continue;
				const T* fa = g.a_phi + (rows[t].edge - g.a_origin);
				for (int k = 0; k < components; ++k)
					panel[t * pure_components + k] = project_alpha_value(g, fa, first + k);
			}
		}

		template <class Index>
		static constexpr Index beta_width(Index nb)
		{
			if constexpr (svd2::beta_window != 0)
				return std::min<int64_t>(svd2::beta_window, nb);
			else
				return nb;
		}

		template <class Index>
		static Range beta_edges(const View<T>& h,
								const Group<T>& g,
								int64_t bucket,
								Index lo,
								Index hi,
								const Index* bdst,
								bool bounded = false)
		{
			auto be = h.b_links[g.b_link + bucket];
			if (svd2::beta_window != 0 || bounded)
				if (be.begin != be.end)
				{
					const auto* begin = bdst + be.begin;
					const auto* end	  = bdst + be.end;
					const auto* first = std::lower_bound(begin, end, lo);
					const auto* last  = std::lower_bound(first, end, hi);
					be				  = { first - bdst, last - bdst };
				}
			return be;
		}

		template <class Index>
		static void tile_pure_beta(const View<T>& h,
								   const Group<T>& g,
								   const std::array<TileRow, pure_rows>& rows,
								   int count,
								   int64_t bucket,
								   Index lo,
								   Index hi,
								   PureWorkspace& work,
								   const Index* bsrc,
								   const Index* bdst,
								   bool bounded = false)
		{
			const auto be = beta_edges(h, g, bucket, lo, hi, bdst, bounded);
			if (be.begin == be.end)
				return;
			if (g.kb <= pure_components)
			{
				project_alpha(g, rows, count, 0, g.kb, work.panel.data());
				const T* fb		 = g.b_phi + (be.begin - g.b_origin);
				const Index* src = bsrc + be.begin;
				const Index* dst = bdst + be.begin;
				const Index nb	 = be.end - be.begin;
				for (int t = 0; t < count; ++t)
				{
					if (rows[t].edge < 0)
						continue;
					const T* u	= work.panel.data() + t * pure_components;
					const T* in = rows[t].in;
					T* out		= rows[t].out;
					if (g.kb == 1)
					{
						const T u0 = u[0];
#pragma omp simd
						for (Index j = 0; j < nb; ++j)
							out[dst[j]] += (u0 * fb[j]) * in[src[j]];
					}
					else if (g.kb == 2)
					{
						const T u0	 = u[0];
						const T u1	 = u[1];
						const T* fb1 = fb + g.b_stride;
#pragma omp simd
						for (Index j = 0; j < nb; ++j)
							out[dst[j]] += (u0 * fb[j] + u1 * fb1[j]) * in[src[j]];
					}
					else
					{
#pragma omp simd
						for (Index j = 0; j < nb; ++j)
						{
							T value{};
							for (int k = 0; k < g.kb; ++k)
								value += u[k] * fb[j + int64_t(k) * g.b_stride];
							out[dst[j]] += value * in[src[j]];
						}
					}
				}
				return;
			}
			for (int64_t first = be.begin; first < be.end; first += pure_width)
			{
				const int width	 = std::min<int64_t>(pure_width, be.end - first);
				const T* fb		 = g.b_phi + (first - g.b_origin);
				const Index* src = bsrc + first;
				const Index* dst = bdst + first;
				std::fill_n(work.sum.data(), count * pure_width, T{});
				for (int64_t component = 0; component < g.kb; component += pure_components)
				{
					const int nc = std::min<int64_t>(pure_components, g.kb - component);
					project_alpha(g, rows, count, component, nc, work.panel.data());
					for (int t = 0; t < count; ++t)
					{
						if (rows[t].edge < 0)
							continue;
						const T* u = work.panel.data() + t * pure_components;
						T* sum	   = work.sum.data() + t * pure_width;
#pragma omp simd
						for (int j = 0; j < width; ++j)
						{
							T value = sum[j];
							for (int k = 0; k < nc; ++k)
								value += u[k] * fb[j + (component + k) * g.b_stride];
							sum[j] = value;
						}
					}
				}
				for (int t = 0; t < count; ++t)
				{
					if (rows[t].edge < 0)
						continue;
					const T* sum = work.sum.data() + t * pure_width;
					const T* in	 = rows[t].in;
					T* out		 = rows[t].out;
#pragma omp simd
					for (int j = 0; j < width; ++j)
						out[dst[j]] += sum[j] * in[src[j]];
				}
			}
		}

		// Mixed groups contract the core once per alpha row, then gather/scatter
		// beta edges against the shared factors. Pure groups use window panels.
		template <int Components, class Index>
		static void contract_mixed(const Group<T>& g,
								   int64_t ae,
								   Range be,
								   const T* __restrict in,
								   T* __restrict out,
								   T* u,
								   const Index* bsrc,
								   const Index* bdst)
		{
			const int count	 = Components ? Components : g.kb;
			const Index nb	 = be.end - be.begin;
			const T* fa		 = g.a_phi + (ae - g.a_origin);
			const T* fb		 = g.b_phi + (be.begin - g.b_origin);
			const Index* src = bsrc + be.begin;
			const Index* dst = bdst + be.begin;
			if constexpr (Components == 1)
			{
				const T u0 = coefficient(g, fa, 0);
#pragma omp simd
				for (Index j = 0; j < nb; ++j)
					out[dst[j]] += (u0 * fb[j]) * in[src[j]];
			}
			else if constexpr (Components == 2)
			{
				const T u0	 = coefficient(g, fa, 0);
				const T u1	 = coefficient(g, fa, 1);
				const T* fb1 = fb + g.b_stride;
#pragma omp simd
				for (Index j = 0; j < nb; ++j)
					out[dst[j]] += (u0 * fb[j] + u1 * fb1[j]) * in[src[j]];
			}
			else
			{
				for (int k = 0; k < count; ++k)
					u[k] = coefficient(g, fa, k);
				for (Index j = 0; j < nb; ++j)
				{
					const T* fbj = fb + j;
					T value{};
					for (int k = 0; k < count; ++k)
						value += u[k] * fbj[int64_t(k) * g.b_stride];
					out[dst[j]] += value * in[src[j]];
				}
			}
		}

		template <class Index>
		static void dispatch_mixed(const Group<T>& g,
								   int64_t ae,
								   Range be,
								   const T* in,
								   T* out,
								   T* u,
								   const Index* bsrc,
								   const Index* bdst)
		{
			if (g.kb == 1)
				contract_mixed<1>(g, ae, be, in, out, u, bsrc, bdst);
			else if (g.kb == 2)
				contract_mixed<2>(g, ae, be, in, out, u, bsrc, bdst);
			else
				contract_mixed<0>(g, ae, be, in, out, u, bsrc, bdst);
		}

		template <class Index>
		static void accumulate_mixed(const View<T>& h,
									 const CompressionView<T>& compression,
									 int64_t gi,
									 int64_t ae,
									 int64_t bucket,
									 Index lo,
									 Index hi,
									 const T* in,
									 T* out,
									 T* u,
									 const Index* bsrc,
									 const Index* bdst)
		{
			const auto& g = h.groups[gi];
			const auto be = beta_edges(h, g, bucket, lo, hi, bdst);
			if (be.begin == be.end || scalar_group(h, compression, gi, ae, be, in, out, bsrc, bdst))
				return;
			dispatch_mixed(g, ae, be, in, out, u, bsrc, bdst);
		}
	};
} // namespace svd2::gather
