#pragma once

#include "svd2/gemm/config.hpp"
#include "aligned_allocator.hpp"
#include <algorithm>
#include <array>
#include <cblas.h>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// CPU Hvec port from v1.12.1 at 57da721.
namespace svd2
{

	// Rows address consecutive target configurations; columns address the compact
	// source list. Dense weights are row-major; sparse alpha weights use CSR with
	// columns indexing the same sorted source list. Neither representation pads W.
	struct CpuPureX4Panel
	{
		uint32_t first = 0;
		uint32_t rows  = 0;
		uint32_t count = 0;
		std::vector<uint16_t> sources16;
		std::vector<uint32_t> sources32;
		AlignedVector<double> weights;
		std::vector<size_t> row_offsets;
		std::vector<uint32_t> columns;

		bool sparse() const
		{
			return !row_offsets.empty();
		}

		bool enabled() const
		{
			return rows && count && !weights.empty();
		}

		uint32_t source(uint32_t k) const
		{
			return sources16.empty() ? sources32[k] : sources16[k];
		}

		size_t bytes() const
		{
			return sizeof(*this) + sources16.capacity() * sizeof(uint16_t) + sources32.capacity() * sizeof(uint32_t)
				 + weights.capacity() * sizeof(double) + row_offsets.capacity() * sizeof(size_t)
				 + columns.capacity() * sizeof(uint32_t);
		}
	};

	// The owning plan outlives every borrowed kernel. Rejected panels retain their
	// position in the axis list, so a target coordinate directly identifies a slot.
	struct CpuPureX4View
	{
		std::span<const CpuPureX4Panel> alpha;
		std::span<const CpuPureX4Panel> beta;
		std::span<const uint8_t> selected_groups;

		bool empty() const
		{
			const auto enabled = [](const CpuPureX4Panel& panel) { return panel.enabled(); };
			return std::none_of(alpha.begin(), alpha.end(), enabled) && std::none_of(beta.begin(), beta.end(), enabled);
		}
	};

	// Each worker records its actual panel applications and BLAS calls without
	// atomics. Preparation/reset initializes only these counters.
	struct CpuPureX4Counters
	{
		uint64_t alpha_panels;
		uint64_t beta_panels;
		uint64_t alpha_calls;
		uint64_t beta_calls;
		uint64_t alpha_sparse_calls;
		uint64_t alpha_sparse_madds;
	};

	// Default initialization leaves numerical arrays untouched until their worker
	// packs X and initializes Y. Dense paths read the persistent W directly.
	struct alignas(64) CpuPureX4Scratch
	{
		static constexpr size_t x_size = size_t(cpu_x4_k) * std::max(cpu_x4_alpha_width, cpu_x4_beta_width);
		static constexpr size_t y_size =
			std::max(size_t(cpu_x4_alpha_rows) * cpu_x4_alpha_width, size_t(cpu_x4_beta_width) * cpu_x4_beta_rows);
		std::array<double, x_size> x;
		std::array<double, y_size> y;
		alignas(64) CpuPureX4Counters counters;
	};

	// One caller owns all target rows in this panel. Complete the K reduction in Y
	// before adding it to the already initialized gather output.
	inline void cpu_pure_x4_alpha(const CpuPureX4Panel& panel,
								  const double* source,
								  double* target,
								  uint32_t nb,
								  CpuPureX4Scratch& scratch)
	{
		++scratch.counters.alpha_panels;
		if (panel.sparse())
		{
			// One sparse call per spectator window; count logical multiply-add pairs
			// once per panel application, outside the nonzero traversal.
			scratch.counters.alpha_sparse_calls += nb / cpu_x4_alpha_width + (nb % cpu_x4_alpha_width != 0);
			scratch.counters.alpha_sparse_madds += uint64_t(panel.weights.size()) * nb;
			for (uint32_t first = 0; first < nb;)
			{
				const uint32_t width = std::min<uint32_t>(cpu_x4_alpha_width, nb - first);
				std::fill_n(scratch.y.data(), size_t(panel.rows) * width, 0.);
				for (uint32_t row = 0; row < panel.rows; ++row)
				{
					double* sum = scratch.y.data() + size_t(row) * width;
					for (size_t entry = panel.row_offsets[row]; entry < panel.row_offsets[row + 1]; ++entry)
					{
						const double weight = panel.weights[entry];
						const double* in	= source + size_t(panel.source(panel.columns[entry])) * nb + first;
#pragma omp simd
						for (uint32_t j = 0; j < width; ++j)
							sum[j] += weight * in[j];
					}
					double* out = target + size_t(panel.first + row) * nb + first;
					for (uint32_t j = 0; j < width; ++j)
						out[j] += sum[j];
				}
				first += width;
			}
			return;
		}
		for (uint32_t first = 0; first < nb;)
		{
			const uint32_t width = std::min<uint32_t>(cpu_x4_alpha_width, nb - first);
			for (uint32_t begin = 0; begin < panel.count;)
			{
				const uint32_t count = std::min<uint32_t>(cpu_x4_k, panel.count - begin);
				for (uint32_t k = 0; k < count; ++k)
					std::copy_n(source + size_t(panel.source(begin + k)) * nb + first,
								width,
								scratch.x.data() + size_t(k) * width);
				++scratch.counters.alpha_calls;
				cblas_dgemm(CblasRowMajor,
							CblasNoTrans,
							CblasNoTrans,
							int(panel.rows),
							int(width),
							int(count),
							1.,
							panel.weights.data() + begin,
							int(panel.count),
							scratch.x.data(),
							int(width),
							begin ? 1. : 0.,
							scratch.y.data(),
							int(width));
				begin += count;
			}
			for (uint32_t row = 0; row < panel.rows; ++row)
			{
				double* out		  = target + size_t(panel.first + row) * nb + first;
				const double* sum = scratch.y.data() + size_t(row) * width;
				for (uint32_t j = 0; j < width; ++j)
					out[j] += sum[j];
			}
			first += width;
		}
	}

	// Keep the source's beta-contiguous rows: gather only the panel's K indices
	// into X, then compute X * W^T. No full-wavefunction transpose is needed.
	inline void cpu_pure_x4_beta(const CpuPureX4Panel& panel,
								 const double* source,
								 double* target,
								 uint32_t nb,
								 uint32_t first_row,
								 uint32_t rows,
								 CpuPureX4Scratch& scratch)
	{
		++scratch.counters.beta_panels;
		for (uint32_t offset = 0; offset < rows;)
		{
			const uint32_t width = std::min<uint32_t>(cpu_x4_beta_width, rows - offset);
			for (uint32_t begin = 0; begin < panel.count;)
			{
				const uint32_t count = std::min<uint32_t>(cpu_x4_k, panel.count - begin);
				for (uint32_t row = 0; row < width; ++row)
				{
					const double* in = source + size_t(first_row + offset + row) * nb;
					double* packed	 = scratch.x.data() + size_t(row) * count;
					for (uint32_t k = 0; k < count; ++k)
						packed[k] = in[panel.source(begin + k)];
				}
				++scratch.counters.beta_calls;
				cblas_dgemm(CblasRowMajor,
							CblasNoTrans,
							CblasTrans,
							int(width),
							int(panel.rows),
							int(count),
							1.,
							scratch.x.data(),
							int(count),
							panel.weights.data() + begin,
							int(panel.count),
							begin ? 1. : 0.,
							scratch.y.data(),
							int(panel.rows));
				begin += count;
			}
			for (uint32_t row = 0; row < width; ++row)
			{
				double* out		  = target + size_t(first_row + offset + row) * nb + panel.first;
				const double* sum = scratch.y.data() + size_t(row) * panel.rows;
				for (uint32_t j = 0; j < panel.rows; ++j)
					out[j] += sum[j];
			}
			offset += width;
		}
	}

} // namespace svd2
