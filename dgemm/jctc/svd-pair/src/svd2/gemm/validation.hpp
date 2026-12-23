#pragma once

#include "svd2/data.hpp"
#include "svd2/gemm/pure_x4_kernel.hpp"
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace svd2::gemm
{
	template <class T>
	void validate_pure_x4(const View<T>& h, bool has_pure, const CpuPureX4View& view)
	{
		if constexpr (!std::is_same_v<T, double>)
		{
			if (!view.empty())
				throw std::invalid_argument("CPU X4 GEMM requires real FP64");
			return;
		}
		else
		{
			const int64_t groups = h.nroutes ? h.routes[h.nroutes - 1].end : 0;
			if (!view.selected_groups.empty() && view.selected_groups.size() != size_t(groups))
				throw std::invalid_argument("CPU X4 group selection size differs from the kernel");
			if (!view.empty() && (!has_pure || view.selected_groups.size() != size_t(groups)))
				throw std::invalid_argument("CPU X4 plan has no compatible pure groups");
			for (size_t gi = 0; gi < view.selected_groups.size(); ++gi)
				if (view.selected_groups[gi] > 1
					|| (view.selected_groups[gi] && h.groups[gi].kind != 1 && h.groups[gi].kind != 2))
					throw std::invalid_argument("CPU X4 selection contains an invalid group");
			const auto validate =
				[](std::span<const CpuPureX4Panel> panels, uint32_t width, uint32_t grain, bool sparse_alpha)
			{
				if (panels.empty())
					return;
				const size_t count = width / grain + (width % grain != 0);
				if (panels.size() != count)
					throw std::invalid_argument("CPU X4 panel count differs from the target axis");
				for (size_t i = 0; i < panels.size(); ++i)
				{
					const auto& panel	 = panels[i];
					const uint32_t first = uint32_t(i * grain);
					if (panel.first != first || panel.rows != std::min(grain, width - first))
						throw std::invalid_argument("CPU X4 panel range differs from the target axis");
					if (!panel.enabled())
					{
						if (!panel.weights.empty() || !panel.sources16.empty() || !panel.sources32.empty()
							|| !panel.row_offsets.empty() || !panel.columns.empty())
							throw std::invalid_argument("disabled CPU X4 panel retains numerical payload");
						continue;
					}
					if (!panel.sparse() && panel.count > INT32_MAX)
						throw std::invalid_argument("CPU X4 W row stride exceeds LP64 BLAS capacity");
					if ((panel.sources16.empty() == panel.sources32.empty())
						|| (panel.sources16.empty() ? panel.sources32.size() : panel.sources16.size()) != panel.count)
						throw std::invalid_argument("CPU X4 panel storage shape differs");
					if (panel.sparse())
					{
						if (!sparse_alpha || panel.row_offsets.size() != size_t(panel.rows) + 1
							|| panel.columns.size() != panel.weights.size() || panel.row_offsets.front() != 0
							|| panel.row_offsets.back() != panel.weights.size())
							throw std::invalid_argument("CPU X4 sparse alpha storage shape differs");
						for (uint32_t row = 0; row < panel.rows; ++row)
						{
							const size_t begin = panel.row_offsets[row], end = panel.row_offsets[row + 1];
							if (begin > end || end > panel.weights.size())
								throw std::invalid_argument("CPU X4 sparse row offsets are invalid");
							for (size_t entry = begin; entry < end; ++entry)
								if (panel.columns[entry] >= panel.count
									|| (entry > begin && panel.columns[entry - 1] >= panel.columns[entry])
									|| !std::isfinite(panel.weights[entry]) || panel.weights[entry] == 0.)
									throw std::invalid_argument("CPU X4 sparse entry is invalid");
						}
					}
					else if (!panel.columns.empty() || panel.weights.size() != size_t(panel.rows) * panel.count)
						throw std::invalid_argument("CPU X4 dense panel storage shape differs");
					for (uint32_t k = 0; k < panel.count; ++k)
						if (panel.source(k) >= width)
							throw std::invalid_argument("CPU X4 source coordinate is outside the target axis");
				}
			};
			validate(view.alpha, h.block.na, cpu_x4_alpha_rows, true);
			validate(view.beta, h.block.nb, cpu_x4_beta_rows, false);
		}
	}

} // namespace svd2::gemm
