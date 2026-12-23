#include "builder.hpp"

namespace svd2::windowed::precompute
{
	void Builder::release_axis_work(bool keep_panel_indices)
	{
		x2_source.reset();
		row_index.reset();
		// The calls already hold the X2 and X4 views. Only a second socket
		// needs the X4 mapping to address its first-touch copy of the panels.
		const auto discard = [&]<class T>(Entry entry, std::vector<T>& buffer)
		{
			tables.usage[size_t(entry)].bytes -= buffer.capacity() * sizeof(T);
			std::vector<T>().swap(buffer);
		};
		if (auto& rows = tables.x2_edges)
		{
			discard(Entry::x2_edges, rows->couplings);
			for (auto& side : rows->by_pair)
				discard(Entry::x2_edges, side);
		}
		if (auto& fields = tables.x2_fields)
			for (auto& side : fields->by_pair)
				discard(Entry::x2_fields, side);
		if (auto& panels = tables.x4_panels)
		{
			discard(Entry::x4_panels, panels->couplings);
			if (!keep_panel_indices)
				discard(Entry::x4_panels, panels->by_pair);
		}
	}

	size_t Builder::mixed_pair_count() const
	{
		return product(space.blocks.size(), space.blocks.size());
	}

	BlockRoute Builder::mixed_pair(size_t id) const
	{
		const auto n = space.blocks.size();
		return BlockRoute{ id / n, id % n };
	}
}
