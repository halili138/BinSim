#pragma once

#include <ankerl/unordered_dense.h>
#include <cstdint>
#include <utility>

// A block is identified by two full-width labels, one for each spin axis.
using BlockLabel = uint64_t;
using BlockKey	 = std::pair<BlockLabel, BlockLabel>;
using BlockMap	 = ankerl::unordered_dense::map<BlockKey, int64_t>;

inline int64_t find_block(const BlockMap* map, BlockLabel alpha, BlockLabel beta)
{
	const auto it = map->find({ alpha, beta });
	return it == map->end() ? -1 : it->second;
}
