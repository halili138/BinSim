#pragma once
#include "common/collective.hpp"
#include "base.hpp"

struct Space;

namespace bshu
{
	// Collective FP64 checkpoint I/O in v1.10.1 flat or rank-sharded format.
	// values concatenates the local CI blocks in ids order, including on empty ranks.
	// A read detects the format and can redistribute blocks to different owners.
	// A verifying read leaves values intact. A verifying write checks the staged data before publication.
	void vector_file(const std::string& path,
					 const ::Space& ci,
					 std::span<const size_t> ids,
					 std::span<double> values,
					 const binsim::Collective& workers,
					 bool write,
					 bool verify  = false,
					 bool sharded = false);
}
