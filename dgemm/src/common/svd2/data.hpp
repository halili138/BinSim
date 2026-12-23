#pragma once

#include <cstdint>

// CPU Hvec port from v1.12.1 at 57da721.
namespace svd2
{

	// All coordinates and offsets are zero based. The owner of a view owns its immutable payloads.
	struct Range
	{
		int64_t begin;
		int64_t end;
	};

	struct Block
	{
		uint32_t na;
		uint32_t nb;
		int64_t a_bucket;
		int64_t b_bucket;
		int64_t diag_a_origin;
		int64_t diag_b_origin;
	};

	template <class T>
	struct Group
	{
		int64_t a_link;
		int64_t b_link;
		int64_t a_origin;
		int64_t b_origin;
		int64_t a_stride;
		int64_t b_stride;
		int32_t ka;
		int32_t kb;
		int32_t kind;
		const T* a_phi;
		const T* b_phi;
		const T* core;
		const T* pure_coefficients = nullptr;
		const T* pure_projection   = nullptr;
	};

	// One target block, with borrowed shared factors and target-local connections.
	template <class T>
	struct View
	{
		Block block;
		int64_t nroutes;
		int64_t nconnections;
		int64_t max_components;
		int64_t diag_rank;
		int64_t diag_na;
		int64_t diag_nb;
		const Group<T>* groups;
		const Range* routes;
		const int64_t* route_ids;
		const int64_t* sources;
		const Range* a_links;
		const Range* b_links;
		const int64_t* a_row_offsets;
		const int32_t* a_row_edges;
		const uint32_t* a_src;
		const uint32_t* b_src;
		const uint32_t* b_dst;
		const T* diag_fa;
		const T* diag_fb;
	};

} // namespace svd2
