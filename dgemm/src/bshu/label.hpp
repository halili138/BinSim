#pragma once
#include "base.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

// Precomputed GF(2) label columns. Masks[b] contains the orbitals whose
// label has bit b set; label_fast(x) computes the parity of each selected
// column with one popcount per label bit. This mirrors the v1.11
// FastLabelMap and is the primitive used by label partition/search code.
class LabelMasks
{
	std::array<Mask, 64> masks_{};
	uint8_t width_ = 0;

  public:
	LabelMasks() = default;

	explicit LabelMasks(std::span<const uint64_t> labels, int width)
	{
		require(width >= 0 && width <= 64, "label width must be in 0..64");
		require(labels.size() <= orbital_mask_bits, "label vector exceeds orbital mask width");
		for (auto value : labels)
			require(width == 64 || value < (uint64_t(1) << width), "label value exceeds the requested width");
		width_ = static_cast<uint8_t>(width);
		for (int bit = 0; bit < width; ++bit)
		{
			Mask mask = 0;
			for (size_t orbital = 0; orbital < labels.size(); ++orbital)
				if ((labels[orbital] >> bit) & 1)
					mask |= Mask(1) << orbital;
			masks_[bit] = mask;
		}
	}

	explicit LabelMasks(std::span<const uint64_t> labels) : LabelMasks(labels, inferred_width(labels))
	{}

	int width() const
	{
		return width_;
	}

	Mask mask(int bit) const
	{
		require(bit >= 0 && bit < width_, "label bit is outside the mapped width");
		return masks_[bit];
	}

	uint64_t operator()(Mask x) const
	{
		uint64_t result = 0;
		for (int bit = 0; bit < width_; ++bit)
			result |= uint64_t(popcnt(x & masks_[bit]) & 1) << bit;
		return result;
	}

  private:
	static int inferred_width(std::span<const uint64_t> labels)
	{
		uint64_t maximum = 0;
		for (auto value : labels)
			maximum = std::max(maximum, value);
		return std::bit_width(maximum);
	}
};

// Independent maps for the two configuration axes. The axes may use different
// label widths; this is the C++ counterpart of the v1.11 FastLabelMap.
struct FastLabelMap
{
	LabelMasks a;
	LabelMasks b;

	FastLabelMap(std::span<const uint64_t> a_labels, std::span<const uint64_t> b_labels) : a(a_labels), b(b_labels)
	{}

	FastLabelMap(std::span<const uint64_t> a_labels, int a_width, std::span<const uint64_t> b_labels, int b_width)
		: a(a_labels, a_width),
		  b(b_labels, b_width)
	{}

	std::pair<uint64_t, uint64_t> operator()(Mask a_mask, Mask b_mask) const
	{
		return { a(a_mask), b(b_mask) };
	}
};

inline uint64_t label_fast(Mask x, std::span<const Mask> masks)
{
	uint64_t result = 0;
	for (size_t bit = 0; bit < masks.size(); ++bit)
		result |= uint64_t(popcnt(x & masks[bit]) & 1) << bit;
	return result;
}
