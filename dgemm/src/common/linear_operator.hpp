#pragma once
#include "bshu/base.hpp"
#include "collective.hpp"

namespace binsim
{
	// Local entries have the same order for all vectors, including the diagonal.
	// Every rank participates in apply, even when it owns no entries.
	struct LinearOperator
	{
		virtual ~LinearOperator()		  = default;
		virtual size_t local_size() const = 0;

		virtual size_t dimension() const
		{
			return local_size();
		}

		// Distributed CI adapters expose the distribution's immutable local
		// order. Serial callers use the canonical order of their input Space.
		virtual std::span<const size_t> owned_blocks() const
		{
			return {};
		}

		virtual void apply(std::span<const double> x, std::span<double> hx) = 0;

		virtual const Collective& collective() const
		{
			static const Collective serial;
			return serial;
		}
	};
}
