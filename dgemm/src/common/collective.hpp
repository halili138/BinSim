#pragma once
#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <span>
#include <exception>

namespace binsim
{
	// All communication is on the caller thread, outside of OpenMP loops.
	// The default implementation is the one-rank identity.
	struct Collective
	{
		virtual ~Collective() = default;

		virtual int rank() const
		{
			return 0;
		}

		virtual int size() const
		{
			return 1;
		}

		virtual void sum(std::span<double>) const
		{}

		virtual void sum(std::span<uint64_t>) const
		{}

		virtual void max(std::span<double>) const
		{}

		virtual void broadcast(std::span<double>) const
		{}

		virtual size_t min(size_t value) const
		{
			return value;
		}

		virtual double minimum(double value) const
		{
			return value;
		}

		virtual bool all(bool value) const
		{
			return value;
		}

		virtual void agree(std::span<const std::byte>) const
		{}
	};

	// Synchronize failures between local phases, before the next collective.
	template <class Action>
	void collective_call(const Collective& group, const char* message, Action&& action)
	{
		if (group.size() == 1)
			return action();
		std::exception_ptr failure;
		try
		{
			action();
		}
		catch (...)
		{
			failure = std::current_exception();
		}
		if (!group.all(!failure))
		{
			if (failure)
				std::rethrow_exception(failure);
			throw std::runtime_error(message);
		}
	}
}
