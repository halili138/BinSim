#pragma once
#include <any>
#include <cstddef>
#include <memory>
#include <utility>
#include <cstdint>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

namespace binsim
{
	// Owning handle for one contiguous vector. The original allocator's deleter
	// and the logical subrange (possibly inside a guarded mapping) travel together.
	class VectorStorage
	{
		std::unique_ptr<void, void (*)(void*)> storage;

	  public:
		std::span<double> values;

		template <class T>
		VectorStorage(std::span<double> values, T&& owner)
			: storage(new T(std::move(owner)), [](void* p) { delete static_cast<T*>(p); }),
			  values(values)
		{}
	};

	struct Buffers
	{
		std::span<double> input, output;
		std::any* diagnostics = nullptr;
	};

	// Canonical interval owned by the rank, mapped into a possibly shared vector.
	struct Segment
	{
		size_t global, local, count;
		std::span<const uint32_t> columns{};

		size_t index(size_t i) const
		{
			if (columns.empty())
				return local + i;
			const auto col = i % columns.size();
			return local + i - col + columns[col];
		}
	};

	// A measurement owns its diagnostic values. Names and labels are static
	// backend constants, independent of the lifetime of the execution.
	struct ProfileField;
	using ProfileFields = std::vector<ProfileField>;

	struct ProfileField
	{
		std::string_view name;
		std::variant<std::nullptr_t,
					 bool,
					 int64_t,
					 uint64_t,
					 double,
					 std::string_view,
					 std::vector<int>,
					 std::vector<size_t>,
					 ProfileFields,
					 std::vector<ProfileFields>>
			value;
	};

	// Execution and per-run diagnostics cannot replace the bound storage.
	class ProfiledExecution
	{
		Segment full;

	  protected:
		explicit ProfiledExecution(size_t dimension = 0) : full{ 0, 0, dimension }
		{}

	  public:
		virtual ~ProfiledExecution() = default;

		virtual std::span<const Segment> segments() const
		{
			return { &full, 1 };
		}

		// Bind the initialized buffers for the duration of the sample loop.
		virtual void ready(Buffers)
		{}

		virtual ProfileFields describe() const
		{
			return {};
		}

		virtual void before()
		{}

		virtual void apply(std::span<const double>, std::span<double>, std::any*) = 0;

		// The caller supplies the slowest rank for this application of Hv.
		virtual ProfileFields after(int, const std::any*)
		{
			return {};
		}

		// Release bindings and return final diagnostics while the buffers are live.
		virtual ProfileFields complete(Buffers)
		{
			return {};
		}
	};

	// The benchmark Space owns each returned allocation.
	class ProfiledOperator : public ProfiledExecution
	{
	  protected:
		using ProfiledExecution::ProfiledExecution;

	  public:
		// Return one vector ready to fill. Shared layouts allocate the same
		// logical vector collectively within each shared-memory group.
		virtual VectorStorage allocate_vector() const = 0;

		virtual std::any allocate_diagnostics() const
		{
			return {};
		}
	};
}
