#pragma once
#include "space.hpp"

namespace benchmark::precompute
{
	class Builder
	{
		Space& tables;

	  public:
		explicit Builder(Space& space) : tables(space)
		{}

	  private:
		std::any& diagnostics(const binsim::ProfiledOperator& op)
		{
			if (!tables.diagnostics)
				tables.diagnostics.emplace(op.allocate_diagnostics());
			return *tables.diagnostics;
		}

	  public:
		std::span<double> input(const binsim::ProfiledOperator& op)
		{
			if (!tables.input)
				tables.input.emplace(op.allocate_vector());
			return tables.input->values;
		}

		std::span<double> output(const binsim::ProfiledOperator& op)
		{
			if (!tables.output)
				tables.output.emplace(op.allocate_vector());
			return tables.output->values;
		}

		void release_input()
		{
			tables.input.reset();
		}

		void release_output()
		{
			tables.output.reset();
		}

		binsim::Buffers buffers(const binsim::ProfiledOperator& op)
		{
			return { input(op), output(op), &diagnostics(op) };
		}
	};
}
