#pragma once
#include "framework.hpp"
#include "common/cli.hpp"
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string_view>

namespace lobpcg::io
{
	struct Command
	{
		std::string task = "fci";
		std::string path, input_file, output, hv;
		Options solver;
		uint64_t seed			   = 2026;
		bool sharded			   = false;
		size_t roots			   = 1;
		double floor			   = 0.1;
		bool hf					   = false;
		size_t memory_bytes		   = SIZE_MAX;
		size_t checkpoint_interval = 0;
	};

	inline void usage(std::ostream& out, const char* executable, const auto& backends)
	{
		constexpr auto options = " HAM [--task fci] "
								 "[--hv NAME] "
								 "[--seed N] [--memory-bytes N] [--input-vector PATH] [--output-vector PATH] "
								 "[--sharded] [--verbose] "
								 "[--guess random|hf] [--roots N] [--max-iterations N] [--tol T] [--relative-tol T] "
								 "[--dependence-tol T] [--floor T] [--residual-refresh N] [--checkpoint-interval N]";
		out << "Usage: " << executable << options << "\nHv:";
		for (const auto& backend : backends)
			out << ' ' << backend.name;
		out << '\n';
	}

	inline Command parse(int argc, char** argv, int rank, std::string_view default_hv)
	{
		Command args;
		args.path	 = argv[1];
		args.hv		 = default_hv;
		auto& solver = args.solver;
		std::string guess;
		solver.max_iterations = 600;
		for (int i = 2; i < argc; ++i)
		{
			const std::string_view key = argv[i];

			const auto read = [&](auto& target) { binsim::cli::read(argc, argv, i, target); };
			if (key == "--task")
				read(args.task);
			else if (key == "--hv")
				read(args.hv);
			else if (key == "--guess")
				read(guess);
			else if (key == "--seed")
				read(args.seed);
			else if (key == "--input-vector")
				read(args.input_file);
			else if (key == "--output-vector")
				read(args.output);
			else if (key == "--memory-bytes")
				read(args.memory_bytes);
			else if (key == "--sharded")
				args.sharded = true;
			else if (key == "--verbose")
				solver.timing = !rank;
			else if (key == "--roots")
				read(args.roots);
			else if (key == "--max-iterations")
				read(solver.max_iterations);
			else if (key == "--tol")
				read(solver.absolute_tolerance);
			else if (key == "--relative-tol")
				read(solver.relative_tolerance);
			else if (key == "--dependence-tol")
				read(solver.dependence_tolerance);
			else if (key == "--floor")
				read(args.floor);
			else if (key == "--residual-refresh")
				read(solver.residual_refresh);
			else if (key == "--checkpoint-interval")
				read(args.checkpoint_interval);
			else
				throw std::invalid_argument("Unknown LOBPCG option " + std::string(key));
		}
		const auto& output = args.output;
		require(output.empty() || !std::filesystem::exists(output) || !std::filesystem::equivalent(args.path, output),
				"Output vector would overwrite the BSHU file");
		require(guess.empty() || args.input_file.empty(), "Specify only one initial guess");
		require(guess.empty() || guess == "random" || guess == "hf", "Unknown LOBPCG guess");
		args.hf = guess == "hf";
		require(!args.checkpoint_interval || !output.empty(), "Checkpoints need an output vector path");
		return args;
	}

	// Only the logging rank tracks elapsed time between successive reports.
	class Reporter
	{
		using Clock = detail::Clock;
		std::ostream& log;
		Clock::time_point start = Clock::now(), previous = start;
		double last_hv = 0, last_ops = 0;

	  public:
		explicit Reporter(std::ostream& out) : log(out)
		{
			log << "\nLOBPCG iterations\n"
				   "Iteration |           Ritz value |     Residual |       Hv (s) |      Ops (s) |     Wall (s)\n";
		}

		void print(const Result& result)
		{
			const auto now		= Clock::now();
			const auto& seconds = result.timings.seconds;
			const double hv		= seconds[size_t(Phase::Operator)];
			double ops			= 0;
			for (size_t i = 0; i < seconds.size(); ++i)
				if (i != size_t(Phase::Operator))
					ops += seconds[i];
			const auto residual = *std::ranges::max_element(result.residual_norms);
			std::ostringstream line;
			line << std::setw(9) << result.iterations << " | " << std::setw(20) << std::fixed << std::setprecision(12)
				 << result.eigenvalues.front() << " | " << std::setw(12) << std::scientific << std::setprecision(2)
				 << residual << std::fixed << std::setprecision(6) << " | " << std::setw(12) << hv - last_hv << " | "
				 << std::setw(12) << ops - last_ops << " | " << std::setw(12)
				 << std::chrono::duration<double>(now - previous).count() << '\n';
			previous = now;
			last_hv	 = hv;
			last_ops = ops;
			if (result.status != Status::Iterating)
			{
				const char* status = result.status == Status::Converged ? "converged"
								   : result.status == Status::Stagnated ? "stagnated"
																		: "iteration limit";
				line << "\nLOBPCG summary\nStatus          | " << status << "\nIterations      | " << result.iterations
					 << "\nApplications    | " << result.operator_applications << "\nRefreshes       | "
					 << result.residual_refreshes << "\nDropped         | " << result.dropped_directions
					 << "\nResidual (Ha)   | " << std::scientific << std::setprecision(2) << residual << std::fixed
					 << std::setprecision(6) << "\nHv              | " << hv << " s"
					 << "\nLinear ops      | " << ops << " s"
					 << "\nWall            | " << std::chrono::duration<double>(now - start).count() << " s\n";
			}
			log << line.str() << std::flush;
		}
	};

	inline void report(std::ostream& out, const Result& r)
	{
		const bool converged = r.status == Status::Converged;
		out << std::boolalpha << std::setprecision(17);
		auto array = [&](std::span<const double> values)
		{
			out << '[';
			for (size_t j = 0; j < values.size(); ++j)
				out << (j ? "," : "") << values[j];
			out << ']';
		};
		const char* status = converged ? "converged" : r.status == Status::Stagnated ? "stagnated" : "iteration_limit";
		out << "{\"solver\":\"lobpcg\",\"converged\":" << converged << ",\"status\":\"" << status
			<< "\",\"energy\":" << r.eigenvalues.front() << ",\"residual\":" << r.residual_norms.front()
			<< ",\"iterations\":" << r.iterations << ",\"hv_calls\":" << r.operator_applications
			<< ",\"residual_refreshes\":" << r.residual_refreshes << ",\"dropped_directions\":" << r.dropped_directions
			<< ",\"eigenvalues\":";
		array(r.eigenvalues);
		out << ",\"residual_norms\":";
		array(r.residual_norms);
		out << "}\n";
	}
}
