#pragma once
#include "framework.hpp"
#include "common/cli.hpp"
#include <filesystem>
#include <iomanip>
#include <iostream>

namespace davidson::io
{
	enum class Guess
	{
		diagonal,
		hf,
		random
	};

	struct Command
	{
		std::string task = "fci";
		std::string path, input_file, output, hv;
		Options solver;
		uint64_t seed = 2026;
		bool sharded  = false;
		Guess guess	  = Guess::diagonal;
	};

	inline void usage(std::ostream& out, const char* program, const auto& backends)
	{
		constexpr auto arguments = " HAM [--task fci] [--hv NAME] "
								   "[--seed N] [--memory-bytes N] [--input-vector PATH] [--output-vector PATH] "
								   "[--sharded] [--verbose] "
								   "[--guess diagonal|hf|random] [--max-cycle N] [--max-space N] [--tol T] "
								   "[--tol-residual T] [--lindep T] [--level-shift T] [--follow-state]";

		out << "Usage: " << program << arguments << "\nHv:";
		for (const auto& entry : backends)
			out << ' ' << entry.name;
		out << '\n';
	}

	inline Command parse(int argc, char** argv, int rank, std::string_view default_hv)
	{
		Command args;
		args.path	 = argv[1];
		args.hv		 = default_hv;
		auto& solver = args.solver;
		std::string guess;
		bool verbose = false;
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
				read(solver.memory_bytes);
			else if (key == "--sharded")
				args.sharded = true;
			else if (key == "--verbose")
				verbose = true;
			else if (key == "--max-cycle")
				read(solver.max_cycle);
			else if (key == "--max-space")
				read(solver.max_space);
			else if (key == "--tol")
				read(solver.tol);
			else if (key == "--tol-residual")
				read(solver.tol_residual);
			else if (key == "--lindep")
				read(solver.lindep);
			else if (key == "--level-shift")
				read(solver.level_shift);
			else if (key == "--follow-state")
				solver.follow_state = true;
			else
				throw std::invalid_argument("Unknown Davidson option " + std::string(key));
		}
		require(args.output.empty() || !std::filesystem::exists(args.output)
					|| !std::filesystem::equivalent(args.path, args.output),
				"Output vector would overwrite the BSHU file");
		require(guess.empty() || args.input_file.empty(), "Specify only one initial guess");
		if (guess == "random")
			args.guess = Guess::random;
		else if (guess == "hf")
			args.guess = Guess::hf;
		else
			require(guess.empty() || guess == "diagonal", "Unknown Davidson guess");
		if (verbose && !rank)
			solver.progress = [](const Step& s)
			{
				std::cerr << std::setprecision(15) << "Davidson " << s.icyc + 1 << " space=" << s.space
						  << " e=" << s.energy << " de=" << s.de << " residual=" << s.residual
						  << " restart=" << s.restarted << " restore=" << s.restored << " Hv_s=" << s.timings.hv_s
						  << " wall_s=" << s.timings.wall_s << '\n';
			};
		return args;
	}

	inline void report(std::ostream& out, const Result& r)
	{
		out << std::boolalpha << std::setprecision(17) << "{\"solver\":\"davidson\",\"converged\":" << r.converged
			<< ",\"energy\":" << r.energy << ",\"residual\":" << r.residual << ",\"iterations\":" << r.iterations
			<< ",\"max_space\":" << r.max_space << ",\"restarts\":" << r.restarts << ",\"restores\":" << r.restores
			<< "}\n";
	}
}
