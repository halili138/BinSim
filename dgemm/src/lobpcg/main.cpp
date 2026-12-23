#include "backend.hpp"
#include "framework.hpp"
#include "io.hpp"
#include "bshu/blas_threads.hpp"
#include "bshu/local_blocks.hpp"
#include "bshu/vector_io.hpp"
#include "common/svd2/diagonal.hpp"
#include "common/cli.hpp"
#include <optional>

namespace
{
	int fci(const lobpcg::io::Command& args)
	{
		using namespace lobpcg;
		const size_t limit = precompute::Builder::local_size_limit(args.roots, args.memory_bytes);
		bshu::InputSpace source(args.path);
		bshu::InputBuilder input(source);
		auto op			  = backend(args.hv).bind(input);
		const auto owned  = input.blocks();
		const auto& ci	  = input.basis();
		const auto& group = op->collective();
		const size_t n	  = op->local_size();
		require(group.all(n <= limit), "CI vectors exceed the memory budget");
		require(args.roots <= ci.dim, "LOBPCG: invalid root count");
		bshu::check_partition(ci, owned, *op);

		input.release_off_diagonal();

		const auto save = [&](const std::string& path, std::span<double> vector)
		{ bshu::vector_file(path, ci, owned, vector, group, true, true, args.sharded); };
		Result result;
		AlignedVector<double> output;
		{
			precompute::Space space;
			precompute::Builder make(space);
			const auto diagonal =
				make.diagonal(n,
							  group,
							  [&](std::span<double> dst) { svd2::expand_diagonal(ci, input.diagonal(), owned, dst); });
			input.release_diagonal();
			auto& states = make.states(args.roots, n, group);
			if (!args.input_file.empty())
				bshu::vector_file(args.input_file, ci, owned, states.front(), group, false);
			binsim::collective_call(group,
									"LOBPCG: initial block setup failed on another rank",
									[&]
									{
										if (args.hf)
											initial::hf(ci, owned, states.front());
										const size_t first_random = args.hf || !args.input_file.empty() ? 1 : 0;
										for (size_t j = first_random; j < args.roots; ++j)
											initial::random(ci, owned, states[j], args.seed + j);
									});

			size_t saved = 0;
			auto solver	 = args.solver;
			std::optional<io::Reporter> reporter;
			if (solver.timing)
				reporter.emplace(std::cerr);
			if (reporter || args.checkpoint_interval)
			{
				solver.progress = [&](const Result& r)
				{
					if (args.checkpoint_interval && r.status == Status::Iterating && r.iterations != saved
						&& !(r.iterations % args.checkpoint_interval))
					{
						save(args.output + ".checkpoint-" + std::to_string(r.iterations), states.front());
						saved = r.iterations;
					}
					if (reporter)
						reporter->print(r);
				};
			}
			result = solve(make, *op, diagonal, states, solver, args.floor);
			if (!args.output.empty())
				output = std::move(states.front());
		}
		if (!args.output.empty())
			save(args.output, output);
		if (!group.rank())
			io::report(std::cout, result);
		return result.status == Status::Converged ? 0 : 2;
	}

	int run(int argc, char** argv, int rank)
	{
		using namespace lobpcg;
		if (argc < 2 || std::string_view(argv[1]) == "--help")
		{
			if (!rank)
				io::usage(std::cerr, argv[0], backends);
			return argc < 2;
		}
		const int threads = omp_get_max_threads();
		pin_openblas_single_thread();
		omp_set_num_threads(threads);

		auto args = io::parse(argc, argv, rank, backends.front().name);
		if (args.task == "fci")
			return fci(args);
		throw std::invalid_argument("Unknown LOBPCG task " + args.task);
	}
}

int main(int argc, char** argv)
{
	return binsim::cli::launch(argc, argv, "LOBPCG", run);
}
