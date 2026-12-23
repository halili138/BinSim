#include "backend.hpp"
#include "framework.hpp"
#include "io.hpp"
#include "bshu/blas_threads.hpp"
#include "bshu/local_blocks.hpp"
#include "bshu/vector_io.hpp"
#include "common/svd2/diagonal.hpp"
#include "common/cli.hpp"

namespace
{
	int fci(const davidson::io::Command& args)
	{
		using namespace davidson;
		bshu::InputSpace source(args.path);
		bshu::InputBuilder input(source);
		auto op			  = backend(args.hv).bind(input);
		const auto owned  = input.blocks();
		const auto& ci	  = input.basis();
		const auto& group = op->collective();
		const size_t n	  = op->local_size();
		bshu::check_partition(ci, owned, *op);

		input.release_off_diagonal();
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
			auto& state = make.state(n, group);
			if (!args.input_file.empty())
				bshu::vector_file(args.input_file, ci, owned, state, group, false);
			else
				binsim::collective_call(group,
										"Davidson initial guess failed on another rank",
										[&]
										{
											switch (args.guess)
											{
												case io::Guess::diagonal:
												{
													const auto index =
														davidson::detail::diagonal_minimum(ci, owned, diagonal, group);
													initial::determinant(ci, owned, state, index);
													if (ci.physical_irreps == 1)
														davidson::detail::perturb_endpoints(ci, owned, state);
													break;
												}
												case io::Guess::hf: initial::hf(ci, owned, state); break;
												case io::Guess::random:
													initial::random(ci, owned, state, args.seed);
													break;
											}
										});

			result = solve(make, *op, diagonal, state, args.solver);
			if (!args.output.empty())
				output = std::move(state);
		}
		if (!args.output.empty())
			bshu::vector_file(args.output, ci, owned, output, group, true, true, args.sharded);
		if (!group.rank())
			io::report(std::cout, result);
		return result.converged ? 0 : 2;
	}

	int run(int argc, char** argv, int rank)
	{
		using namespace davidson;
		if (argc < 2 || std::string_view(argv[1]) == "--help")
		{
			if (!rank)
				io::usage(std::cerr, argv[0], backends);
			return argc < 2;
		}
		const int threads = omp_get_max_threads();
		pin_openblas_single_thread();
		omp_set_num_threads(threads);

		const auto args = io::parse(argc, argv, rank, backends.front().name);
		if (args.task == "fci")
			return fci(args);
		throw std::invalid_argument("Unknown Davidson task " + args.task);
	}
}

int main(int argc, char** argv)
{
	return binsim::cli::launch(argc, argv, "Davidson", run);
}
