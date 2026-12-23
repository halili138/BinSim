#include "backend.hpp"
#include "framework.hpp"
#include "io.hpp"
#include "precompute/builder.hpp"
#include "bshu/blas_threads.hpp"
#include "bshu/svd2/cache.hpp"
#include "common/cli.hpp"
#include <span>
#ifdef __GLIBC__
#include <malloc.h>
#endif

namespace
{
	int hvec(const benchmark::Arguments& args)
	{
		using namespace benchmark;
		const auto& selected = backend(args.hv);
		const auto start	 = Clock::now();
		bshu::InputSpace source(args.path);
		bshu::InputBuilder input(source);
		precompute::Space space;
		precompute::Builder make(space);
		const size_t dimension = input.basis().dim;
		const auto& group	   = selected.group;
		const detail::Reference reference(args.fd);
		auto op = selected.make(input);
		input.release_factors();
#ifdef __GLIBC__
		// Return preparation memory before first touch of the input and output.
		malloc_trim(0);
#endif
		require(bool(op), "Missing benchmark operator");
		if (reference)
			reference.validate(dimension);
		const auto buffers		= make.buffers(*op);
		const auto parts		= op->segments();
		constexpr uint64_t seed = 2026;
		const auto square		= random_input(buffers.input, dimension, parts, seed);
		detail::normalize(buffers.input, parts, square, group);
		auto result		 = run(*op, buffers, group, reference, args.samples, start);
		result.backend	 = selected.name;
		result.dimension = dimension;
		result.seed		 = seed;
		detail::Report(std::cout).write(result);
		return 0;
	}

	int execute(int argc, char** argv, int rank)
	{
		using namespace benchmark;
		const auto args = arguments(argc, argv, backends, rank);
		if (!args)
			return argc < 2;
		pin_openblas_single_thread();
		switch (args->task)
		{
			case Task::hvec: return hvec(*args);
		}
		throw std::invalid_argument("Unknown benchmark task");
	}
}

int main(int argc, char** argv)
{
	return binsim::cli::launch(argc, argv, "Hv benchmark", execute);
}
