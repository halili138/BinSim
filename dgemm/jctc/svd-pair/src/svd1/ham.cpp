// ham: 读积分, 建 Space, 做组内一次 SVD, 写 ham 缓存.
#include "blas_threads.hpp"
#include "svd1/cache.hpp"
#include "svd1/compiler.hpp"
#include "settings.hpp"

#include <cstdio>

int main(int argc, char** argv)
{
	pin_openblas_single_thread();
	try
	{
		if (argc != 2)
			throw std::runtime_error("usage: binsim_ham ham.toml");
		Settings c(argv[1]);

		auto integrals = read_integrals(c.path("input.integrals"));
		CompileOptions o;
		o.mapping		  = qubit_mapping(c.string("compile.mapping", "jw"));
		o.jw_tol		  = c.number("compile.jw_tol", o.jw_tol);
		o.svd_tol		  = c.number("compile.svd_tol", o.svd_tol);
		const auto sector = uint64_t(c.integer("space.sector", 0));
		const auto order  = c.string("space.fermion_order", integrals.order);
		require(order == integrals.order, "space.fermion_order differs from the integrals cache");
		const bool symmetry = c.boolean("space.symmetry", true);
		require(symmetry || sector == 0, "space.sector must be 0 when space.symmetry is false");
		// The XOR encoding uses zero for the one-based trivial irrep label 1.
		const std::vector<uint64_t> trivial_labels(integrals.a_labels.size(), 0);

		Space space(integrals.norb,
					integrals.na,
					integrals.nb,
					symmetry ? integrals.physical_irreps : 1,
					sector,
					order,
					symmetry ? integrals.a_labels : trivial_labels,
					symmetry ? integrals.b_labels : trivial_labels,
					{},
					{},
					o.mapping);
		auto compiled = [&]()
		{
			if (!c.at("input.prepared_ham"))
				return compile(integrals, o);
			// The pipeline selects this cache using the same integral and compiler settings.
			integrals.validate();
			o.validate();
			auto cached = read_ham(c.path("input.prepared_ham"));
			require(cached.space.norb == space.norb && cached.space.na == space.na && cached.space.nb == space.nb
						&& cached.space.order == space.order && cached.space.qubits.kind == space.qubits.kind,
					"prepared Hamiltonian and requested space differ in dimensions or encoding");
			return std::move(cached.compiled);
		}();
		write_ham(c.path("output.ham"), space, compiled);

		std::printf("ham: mapping=%s norb=%d dim=%zu blocks=%zu groups=%zu discarded=%.3e\n",
					space.qubits.name(),
					integrals.norb,
					space.dim,
					space.blocks.size(),
					compiled.groups.size(),
					compiled.discarded);
		return 0;
	}
	catch (const std::exception& e)
	{
		std::fprintf(stderr, "binsim_ham: %s\n", e.what());
		return 1;
	}
}
