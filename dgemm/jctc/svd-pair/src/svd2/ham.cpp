// ham2: BSI1 integrals -> SVD1 factors -> shared SVD2 factors -> BSH2 cache.
#include "blas_threads.hpp"
#include "settings.hpp"
#include "staged_file.hpp"
#include "svd2/cache.hpp"

#include <cstdio>

int main(int argc, char** argv)
{
	pin_openblas_single_thread();
	try
	{
		require(argc == 2, "usage: binsim_ham2 ham.toml");
		Settings c(argv[1]);
		auto integrals = read_integrals(c.path("input.integrals"));
		CompileOptions o;
		o.mapping		  = qubit_mapping(c.string("compile.mapping", "jw"));
		o.jw_tol		  = c.number("compile.jw_tol", o.jw_tol);
		o.svd_tol		  = c.number("compile.svd_tol", o.svd_tol);
		o.factor_atol	  = c.number("compile.factor_atol", o.factor_atol);
		o.basis_atol	  = c.number("compile.basis_atol", o.basis_atol);
		o.basis_rtol	  = c.number("compile.basis_rtol", o.basis_rtol);
		const auto sector = uint64_t(c.integer("space.sector", 0));
		const auto order  = c.string("space.fermion_order", integrals.order);
		require(order == integrals.order, "space.fermion_order differs from the integrals cache");
		const bool symmetry = c.boolean("space.symmetry", true);
		require(symmetry || sector == 0, "space.sector must be 0 when space.symmetry is false");
		// The XOR encoding uses zero for the one-based trivial irrep label 1.
		const std::vector<uint64_t> trivial_labels(integrals.a_labels.size(), 0);
		const auto virtual_labels = [&](const char* key)
		{
			std::vector<uint64_t> result;
			const auto node = c.at(key);
			if (!node)
				return result;
			const auto* values = node.as_array();
			require(values && values->size() == size_t(integrals.norb),
					std::string(key) + " must contain one label per active orbital");
			for (const auto& value : *values)
			{
				const auto label = value.value<int64_t>();
				require(value.is_integer() && label && *label >= 0,
						std::string(key) + " must contain nonnegative integer labels");
				result.push_back(uint64_t(*label));
			}
			return result;
		};

		SpaceHeader space(integrals.norb,
						  integrals.na,
						  integrals.nb,
						  symmetry ? integrals.physical_irreps : 1,
						  sector,
						  order,
						  symmetry ? integrals.a_labels : trivial_labels,
						  symmetry ? integrals.b_labels : trivial_labels,
						  virtual_labels("space.a_virtual"),
						  virtual_labels("space.b_virtual"),
						  o.mapping);
		std::string dimensions;
		if (!c.boolean("space.selected", false))
		{
			Space full(space);
			dimensions = " dim=" + std::to_string(full.dim) + " blocks=" + std::to_string(full.blocks.size());
		}
		auto compiled = [&]()
		{
			if (!c.at("input.prepared_ham"))
				return svd2::compile(integrals, o);
			integrals.validate();
			o.validate();
			auto cached		  = svd2::read_ham<double, SpaceHeader>(c.path("input.prepared_ham"));
			const auto& prior = cached.compiled.options;
			require(cached.space.norb == space.norb && cached.space.na == space.na && cached.space.nb == space.nb
						&& cached.space.order == space.order && cached.space.qubits.kind == space.qubits.kind,
					"prepared Hamiltonian and requested space differ in dimensions or encoding");
			require(prior.jw_tol == o.jw_tol && prior.svd_tol == o.svd_tol && prior.factor_atol == o.factor_atol
						&& prior.basis_atol == o.basis_atol && prior.basis_rtol == o.basis_rtol,
					"prepared Hamiltonian and requested compiler tolerances differ");
			return std::move(cached.compiled);
		}();
		StagedFile output(c.path("output.ham"));
		svd2::write_ham(output.temp.string(), space, compiled);
		std::filesystem::rename(output.temp, output.dest);
		std::printf("ham2: mapping=%s norb=%d%s diagonal=%zu groups=%zu alpha=%zu beta=%zu "
					"discarded=%.3e clearing=%.3e shared_error=%.3e\n",
					space.qubits.name(),
					integrals.norb,
					dimensions.c_str(),
					compiled.diagonal.size(),
					compiled.groups.size(),
					compiled.alpha.size(),
					compiled.beta.size(),
					compiled.discarded,
					compiled.clearing,
					compiled.shared_error);
		return 0;
	}
	catch (const std::exception& e)
	{
		std::fprintf(stderr, "binsim_ham2: %s\n", e.what());
		return 1;
	}
}
