// ham2: BSI1 integrals -> SVD1 factors -> shared SVD2 factors -> BSHU cache.
#include "bshu/blas_threads.hpp"
#include "bshu/ham_settings.hpp"
#include "bshu/staged_file.hpp"
#include "cache.hpp"

#include <cstdio>

template <class T>
static int prepare(const Settings& c, Integrals<T> integrals)
{
	CompileOptions o;
	o.mapping		  = qubit_mapping(c.string("compile.mapping", "jw"));
	o.jw_tol		  = c.number("compile.jw_tol", o.jw_tol);
	o.svd_tol		  = c.number("compile.svd_tol", o.svd_tol);
	o.factor_atol	  = c.number("compile.factor_atol", o.factor_atol);
	o.basis_atol	  = c.number("compile.basis_atol", o.basis_atol);
	o.basis_rtol	  = c.number("compile.basis_rtol", o.basis_rtol);
	o.penalties		  = ham_penalties(c);
	const auto sector = uint64_t(c.integer("space.sector", 0));
	const auto order  = c.string("space.fermion_order", integrals.order);
	require(order == integrals.order, "space.fermion_order differs from the integrals cache");
	// Keep the complete SVD1 group set in the unified BSHU file.
	require(!c.at("compile.retain_pure_svd1"),
			"compile.retain_pure_svd1 is no longer needed; svd2 caches always retain the SVD1 groups");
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
	std::vector<Retained<T>> svd1_groups;
	std::string svd1_request, svd1_id;
	double svd1_discarded = 0;
	auto compiled		  = [&]()
	{
		if (!c.at("input.prepared_ham"))
		{
			auto first	   = ::compile(integrals, o);
			integrals	   = {};
			svd1_groups	   = first.groups;
			svd1_request   = first.request;
			svd1_id		   = first.id;
			svd1_discarded = first.discarded;
			return svd2::share(std::move(first));
		}
		integrals.validate();
		integrals = {};
		o.validate();
		auto cached		  = svd2::read_ham<T, SpaceHeader>(c.path("input.prepared_ham"));
		const auto& prior = cached.compiled.options;
		require(cached.space.norb == space.norb && cached.space.na == space.na && cached.space.nb == space.nb
					&& cached.space.order == space.order && cached.space.qubits.kind == space.qubits.kind,
				"prepared Hamiltonian and requested space differ in dimensions or encoding");
		require(prior.jw_tol == o.jw_tol && prior.svd_tol == o.svd_tol && prior.factor_atol == o.factor_atol
					&& prior.basis_atol == o.basis_atol && prior.basis_rtol == o.basis_rtol,
				"prepared Hamiltonian and requested compiler tolerances differ");
		require(prior.penalties == o.penalties.resolved(space.norb, space.na, space.nb),
				"prepared Hamiltonian and requested penalties differ");
		auto svd1	   = read_ham_file<T>(c.path("input.prepared_ham"), ham_space | ham_options | ham_svd1);
		svd1_request   = std::move(svd1.request);
		svd1_id		   = std::move(svd1.id);
		svd1_discarded = svd1.discarded;
		for (auto* part : { &svd1.diagonal, &svd1.pure, &svd1.mixed })
			if (*part)
				for (auto& g : **part)
					svd1_groups.push_back(std::move(g));
		return std::move(cached.compiled);
	}();
	::Compiled<T> svd1;
	svd1.norb	   = compiled.norb;
	svd1.order	   = compiled.order;
	svd1.options   = compiled.options;
	svd1.request   = std::move(svd1_request);
	svd1.id		   = std::move(svd1_id);
	svd1.discarded = svd1_discarded;
	svd1.groups	   = std::move(svd1_groups);
	StagedFile output(c.path("output.ham"));
	write_ham_file<T>(output.temp.string(), space, svd1, compiled);
	std::filesystem::rename(output.temp, output.dest);
	std::printf("ham2: mapping=%s norb=%d%s diagonal=%zu groups=%zu alpha=%zu beta=%zu "
				"svd1_groups=%zu discarded=%.3e clearing=%.3e shared_error=%.3e\n",
				space.qubits.name(),
				space.norb,
				dimensions.c_str(),
				compiled.diagonal.size(),
				compiled.groups.size(),
				compiled.alpha.size(),
				compiled.beta.size(),
				svd1.groups.size(),
				compiled.discarded,
				compiled.clearing,
				compiled.shared_error);
	return 0;
}

int main(int argc, char** argv)
{
	pin_openblas_single_thread();
	try
	{
		require(argc == 2, "usage: binsim_ham2 ham.toml");
		Settings c(argv[1]);
		return visit_integrals(c.path("input.integrals"),
							   [&](auto integrals) { return prepare(c, std::move(integrals)); });
	}
	catch (const std::exception& e)
	{
		std::fprintf(stderr, "binsim_ham2: %s\n", e.what());
		return 1;
	}
}
