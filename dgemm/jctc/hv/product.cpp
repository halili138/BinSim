// Check PySCF's determinant order, fill the shared input and optionally compute one complete Hv.
#include "benchmark/vector.hpp"
#include "bshu/blas_threads.hpp"
#include "dgemm/operator/operator.hpp"
#include "reference/operator/operator.hpp"
#include <iostream>
#include <sys/mman.h>
#include <unistd.h>

namespace
{
	void check_order(const Space& ci)
	{
		require(ci.order == "aabb" && ci.sector == 0 && ci.na == ci.nb, "Expected equal spins and sector zero");
		const auto read = [](std::span<uint64_t> values)
		{
			std::cin.read(reinterpret_cast<char*>(values.data()), values.size_bytes());
			require(bool(std::cin), "Missing PySCF orbital labels or occupation masks");
		};
		std::vector<uint64_t> labels(ci.norb);
		read(labels);
		require(labels == ci.a_physical && labels == ci.b_physical, "Orbital label mismatch");
		size_t offset = 0;
		for (const auto& b : ci.blocks)
		{
			uint64_t irrep;
			read({ &irrep, 1 });
			require(b.ga == irrep && b.gb == irrep && b.na == b.nb && b.offset == offset, "CI block order mismatch");
			std::vector<uint64_t> masks(b.na);
			read(masks);
			for (size_t i = 0; i < b.na; ++i)
				require(ci.alpha.at(b.ai, i) == masks[i] && ci.beta.at(b.bi, i) == masks[i],
						"Occupation order mismatch");
			offset += b.na * b.nb;
		}
		require(offset == ci.dim && std::cin.peek() == EOF, "CI dimension mismatch");
	}

	struct MappedVector
	{
		std::span<double> values;

		MappedVector(int fd, size_t dimension)
		{
			const auto bytes = product(dimension, sizeof(double));
			require(ftruncate(fd, bytes) == 0, "Cannot size temporary vector");
			auto* address = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
			require(address != MAP_FAILED, "Cannot map temporary vector");
			values = { static_cast<double*>(address), dimension };
		}

		~MappedVector()
		{
			munmap(values.data(), values.size_bytes());
		}
	};
}

int main(int argc, char** argv)
try
{
	require(argc == 3 || argc == 4, "Expected operator.ham input_fd [output_fd]");
	pin_openblas_single_thread();
	bshu::InputSpace source(argv[1]);
	bshu::InputBuilder input(source);
	const auto& ci = input.basis();
	check_order(ci);
	MappedVector x(std::stoi(argv[2]), ci.dim);
	const binsim::Segment full{ 0, 0, ci.dim };
	const std::span<const binsim::Segment> parts(&full, 1);
	const auto square = binsim::reference::random_segments<binsim::Segment, double>(x.values, ci.dim, parts, 2026);
	if (argc == 4)
	{
		benchmark::detail::normalize(x.values, parts, square, benchmark::detail::Serial{});
		require(mprotect(x.values.data(), x.values.size_bytes(), PROT_READ) == 0, "Cannot protect common input");
		auto op = svd2::windowed::make_operator(input);
		input.release_factors();
		MappedVector y(std::stoi(argv[3]), ci.dim);
		op->apply(x.values, y.values);
	}
	std::cout << ci.dim << '\n';
}
catch (const std::exception& error)
{
	std::cerr << "JCTC product: " << error.what() << '\n';
	return 1;
}
