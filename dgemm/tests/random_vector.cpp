#include "benchmark/vector.hpp"
#include "reference/operator/operator.hpp"
#include <charconv>
#include <cstdio>
#include <iostream>

int main(int argc, char** argv)
try
{
	require(argc == 2, "Usage: binsim_test_vector DIMENSION");
	std::string_view arg(argv[1]);
	size_t n				= 0;
	const auto [end, error] = std::from_chars(arg.begin(), arg.end(), n);
	require(error == std::errc{} && end == arg.end() && n, "Invalid dimension");
	std::vector<double> x(n);
	const std::array parts{ binsim::Segment{ 0, 0, n } };
	const auto square = binsim::reference::random_segments<binsim::Segment, double>(x, n, parts, 2026);
	benchmark::detail::normalize(x, parts, square, benchmark::detail::Serial{});
	require(std::fwrite(x.data(), sizeof(double), n, stdout) == n, "Cannot write reference input");
	return 0;
}
catch (const std::exception& e)
{
	std::cerr << e.what() << '\n';
	return 1;
}
