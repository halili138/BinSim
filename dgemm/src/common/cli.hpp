#pragma once
#include <charconv>
#include <cmath>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace binsim::cli
{
	template <class T>
	void read(int argc, char** argv, int& index, T& target)
	{
		const std::string_view key = argv[index];
		if (++index >= argc)
			throw std::invalid_argument("Missing value for " + std::string(key));
		const std::string_view value = argv[index];
		if constexpr (std::is_same_v<T, std::string>)
			target = value;
		else
		{
			const auto [end, error] = std::from_chars(value.begin(), value.end(), target);
			if (error != std::errc{} || end != value.end() || !std::isfinite(target))
				throw std::invalid_argument("Invalid value for " + std::string(key));
		}
	}

	inline int launch(int argc, char** argv, std::string_view name, int (*run)(int, char**, int))
	{
		int rank   = 0;
		int status = 0;
		try
		{
			status = run(argc, argv, rank);
		}
		catch (const std::exception& error)
		{
			std::cerr << name << " rank " << rank << ": " << error.what() << '\n';
			status = 1;
		}
		return status;
	}
}
