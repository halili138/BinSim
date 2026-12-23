#pragma once
#include "profile.hpp"
#include "common/cli.hpp"
#include <cerrno>
#include <iomanip>
#include <optional>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace benchmark
{
	enum class Task
	{
		hvec
	};

	struct Arguments
	{
		Task task = Task::hvec;
		std::string path;
		std::string_view hv;
		size_t samples = 3;
		int fd		   = -1;
	};

	inline std::optional<Arguments> arguments(int argc, char** argv, const auto& backends, int rank)
	{
		std::string_view program(argv[0]);
		program.remove_prefix(program.find_last_of('/') + 1);
		Arguments args;
		for (const auto& entry : backends)
			if (program == entry.command)
				args.hv = entry.name;
		if (argc < 2 || std::string_view(argv[1]) == "--help")
		{
			if (!rank)
			{
				std::cout << "Usage: " << program << " HAM [--task hvec]";
				if (args.hv.empty())
					for (const auto& entry : backends)
						std::cout << (&entry == &backends.front() ? " --hv " : "|") << entry.name;
				std::cout << " [reference_fd] [--hv-samples COUNT]\n";
			}
			return std::nullopt;
		}
		args.path = argv[1];
		std::optional<size_t> samples;
		for (int i = 2; i < argc; ++i)
		{
			const std::string_view key = argv[i];
			if (key == "--task")
			{
				require(i + 1 < argc && std::string_view(argv[++i]) == "hvec", "Expected --task hvec");
				args.task = Task::hvec;
			}
			else if (key == "--hv")
			{
				require(args.hv.empty() && i + 1 < argc && *argv[i + 1], "Expected one Hv backend");
				args.hv = argv[++i];
			}
			else if (key == "--hv-samples")
			{
				require(!samples, "Repeated --hv-samples");
				binsim::cli::read(argc, argv, i, samples.emplace());
			}
			else if (args.fd < 0 && !key.starts_with("--"))
			{
				const auto [end, error] = std::from_chars(key.begin(), key.end(), args.fd);
				require(error == std::errc{} && end == key.end() && args.fd >= 0,
						"Expected a nonnegative reference descriptor");
			}
			else
				throw std::invalid_argument("Invalid Hv benchmark arguments");
		}
		require(!args.hv.empty(), "Specify an Hv backend with --hv");
		if (samples)
		{
			require(*samples && *samples < SIZE_MAX, "Expected a positive Hv sample count");
			args.samples = *samples;
		}
		return args;
	}

	namespace detail
	{
		// The reference descriptor belongs to the caller.
		class Reference
		{
			int fd;

		  public:
			explicit Reference(int fd = -1) : fd(fd)
			{}

			explicit operator bool() const
			{
				return fd >= 0;
			}

			void validate(size_t dimension) const
			{
				struct stat info
				{};

				require(!fstat(fd, &info) && uint64_t(info.st_size) == product(dimension, sizeof(double)),
						"Expected a full FP64 Hv reference");
			}

			void operator()(size_t first, std::span<double> values) const
			{
				const auto pos = off_t(product(first, sizeof(double)));
				auto bytes	   = std::as_writable_bytes(values);
				for (size_t done = 0; done < bytes.size();)
				{
					const auto n = pread(fd, bytes.data() + done, bytes.size() - done, pos + off_t(done));
					if (n < 0 && errno == EINTR)
						continue;
					require(n > 0, "Cannot read Hv reference");
					done += size_t(n);
				}
			}
		};

		class Report
		{
			std::ostream& out;

			void fields(const binsim::ProfileFields& entries, bool comma = true)
			{
				for (const auto& field : entries)
				{
					if (comma)
						out << ',';
					out << std::quoted(field.name) << ':';
					std::visit([this](const auto& item) { value(item); }, field.value);
					comma = true;
				}
			}

			template <class T>
			void value(const T& item)
			{
				if constexpr (std::is_same_v<T, std::nullptr_t>)
					out << "null";
				else if constexpr (std::is_same_v<T, bool>)
					out << (item ? "true" : "false");
				else if constexpr (std::is_same_v<T, std::string_view>)
					out << std::quoted(item);
				else if constexpr (std::is_arithmetic_v<T>)
					out << item;
				else if constexpr (std::is_same_v<T, binsim::ProfileFields>)
				{
					out << '{';
					fields(item, false);
					out << '}';
				}
				else
				{
					out << '[';
					for (size_t i = 0; i < item.size(); ++i)
					{
						if (i)
							out << ',';
						value(item[i]);
					}
					out << ']';
				}
			}

			void sample(const Sample& s, size_t index, bool warmup)
			{
				out << "{\"step\":" << index << ",\"warmup\":" << (warmup ? "true" : "false")
					<< ",\"wall_s\":" << s.wall_s << ",\"peak_rss_bytes\":" << s.peak_rss_bytes
					<< ",\"slowest_rank\":" << s.slowest_rank;
				fields(s.diagnostics);
				out << '}';
			}

		  public:
			explicit Report(std::ostream& out) : out(out)
			{}

			void write(const Result& result)
			{
				out << std::setprecision(17) << "{\"backend\":" << std::quoted(result.backend)
					<< ",\"dimension\":" << result.dimension << ",\"seed\":" << result.seed
					<< ",\"setup_s\":" << result.setup_s;
				fields(result.plan);
				out << ",\"samples\":[";
				sample(result.warmup, 0, true);
				for (size_t i = 0; i < result.samples.size(); ++i)
				{
					out << ',';
					sample(result.samples[i], i + 1, false);
				}
				out << "],\"formal_hv_calls\":" << result.samples.size() << ",\"mean_hv_s\":" << result.mean_hv_s
					<< ",\"peak_rss_bytes\":" << result.peak_rss_bytes << ",\"output_norm\":" << result.output_norm;
				if (const auto& error = result.reference_error)
					out << ",\"relative_l2\":" << error->relative_l2 << ",\"max_abs\":" << error->max_abs;
				fields(result.summary);
				out << "}\n";
			}
		};
	}
}
