#pragma once
#include "blas_threads.hpp"
#include "metrics.hpp"
#include "settings.hpp"
#include "space.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

namespace hvec_benchmark
{
	struct BenchmarkOptions
	{
		uint64_t seed				 = 1;
		uint64_t memory_budget_bytes = uint64_t(2) << 30;
		int iterations				 = 10;
		int warmup					 = 0;

		void validate() const
		{
			require(iterations > 0 && warmup >= 0 && memory_budget_bytes > 0, "invalid hvec benchmark options");
		}
	};

	struct HvecSample
	{
		StepMetrics metrics;
		double output_norm = 0;
	};

	struct HvecReport
	{
		BenchmarkOptions options;
		std::string contraction_requested, contraction_effective, contraction_fallback;
		std::string state_generator;
		uint64_t alpha_panels = 0, beta_panels = 0, alpha_blas = 0, beta_blas = 0, alpha_sparse = 0;
		std::vector<HvecSample> samples;
		uint64_t runtime_payload_bytes = 0;
		uint64_t vector_payload_bytes  = 0;
		double final_norm			   = 0;
		double mean_wall_s			   = 0;
		double stddev_wall_s		   = 0;
		double min_wall_s			   = 0;
		double max_wall_s			   = 0;
		double mean_cpu_s			   = 0;
		double total_wall_s			   = 0;
		double total_cpu_s			   = 0;
		double mean_rss_bytes		   = 0;
		uint64_t max_rss_bytes		   = 0;
		uint64_t peak_rss_bytes		   = 0;
	};

	// Serialize the existing samples after the timed loop, without storing vectors.
	inline void write_report(const std::string& path, const HvecReport& report, size_t dimension, const char* mapping)
	{
		require(!report.samples.empty(), "cannot save an empty hvec benchmark report");
		std::ofstream out(path);
		require(out.good(), "cannot open hvec report: " + path);
		out.imbue(std::locale::classic());
		out << std::setprecision(std::numeric_limits<double>::max_digits10);
		auto number = [&](double value)
		{
			require(std::isfinite(value), "cannot save nonfinite hvec benchmark value");
			out << value;
		};
		const size_t first = report.options.warmup == 0 && report.samples.size() > 1 ? 1 : 0;
		out << "{\"schema\":\"binsim.hvec.native.v1\",\"dimension\":" << dimension
			<< ",\"mapping\":" << std::quoted(mapping);
		if (!report.state_generator.empty())
			out << ",\"state_generator\":" << std::quoted(report.state_generator);
		if (!report.contraction_requested.empty())
		{
			out << ",\"contraction\":{\"requested\":" << std::quoted(report.contraction_requested)
				<< ",\"effective\":" << std::quoted(report.contraction_effective)
				<< ",\"fallback_reason\":" << std::quoted(report.contraction_fallback);
			out << ",\"last_alpha_panels\":" << report.alpha_panels << ",\"last_beta_panels\":" << report.beta_panels
				<< ",\"last_alpha_blas_calls\":" << report.alpha_blas
				<< ",\"last_beta_blas_calls\":" << report.beta_blas
				<< ",\"last_alpha_sparse_calls\":" << report.alpha_sparse;
			out << '}';
		}
		out << ",\"omp_max_threads\":" << omp_get_max_threads() << ",\"options\":{\"seed\":" << report.options.seed
			<< ",\"iterations\":" << report.options.iterations << ",\"warmup\":" << report.options.warmup
			<< ",\"memory_budget_bytes\":" << report.options.memory_budget_bytes
			<< "},\"runtime_payload_bytes\":" << report.runtime_payload_bytes
			<< ",\"vector_payload_bytes\":" << report.vector_payload_bytes << ",\"samples\":[";
		for (size_t i = 0; i < report.samples.size(); ++i)
		{
			const auto& sample	= report.samples[i];
			const auto& metrics = sample.metrics;
			out << (i ? "," : "") << "{\"step\":" << i + 1
				<< ",\"included_in_summary\":" << (i >= first ? "true" : "false") << ",\"hpsi_norm\":";
			number(sample.output_norm);
			out << ",\"wall_seconds\":";
			number(metrics.wall_s);
			out << ",\"cpu_seconds\":";
			number(metrics.cpu_s);
			out << ",\"user_seconds\":";
			number(metrics.user_s);
			out << ",\"system_seconds\":";
			number(metrics.system_s);
			out << ",\"rss_before_bytes\":" << metrics.rss_before_bytes << ",\"rss_bytes\":" << metrics.rss_bytes
				<< ",\"peak_rss_bytes\":" << metrics.peak_rss_bytes << '}';
		}
		out << "],\"summary\":{\"sample_count\":" << report.samples.size() - first
			<< ",\"first_sample_excluded\":" << (first ? "true" : "false") << ",\"wall_seconds\":{\"mean\":";
		number(report.mean_wall_s);
		out << ",\"stddev\":";
		number(report.stddev_wall_s);
		out << ",\"min\":";
		number(report.min_wall_s);
		out << ",\"max\":";
		number(report.max_wall_s);
		out << ",\"total\":";
		number(report.total_wall_s);
		out << "},\"cpu_seconds\":{\"mean\":";
		number(report.mean_cpu_s);
		out << ",\"total\":";
		number(report.total_cpu_s);
		out << '}';
		out << ",\"rss_bytes\":{\"mean\":";
		number(report.mean_rss_bytes);
		out << ",\"max\":" << report.max_rss_bytes << ",\"peak\":" << report.peak_rss_bytes << "},\"final_norm\":";
		number(report.final_norm);
		out << "}}\n";
		out.flush();
		require(out.good(), "cannot write hvec report: " + path);
	}
}

namespace hvec_benchmark
{
	inline double norm(const BlockVector<double>& v)
	{
		double s = 0;
		for (const auto& block : v.blocks)
			for (double x : block)
				s += x * x;
		return std::sqrt(s);
	}

	inline void scale(BlockVector<double>& v, double s)
	{
		for (auto& block : v.blocks)
			for (auto& x : block)
				x *= s;
	}

	// 与 v1.12.1 的 randomize 相同的随机序列 (显式转换, 跨标准库固定).
	inline void randomize(BlockVector<double>& v, uint64_t seed)
	{
		std::mt19937_64 rng(seed);
		auto uniform = [&]() { return double(rng() >> 11) * 0x1.0p-52 - 1.; };
		for (auto& block : v.blocks)
			for (auto& x : block)
				x = uniform();
		scale(v, 1 / norm(v));
	}

	template <class Backend>
	auto initial_state(const Backend& kernel, uint64_t seed)
	{
		if constexpr (requires { kernel.initial_state(seed); })
			return kernel.initial_state(seed);
		else
		{
			BlockVector<double> v(kernel.space());
			randomize(v, seed);
			return v;
		}
	}

	template <class Backend>
	auto empty_state(const Backend& kernel)
	{
		if constexpr (requires { kernel.empty_state(); })
			return kernel.empty_state();
		else
			return BlockVector<double>(kernel.space());
	}

	template <class Backend, class Vector>
	double state_norm(const Backend& kernel, const Vector& v)
	{
		if constexpr (requires { kernel.norm(v); })
			return kernel.norm(v);
		else
			return norm(v);
	}

	template <class Backend, class Vector>
	void state_scale(const Backend& kernel, Vector& v, double value)
	{
		if constexpr (requires { kernel.scale(v, value); })
			kernel.scale(v, value);
		else
			scale(v, value);
	}

	template <class Backend>
	HvecReport run(const Backend& kernel, const BenchmarkOptions& options, std::ostream& out)
	{
		options.validate();
		if constexpr (requires { kernel.prepare(options.memory_budget_bytes); })
			kernel.prepare(options.memory_budget_bytes);
		HvecReport report;
		report.options = options;
		if constexpr (requires { kernel.state_generator(); })
			report.state_generator = kernel.state_generator();
		report.runtime_payload_bytes = kernel.payload_bytes();
		if constexpr (requires { kernel.vector_payload_bytes(); })
			report.vector_payload_bytes = kernel.vector_payload_bytes();
		else
			report.vector_payload_bytes = uint64_t(kernel.dim()) * sizeof(double) * 2;
		require(report.runtime_payload_bytes <= options.memory_budget_bytes
					&& report.vector_payload_bytes <= options.memory_budget_bytes - report.runtime_payload_bytes,
				"benchmark runtime and two vectors exceed memory_budget_bytes");
		report.samples.reserve(options.iterations);

		auto v		 = initial_state(kernel, options.seed);
		auto w		 = empty_state(kernel);
		auto advance = [&](double length)
		{
			if (length > 0)
				state_scale(kernel, w, 1 / length);
			std::swap(v, w);
		};
		for (int i = 0; i < options.warmup; ++i)
		{
			kernel.apply(v, w);
			advance(state_norm(kernel, w));
		}
		out << "Hvec benchmark seed=" << options.seed << " iterations=" << options.iterations
			<< " warmup=" << options.warmup << " vector_payload_bytes=" << report.vector_payload_bytes << std::endl;
		TextTable progress(out,
						   "Hvec iterations",
						   { { "Step", 4 },
							 { "Hpsi norm", 14 },
							 { "Wall (s)", 10 },
							 { "CPU (s)", 10 },
							 { "RSS (MiB)", 12 },
							 { "Peak (MiB)", 12 } });
		for (int i = 0; i < options.iterations; ++i)
		{
			StepTimer timer;
			kernel.apply(v, w);
			auto metrics  = timer.finish();
			double length = state_norm(kernel, w);
			report.samples.push_back({ metrics, length });
			advance(length);
			progress.row({ std::to_string(i + 1),
						   fixed_text(length),
						   fixed_text(metrics.wall_s),
						   fixed_text(metrics.cpu_s),
						   fixed_text(mib(metrics.rss_bytes)),
						   fixed_text(mib(metrics.peak_rss_bytes)) });
		}
		// 没有显式预热时, 第一步只打印不参与统计 (首次缺页/建索引/建线程池).
		const size_t first = (options.warmup == 0 && report.samples.size() > 1) ? 1 : 0;
		const size_t count = report.samples.size() - first;
		report.min_wall_s  = std::numeric_limits<double>::infinity();
		for (size_t i = 0; i < report.samples.size(); ++i)
		{
			const auto& m		  = report.samples[i].metrics;
			report.peak_rss_bytes = std::max(report.peak_rss_bytes, m.peak_rss_bytes);
			if (i < first)
				continue;
			report.total_wall_s += m.wall_s;
			report.total_cpu_s += m.cpu_s;
			report.mean_rss_bytes += double(m.rss_bytes) / double(count);
			report.min_wall_s	 = std::min(report.min_wall_s, m.wall_s);
			report.max_wall_s	 = std::max(report.max_wall_s, m.wall_s);
			report.max_rss_bytes = std::max(report.max_rss_bytes, m.rss_bytes);
		}
		report.mean_wall_s = report.total_wall_s / double(count);
		report.mean_cpu_s  = report.total_cpu_s / double(count);
		for (size_t i = first; i < report.samples.size(); ++i)
			report.stddev_wall_s += square(report.samples[i].metrics.wall_s - report.mean_wall_s) / double(count);
		report.stddev_wall_s = std::sqrt(report.stddev_wall_s);
		report.final_norm	 = state_norm(kernel, v);
		if constexpr (requires { kernel.contraction_info(); })
		{
			const auto info				 = kernel.contraction_info();
			report.contraction_requested = info.requested;
			report.contraction_effective = info.effective;
			report.contraction_fallback	 = info.fallback_reason;
			report.alpha_panels			 = info.counts.at("last_alpha_panel_applications");
			report.beta_panels			 = info.counts.at("last_beta_panel_applications");
			report.alpha_blas			 = info.counts.at("last_alpha_blas_calls");
			report.beta_blas			 = info.counts.at("last_beta_blas_calls");
			report.alpha_sparse			 = info.counts.at("last_alpha_sparse_calls");
			out << "\nCPU contraction: requested=" << info.requested << " effective=" << info.effective;
			if (!info.fallback_reason.empty())
				out << " fallback=" << info.fallback_reason;
			out << std::endl;
		}
		if (first != 0)
			out << "\nFirst sample is excluded from the summary (warmup=0).";
		TextTable details(out,
						  "Hvec resource details",
						  { { "Step", 4 }, { "User (s)", 10 }, { "System (s)", 10 }, { "RSS before (MiB)", 16 } });
		for (size_t i = 0; i < report.samples.size(); ++i)
		{
			const auto& m = report.samples[i].metrics;
			details.row({ std::to_string(i + 1),
						  fixed_text(m.user_s),
						  fixed_text(m.system_s),
						  fixed_text(mib(m.rss_before_bytes)) });
		}
		TextTable summary(
			out,
			"Hvec summary (samples=" + std::to_string(count) + ")",
			{ { "Metric", 10 }, { "Mean", 12 }, { "Stddev", 12 }, { "Min", 12 }, { "Max", 12 }, { "Total", 12 } });
		summary.row({ "Wall (s)",
					  fixed_text(report.mean_wall_s),
					  fixed_text(report.stddev_wall_s),
					  fixed_text(report.min_wall_s),
					  fixed_text(report.max_wall_s),
					  fixed_text(report.total_wall_s) });
		summary.row({ "CPU (s)", fixed_text(report.mean_cpu_s), "-", "-", "-", fixed_text(report.total_cpu_s) });
		summary.row({ "RSS (MiB)",
					  fixed_text(report.mean_rss_bytes / (1024. * 1024.)),
					  "-",
					  "-",
					  fixed_text(mib(report.max_rss_bytes)),
					  "-" });
		out << "\nPeak RSS (MiB): " << fixed_text(mib(report.peak_rss_bytes))
			<< "\nFinal norm: " << fixed_text(report.final_norm) << std::endl;
		return report;
	}

	// Backends provide cache loading and a kernel with space, dim, payload_bytes and apply.
	template <class Loader, class Factory>
	int run_cli(int argc, char** argv, const char* backend, const char* executable, Loader load, Factory make_kernel)
	{
		pin_openblas_single_thread();
		try
		{
			if (argc != 2)
				throw std::runtime_error(std::string("usage: ") + executable + " hvec.toml");
			Settings c(argv[1]);
			const auto mode				= c.string("run.mode", "hvec_benchmark");
			const auto selected_backend = c.string("run.backend", "svd1");
			if (mode != "hvec_benchmark")
				throw std::runtime_error("unsupported run.mode: " + mode);
			if (selected_backend != backend)
				throw std::runtime_error("unsupported run.backend: " + selected_backend);
			require(c.string("run.device", "cpu") == "cpu", "run.device differs from the selected executable");
			auto ham = load(c.path("input.ham"));
			require(c.string("run.mapping", ham.space.qubits.name()) == ham.space.qubits.name(),
					"Hamiltonian cache mapping differs from run.mapping");
			const auto contraction = c.string("run.contraction", "gather");
			require(contraction == "gather", "Table S3 requires the CPU gather contraction");
			auto kernel = make_kernel(ham, contraction);
			BenchmarkOptions options;
			options.seed				= uint64_t(c.integer("benchmark.seed", 1));
			options.iterations			= int(c.integer("benchmark.iterations", 10));
			options.warmup				= int(c.integer("benchmark.warmup", 0));
			options.memory_budget_bytes = uint64_t(c.integer("benchmark.memory_budget_bytes", int64_t(2) << 30));
			const auto report			= run(kernel, options, std::cout);
			if (c.at("output.result"))
				write_report(c.path("output.result"), report, kernel.dim(), ham.space.qubits.name());
			return 0;
		}
		catch (const std::exception& error)
		{
			std::fprintf(stderr, "%s: %s\n", executable, error.what());
			return 1;
		}
	}
}
