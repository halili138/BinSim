#include "profiled.hpp"
#include "execution.hpp"
#include "../precompute/builder.hpp"
#include "bshu/blas_threads.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <omp.h>
#include <optional>
#include <sched.h>
#include <span>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <vector>

namespace svd2::windowed
{
	namespace
	{
		struct NumaCounters
		{
			uint64_t pte_updates, hint_faults, pages_migrated;
		};

		std::optional<NumaCounters> read_numa_counters()
		{
			std::ifstream vmstat("/proc/vmstat");
			std::optional<uint64_t> pte_updates, hint_faults, pages_migrated;
			std::string name;
			uint64_t value;
			while (vmstat >> name >> value)
			{
				if (name == "numa_pte_updates")
					pte_updates = value;
				else if (name == "numa_hint_faults")
					hint_faults = value;
				else if (name == "numa_pages_migrated")
					pages_migrated = value;
				if (pte_updates && hint_faults && pages_migrated)
					return NumaCounters{ *pte_updates, *hint_faults, *pages_migrated };
			}
			return std::nullopt;
		}

		int numa_scan_delay_ms()
		{
			int balancing = 0, delay_ms = 0;
			std::ifstream("/proc/sys/kernel/numa_balancing") >> balancing;
			if (balancing & 1)
				std::ifstream("/proc/sys/kernel/numa_balancing_scan_delay_ms") >> delay_ms;
			return std::max(0, delay_ms);
		}

		using binsim::ProfileFields;

		ProfileFields precomputed(const WindowedHv& hv)
		{
			const auto& usage = hv.precomputed_usage();
			ProfileFields tables;
			tables.reserve(usage.size());
			for (size_t i = 0; i < usage.size(); ++i)
				tables.emplace_back(precompute::entry_names[i],
									ProfileFields{ { "builds", usage[i].builds }, { "bytes", usage[i].bytes } });
			return tables;
		}

		struct ProfiledDgemm final : binsim::ProfiledOperator
		{
			DgemmExecution execution;
			bool spin_times, track_numa;
			std::optional<NumaCounters> before_counters;
			rusage initial_usage{};
			HvTimes timing;

			ProfiledDgemm(const ::Space& ci, const svd2::Compiled<double>& op)
				: binsim::ProfiledOperator(ci.dim),
				  execution(ci, op)
			{
				const char* profile = std::getenv("BINSIM_DGEMM_PROFILE");
				spin_times			= profile && std::string_view(profile) == "1";
				track_numa			= execution.hv.pure_numa_sockets() > 1;
			}

			binsim::VectorStorage allocate_vector() const override
			{
				const auto n = execution.local_size();
				if (track_numa)
				{
					auto pages = allocate_pages(n);
					std::span<double> values(pages.get(), n);
					execution.hv.first_touch_wavefunction(values);
					return { values, std::move(pages) };
				}
				AlignedVector<double> data(n);
				return { data, std::move(data) };
			}

			ProfileFields describe() const override
			{
				const auto& hv	  = execution.hv;
				const int workers = hv.worker_count();
				std::vector<int> cores(workers, -1);
#pragma omp parallel num_threads(workers)
				cores[omp_get_thread_num()] = sched_getcpu();
				const auto m				= hv.mixed_statistics();
				const auto x4				= hv.x4_statistics();
				ProfileFields fields;
				fields.emplace_back("worker_cpus", std::move(cores));
				fields.emplace_back("blas_threads", openblas_get_num_threads());
				fields.emplace_back("workspace_bytes", hv.workspace_bytes());
				fields.emplace_back("workspace_policy", std::string_view("socket-local-reuse"));
				fields.emplace_back("mixed_workspace_bytes", m.workspace_elements * sizeof(double));
				fields.emplace_back("pure_workspace_bytes", hv.pure_workspace_elements() * sizeof(double));
				fields.emplace_back("diagonal_factor_bytes", hv.diagonal_factor_bytes());
				fields.emplace_back("pure_numa_sockets", hv.pure_numa_sockets());
				fields.emplace_back("numa_scan_delay_ms", track_numa ? numa_scan_delay_ms() : 0);
				fields.emplace_back("hardware_profile",
									ProfileFields{ { "cores_per_ccd", dgemm_profile.cores_per_ccd },
												   { "cores_per_socket", dgemm_profile.cores_per_socket } });
				fields.emplace_back("pure_numa_groups", hv.pure_numa_groups());
				fields.emplace_back("pure_window_columns", quartet_columns);
				fields.emplace_back("x4_source_index_bits", std::numeric_limits<PureX4SourceIndex>::digits);
				fields.emplace_back("x4_quartets", x4.use_quartets);
				fields.emplace_back("x4_source_values", x4.source_values);
				fields.emplace_back("shared_x4_index_bytes", x4.shared_index_bytes);
				fields.emplace_back("x4_index_bytes", x4.index_bytes);
				fields.emplace_back("x4_shared_blocks", x4.shared_blocks);
				fields.emplace_back("x4_split_blocks", x4.split_blocks);
				fields.emplace_back("precomputed_bytes", hv.precomputed_bytes());
				fields.emplace_back("precomputed", precomputed(hv));
				fields.emplace_back("x4_alpha_panels", x4.panel_counts[0]);
				fields.emplace_back("x4_beta_panels", x4.panel_counts[1]);
				fields.emplace_back("alpha_windows", x4.alpha_windows);
				fields.emplace_back("beta_windows", x4.beta_windows);
				fields.emplace_back("mixed_groups", m.group_count);
				fields.emplace_back("mixed_lane_vector_fmas", m.vector_fmas);
				fields.emplace_back("useful_madds", m.useful_madds);
				return fields;
			}

			void before() override
			{
				if (track_numa)
				{
					before_counters = read_numa_counters();
					require(getrusage(RUSAGE_SELF, &initial_usage) == 0, "Could not sample initial process counters");
				}
			}

			void apply(std::span<const double> input, std::span<double> output, std::any*) override
			{
				auto& hv = execution.hv;
				timing	 = spin_times ? hv.apply<true>(input, output) : hv.apply(input, output);
			}

			ProfileFields after(int, const std::any*) override
			{
				const auto& t  = timing;
				const auto& hv = execution.hv;
				const auto& x4 = hv.x4_statistics();
				require(t.seeded_elements == execution.local_size() && t.pure_madds == x4.pure_madds
							&& t.alpha_x2_terms == hv.x2_contributions()[0]
							&& t.beta_x2_terms == hv.x2_contributions()[1],
						"Incomplete windowed pure Hv");
				const auto final_counters = track_numa ? read_numa_counters() : std::nullopt;
				rusage usage{};
				if (track_numa)
					require(getrusage(RUSAGE_SELF, &usage) == 0, "Could not sample final process counters");
				ProfileFields fields;
				fields.reserve(10 + 3 * spin_times + 5 * track_numa);
				fields.emplace_back("diagonal_alpha_s", t.alpha_s);
				fields.emplace_back("beta_s", t.beta_s);
				fields.emplace_back("mixed_s", t.mixed_s);
				fields.emplace_back("mixed_worker_s", t.mixed_worker_s);
				fields.emplace_back("pure_team_size", hv.worker_count());
				fields.emplace_back("diagonal_cblas_calls", t.diagonal_calls);
				fields.emplace_back("seeded_elements", t.seeded_elements);
				fields.emplace_back("pure_csr_madds", t.pure_madds);
				fields.emplace_back("alpha_x2_contributions", t.alpha_x2_terms);
				fields.emplace_back("beta_x2_contributions", t.beta_x2_terms);
				if (spin_times)
				{
					fields.emplace_back("diagonal_worker_s", t.pure_workers.diagonal_s);
					fields.emplace_back("pure_alpha_worker_s", t.pure_workers.alpha_s);
					fields.emplace_back("pure_beta_worker_s", t.pure_workers.beta_s);
				}
				if (before_counters && final_counters)
				{
					fields.emplace_back("node_numa_pte_updates",
										final_counters->pte_updates - before_counters->pte_updates);
					fields.emplace_back("node_numa_hint_faults",
										final_counters->hint_faults - before_counters->hint_faults);
					fields.emplace_back("node_numa_pages_migrated",
										final_counters->pages_migrated - before_counters->pages_migrated);
				}
				if (track_numa)
				{
					fields.emplace_back("process_minor_faults", usage.ru_minflt - initial_usage.ru_minflt);
					fields.emplace_back("process_involuntary_switches", usage.ru_nivcsw - initial_usage.ru_nivcsw);
				}
				return fields;
			}
		};
	}

	std::unique_ptr<binsim::ProfiledOperator> make_profiled_operator(bshu::InputBuilder& input)
	{
		return std::make_unique<ProfiledDgemm>(input.basis(), precompute::Builder::factors(input));
	}
}
