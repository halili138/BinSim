#pragma once
#include "hardware.hpp"
#include "bshu/base.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstddef>
#include <fstream>
#include <map>
#include <omp.h>
#include <sched.h>
#include <set>
#include <string>
#include <string_view>
#include <unistd.h>
#include <utility>
#include <vector>

namespace svd2::windowed
{
	struct ThreadGroups
	{
		struct Worker
		{
			size_t group, rank, ordered_rank;
		};

		struct Group
		{
			size_t socket, workers;
		};

		struct Socket
		{
			size_t first_group, groups;
		};

		struct Binding
		{
			int place = -1;
			std::vector<int> cpus;

			bool matches() const
			{
				return place >= 0 && omp_get_place_num() == place
					&& std::ranges::find(cpus, sched_getcpu()) != cpus.end();
			}
		};

		struct Location
		{
			int socket, core;
			std::vector<int> l3;
		};

		std::vector<Worker> workers;
		std::vector<Group> groups;
		std::vector<Socket> sockets;
		std::vector<Binding> bindings;

	  private:
		using Ccds = std::map<int, std::map<int, std::vector<int>>>;

		static ThreadGroups index_workers(size_t count, const Ccds& ccds)
		{
			ThreadGroups result;
			result.workers.resize(count);
			size_t ordered_rank = 0;
			for (const auto& [socket, caches] : ccds)
			{
				const auto socket_index = result.sockets.size();
				result.sockets.push_back({ result.groups.size(), caches.size() });
				for (const auto& [cache, threads] : caches)
				{
					const auto group = result.groups.size();
					result.groups.push_back({ socket_index, threads.size() });
					for (size_t rank = 0; rank < threads.size(); ++rank)
						result.workers[threads[rank]] = { group, rank, ordered_rank++ };
				}
			}
			return result;
		}

		static std::string attribute(const std::string& path)
		{
			std::ifstream file(path);
			std::string value;
			if (!std::getline(file, value) || value.empty() || file.peek() != std::char_traits<char>::eof()
				|| file.bad())
				throw std::runtime_error("Invalid DGEMM CPU topology attribute " + path);
			return value;
		}

		static int topology_id(const std::string& path)
		{
			const auto text = attribute(path);
			int id;
			const auto end	  = text.data() + text.size();
			const auto parsed = std::from_chars(text.data(), end, id);
			if (parsed.ec != std::errc{} || parsed.ptr != end || text.front() == '-')
				throw std::runtime_error("Invalid DGEMM CPU topology ID " + path);
			return id;
		}

		static Location locate(int cpu)
		{
			const auto base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
			require(topology_id(base + "/cache/index3/level") == 3, "DGEMM requires an L3 at cache/index3");
			return { topology_id(base + "/topology/physical_package_id"),
					 topology_id(base + "/topology/core_id"),
					 parse_cpu_list(attribute(base + "/cache/index3/shared_cpu_list"), cpu) };
		}

	  public:
		// Linux shared_cpu_list is a sorted list of disjoint decimal ranges.
		static std::vector<int> parse_cpu_list(std::string_view list, int cpu)
		{
			constexpr auto error  = "Invalid DGEMM L3 CPU list";
			const auto configured = sysconf(_SC_NPROCESSORS_CONF);
			if (list.empty())
				throw std::runtime_error(error);
			const char* pos = list.data();
			const char* end = pos + list.size();
			const auto next = [&]()
			{
				if (pos == end || *pos == '-')
					throw std::runtime_error(error);
				int id;
				const auto parsed = std::from_chars(pos, end, id);
				if (parsed.ec != std::errc{})
					throw std::runtime_error(error);
				pos = parsed.ptr;
				return id;
			};
			std::vector<int> cpus;
			for (;;)
			{
				const int first = next();
				int last		= first;
				if (pos != end && *pos == '-')
				{
					++pos;
					last = next();
				}
				const int64_t count = int64_t(last) - first + 1;
				if (count <= 0 || count + int64_t(cpus.size()) > configured || (!cpus.empty() && first <= cpus.back()))
					throw std::runtime_error(error);
				for (int64_t id = first; id <= last; ++id)
					cpus.push_back(int(id));
				if (pos == end)
					break;
				if (*pos++ != ',')
					throw std::runtime_error(error);
			}
			if (!std::ranges::binary_search(cpus, cpu))
				throw std::runtime_error(error);
			return cpus;
		}

		template <class Locate>
		static ThreadGroups group_bound(std::vector<Binding> bindings, const Locate& lookup)
		{
			Ccds ccds;
			std::set<int> places, cpus, siblings;
			std::set<std::pair<int, int>> cores;
			std::map<int, std::pair<int, std::vector<int>>> domains;
			for (size_t tid = 0; tid < bindings.size(); ++tid)
			{
				const auto& binding = bindings[tid];
				require(binding.place >= 0 && !binding.cpus.empty(), "DGEMM requires bound OpenMP places");
				require(places.insert(binding.place).second, "DGEMM OpenMP places overlap");
				int socket = -1, core = -1, ccd = -1;
				for (int cpu : binding.cpus)
				{
					require(cpu >= 0 && cpus.insert(cpu).second, "DGEMM OpenMP places overlap");
					const auto where = lookup(cpu);
					require(where.socket >= 0 && where.core >= 0, "Invalid DGEMM physical core");
					require(std::ranges::is_sorted(where.l3) && std::ranges::binary_search(where.l3, cpu),
							"Invalid DGEMM L3 CPU list");
					// Each L3 has one consistent membership list, disjoint from all other L3s.
					const auto id			  = where.l3.front();
					const auto [it, inserted] = domains.try_emplace(id, where.socket, where.l3);
					if (inserted)
						for (int sibling : where.l3)
							require(sibling >= 0 && siblings.insert(sibling).second,
									"Invalid or overlapping DGEMM L3 domains");
					const auto& known = it->second;
					require(known.first == where.socket && known.second == where.l3, "Inconsistent DGEMM L3 topology");
					if (core < 0)
					{
						socket = where.socket;
						core   = where.core;
						ccd	   = id;
						require(cores.emplace(socket, core).second, "DGEMM workers share a physical core");
					}
					require(socket == where.socket && core == where.core, "DGEMM place spans multiple physical cores");
					require(ccd == id, "DGEMM place spans multiple L3 domains");
				}
				auto& members = ccds[socket][ccd];
				members.push_back(int(tid));
				require(members.size() <= dgemm_profile.cores_per_ccd,
						"DGEMM CCD worker count exceeds the configured topology");
			}
			require(!ccds.empty() && ccds.size() <= 2, "DGEMM requires one or two sockets");
			if constexpr (dgemm_profile.cores_per_socket != 0)
				for (const auto& [socket, caches] : ccds)
					require(caches.size() <= dgemm_profile.cores_per_socket / dgemm_profile.cores_per_ccd,
							"DGEMM L3 domain count exceeds the configured topology");
			auto result		= index_workers(bindings.size(), ccds);
			result.bindings = std::move(bindings);
			return result;
		}

		static ThreadGroups require_bound(int count)
		{
			const auto places = omp_get_num_places();
			require(count > 0
						&& (!dgemm_profile.cores_per_socket || size_t(count) <= 2 * dgemm_profile.cores_per_socket),
					"DGEMM thread count exceeds the configured topology");
			require(omp_get_proc_bind() != omp_proc_bind_false && places >= count,
					"DGEMM requires distinct bound OpenMP places for all workers");
			// Check the Linux affinity of each worker against its complete OpenMP place once at setup.
			const long configured = sysconf(_SC_NPROCESSORS_CONF);
			require(configured > 0, "DGEMM cannot determine the configured CPU count");
			const size_t stride = 1 + (configured - 1) / CPU_SETSIZE;
			const size_t bytes	= stride * sizeof(cpu_set_t);
			std::vector<cpu_set_t> masks(product(stride, size_t(count)));
			std::vector<Binding> bindings(count);
			int actual = 0;
#pragma omp parallel num_threads(count)
			{
				const int tid = omp_get_thread_num();
				if (tid == 0)
					actual = omp_get_num_threads();
				auto* mask	  = masks.data() + stride * tid;
				const int cpu = sched_getcpu();
				if (sched_getaffinity(0, bytes, mask) == 0 && cpu >= 0 && CPU_ISSET_S(cpu, bytes, mask))
					bindings[tid].place = omp_get_place_num();
			}
			require(actual == count, "DGEMM could not create the requested OpenMP team size");
			for (int tid = 0; tid < count; ++tid)
			{
				auto& [place, cpus] = bindings[tid];
				require(place >= 0 && place < places, "DGEMM cannot verify the OpenMP worker binding");
				const int n		 = omp_get_place_num_procs(place);
				const auto* mask = masks.data() + stride * tid;
				require(n > 0 && CPU_COUNT_S(bytes, mask) == n, "DGEMM affinity differs from the OpenMP place");
				cpus.resize(n);
				omp_get_place_proc_ids(place, cpus.data());
				for (int cpu : cpus)
					require(cpu >= 0 && CPU_ISSET_S(cpu, bytes, mask), "DGEMM affinity differs from the OpenMP place");
			}
			return group_bound(std::move(bindings), locate);
		}

		// Every worker must agree before any output, progress counter or local barrier is touched.
		template <class Work>
		void run_team(const Work& work) const
		{
			if (workers.empty() || bindings.size() != workers.size())
				throw std::runtime_error("DGEMM requires a binding for every worker");
			const int count = int(workers.size());
			std::atomic<bool> mismatch{ false };
			int actual = 0;
#pragma omp parallel num_threads(count)
			{
				const size_t tid = omp_get_thread_num();
				if (tid == 0)
					actual = omp_get_num_threads();
				if (omp_get_num_threads() == count)
				{
					if (!bindings[tid].matches())
						mismatch.store(true, std::memory_order_relaxed);
#pragma omp barrier
					if (!mismatch.load(std::memory_order_relaxed))
						work(tid);
				}
			}
			if (actual != count)
				throw std::runtime_error("DGEMM OpenMP team size differs from the prepared plan");
			if (mismatch.load(std::memory_order_relaxed))
				throw std::runtime_error("DGEMM OpenMP binding differs from the prepared plan");
		}
	};
}
