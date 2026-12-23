#include "builder.hpp"
#include <ranges>
#include <tuple>

namespace svd2::windowed::precompute
{
	// Keep targets connected through shared input rows close to each other.
	// The inverse adjacency is needed only during scheduling.
	static std::vector<uint32_t> order_rows(const AlphaRoute& a,
											size_t sources,
											NumaRowRange part,
											const AlphaRoute* extra = nullptr,
											size_t other_sources	= 0)
	{
		// Fused routes have disjoint source spaces but the same target rows.
		const auto depth = [&](uint32_t row) -> size_t
		{
			const size_t primary = a.offsets[row + 1] - a.offsets[row];
			return extra ? primary + (extra->offsets[row + 1] - extra->offsets[row]) : primary;
		};
		const auto visit = [&](uint32_t row, const auto& fn)
		{
			for (size_t p = a.offsets[row]; p < a.offsets[row + 1]; ++p)
				fn(a.edges[p].source);
			if (extra)
				for (size_t p = extra->offsets[row]; p < extra->offsets[row + 1]; ++p)
					fn(sources + extra->edges[p].source);
		};
		std::vector<std::vector<uint32_t>> readers(sources + other_sources);
		std::vector<uint32_t> rows, parent(part.end), active(readers.size());
		std::vector<size_t> missing(part.end);
		const auto root = [&](uint32_t row)
		{
			while (row != parent[row])
			{
				parent[row] = parent[parent[row]];
				row			= parent[row];
			}
			return row;
		};
		for (size_t r = part.first; r < part.end; ++r)
		{
			if (!depth(r))
				continue;
			rows.push_back(r);
			parent[r]  = r;
			missing[r] = depth(r);
			visit(r,
				  [&](size_t source)
				  {
					  auto& list = readers[source];
					  if (!list.empty())
						  parent[root(r)] = root(list.front());
					  list.push_back(r);
				  });
		}
		for (auto r : rows)
			parent[r] = root(r);
		std::ranges::sort(rows, {}, [&](uint32_t r) { return std::tuple{ parent[r], depth(r), r }; });
		const auto update = [&](uint32_t row, bool enter)
		{
			visit(row,
				  [&](size_t source)
				  {
					  auto& n = active[source];
					  if (enter ? n++ == 0 : --n == 0)
						  for (auto r : readers[source])
							  enter ? --missing[r] : ++missing[r];
				  });
		};
		constexpr size_t history = 64, lookahead = 4096;
		for (size_t i = 0; i < rows.size(); ++i)
		{
			if (i >= history)
				update(rows[i - history], false);
			const auto k	 = depth(rows[i - i % 8]);
			const auto score = [&](uint32_t row)
			{
				const auto d = depth(row);
				return missing[row] + (i % 8 ? 6 * (std::max(k, d) - std::min(k, d)) : 0);
			};
			size_t best = i, cost = score(rows[i]);
			for (size_t j = i + 1;
				 j < std::min(i + lookahead, rows.size()) && cost && parent[rows[j]] == parent[rows[i]];
				 ++j)
				if (const auto x = score(rows[j]); x < cost)
				{
					best = j;
					cost = x;
				}
			std::swap(rows[i], rows[best]);
			update(rows[i], true);
		}
		return rows;
	}

	const PureNuma& Builder::pure_numa(const ThreadGroups& placement)
	{
		if (tables.pure_numa)
			return *tables.pure_numa;
		auto result	  = std::make_unique<PureNuma>();
		auto& ranks	  = result->ranks;
		auto& sockets = result->sockets;
		ranks.resize(placement.workers.size());
		sockets.resize(placement.sockets.size());
		for (size_t tid = 0; tid < ranks.size(); ++tid)
		{
			const auto socket = placement.groups[placement.workers[tid].group].socket;
			ranks[tid]		  = { socket, sockets[socket].workers++ };
		}
		// Round the cumulative window count so the same socket does not
		// always receive the final partial window of every block.
		constexpr size_t step = quartet_columns;
		size_t prefix		  = 0;
		for (const auto& b : space.blocks)
		{
			const size_t windows = (b.na + step - 1) / step;
			const auto quota	 = [&](size_t used)
			{
				const auto share = [&](size_t n) { return (n * used + ranks.size() / 2) / ranks.size(); };
				return std::min(b.na, (share(prefix + windows) - share(prefix)) * step);
			};
			size_t previous = 0;
			for (auto& socket : sockets)
			{
				socket.rows.push_back({ quota(previous), quota(previous + socket.workers) });
				previous += socket.workers;
			}
			prefix += windows;
		}
		return publish(Entry::pure_numa, tables.pure_numa, std::move(result));
	}

	const SocketReplica& Builder::socket_replica(const ThreadGroups& placement)
	{
		if (tables.socket_replica)
			return *tables.socket_replica;
		const auto& numa   = pure_numa(placement);
		const auto& panels = x4_panels().panels;
		const auto& beta   = mixed_lane_beta();
		const auto& alpha  = mixed_alpha_routes();
		auto result		   = std::make_unique<SocketReplica>();
		result->x4.panels.resize(panels.size());
		// Preserve first touch on the second socket. Its workers copy disjoint X4 panels.
		std::exception_ptr failure;
		placement.run_team(
			[&](size_t tid)
			{
				const auto owner = numa.rank(tid);
				if (owner.socket != 1)
					return;
				try
				{
					if (!owner.local)
					{
						result->beta  = beta;
						result->alpha = alpha;
					}
					for (size_t i = owner.local; i < panels.size(); i += numa.socket(1).workers)
						result->x4.panels[i] = panels[i];
				}
				catch (...)
				{
#pragma omp critical(dgemm_replica_failure)
					failure = std::current_exception();
				}
			});
		if (failure)
			std::rethrow_exception(failure);
		return publish(Entry::socket_replica, tables.socket_replica, std::move(result));
	}

	const MixedLaneJobs& Builder::mixed_lane_jobs(const ThreadGroups& placement)
	{
		if (tables.mixed_lane_jobs)
			return *tables.mixed_lane_jobs;
		const auto& numa	 = pure_numa(placement);
		const auto* alpha	 = &mixed_alpha_routes();
		const auto* beta	 = &mixed_lane_beta();
		auto result			 = std::make_unique<MixedLaneJobs>();
		auto& queues		 = result->queues;
		auto& visit			 = result->visit;
		const size_t sockets = numa.socket_count();
		const size_t routes	 = beta->routes.size();
		queues.assign(placement.groups.size(), {});
		visit.assign(workers, {});
		std::vector<size_t> partner(routes, SIZE_MAX), ids;
		constexpr size_t max_channels = 8;
		std::vector<size_t> last_sparse(product(space.blocks.size(), max_channels + 1), SIZE_MAX);
		for (size_t i = 0; i < routes; ++i)
		{
			const auto& r	   = beta->routes[i];
			const auto& layout = beta->layouts[r.layout];

			// A sparse route spends a large share of its time streaming
			// the output. Pair two such routes with the same scratch width.
			if (layout.channels <= max_channels)
			{
				auto& other = last_sparse[r.target * (max_channels + 1) + layout.channels];
				if (other != SIZE_MAX && beta->layouts[beta->routes[other].layout].target_width == layout.target_width)
				{
					partner[other] = i;
					other		   = SIZE_MAX;
					continue;
				}
				other = i;
			}
			ids.push_back(i);
		}
		// Keep a stable global route order for the writer chains.
		std::ranges::sort(ids,
						  {},
						  [&](size_t i)
						  {
							  const auto& r = beta->routes[i];
							  return std::pair{ r.source, r.target };
						  });
		std::vector<std::vector<uint32_t>> order(sockets * ids.size());
		precompute::parallel_for(order.size(),
								 workers,
								 [&](size_t i)
								 {
									 const auto id	   = ids[i % ids.size()];
									 const auto& route = beta->routes[id];
									 const auto part   = numa.socket(i / ids.size()).rows[route.target];
									 const auto& a	   = alpha->at(route.pair);
									 const auto* other = partner[id] == SIZE_MAX ? nullptr : &beta->routes[partner[id]];
									 order[i]		   = order_rows(a,
															space.blocks[route.source].na,
															part,
															other ? &alpha->at(other->pair) : nullptr,
															other ? space.blocks[other->source].na : 0);
								 });

		struct Task
		{
			size_t route;
			std::span<const uint32_t> rows;
			double cost;
		};

		std::vector<std::vector<size_t>> last;
		for (const auto& block : space.blocks)
			last.emplace_back(block.na, SIZE_MAX);

		uint64_t fmas = 0;
		for (size_t s = 0; s < sockets; ++s)
		{
			size_t threads = 0;
			for (int t = 0; t < workers; ++t)
			{
				const size_t c = placement.workers[t].group;
				if (sockets > 1 && placement.groups[c].socket != s)
					continue;

				// Drain this CCD first, then help the remaining CCDs on this socket.
				for (size_t i = 0; i < queues.size(); ++i)
				{
					size_t q = (c + i) % queues.size();
					if (sockets == 1 || placement.groups[q].socket == s)
						visit[t].push_back(q);
				}
				++threads;
			}
			// All routes from one source write distinct blocks. Distribute
			// contiguous stretches among CCDs, then balance within each CCD.
			for (size_t begin = 0; begin < ids.size();)
			{
				const auto source = beta->routes[ids[begin]].source;
				std::vector<Task> tasks;
				double total = 0.;
				while (begin < ids.size() && beta->routes[ids[begin]].source == source)
				{
					const auto id	  = ids[begin];
					const auto& route = beta->routes[id];
					auto rows		  = std::span<const uint32_t>(order[s * ids.size() + begin]);
					++begin;
					while (!rows.empty())
					{
						const auto picks = rows.first(std::min(size_t(8), rows.size()));
						const auto depth = [&](const AlphaRoute& path)
						{
							return std::ranges::max(
								picks
								| std::views::transform([&](auto r) { return path.offsets[r + 1] - path.offsets[r]; }));
						};
						// The batch touches its output once, including a fused pair.
						// Estimate the slower of arithmetic and streaming, using
						// one memory weight for the entire machine.
						uint64_t traffic	= 2 * picks.size() * beta->layouts[route.layout].target_width;
						const auto products = [&](const MixedLaneBeta::Route& path)
						{
							const auto k = depth(alpha->at(path.pair));
							traffic += k * space.blocks[path.source].nb;
							return uint64_t(k) * beta->layouts[path.layout].lane_edges.size();
						};
						auto work = products(route);
						if (partner[id] != SIZE_MAX)
							work += products(beta->routes[partner[id]]);
						fmas += work;
						constexpr uint64_t memory_weight = 5;
						const double cost				 = std::max(work, memory_weight * traffic);
						total += cost;
						tasks.push_back({ id, picks, cost });
						rows = rows.subspan(picks.size());
					}
				}
				// Each queue follows source order. No batch waits for
				// another batch from the same or a later source.
				size_t assigned = 0, next = 0;
				double used = 0.;
				for (size_t c = 0; c < queues.size(); ++c)
				{
					const auto& team = placement.groups[c];
					if (team.socket != s)
						continue;
					assigned += team.workers;
					const double end = total * assigned / threads;
					size_t last_task = next;
					while (last_task < tasks.size()
						   && (assigned == threads || used + tasks[last_task].cost * .5 <= end))
						used += tasks[last_task++].cost;

					while (next < last_task)
					{
						const auto& task = tasks[next++];
						auto& job		 = queues[c].emplace_back();
						job.index		 = result->count++;
						job.route		 = task.route;
						job.pair		 = partner[task.route];
						job.count		 = task.rows.size();
						std::ranges::copy(task.rows, job.rows.begin());
						auto& writers = last[beta->routes[task.route].target];
						for (auto r : task.rows)
						{
							auto& prev = writers[r];
							if (prev != SIZE_MAX
								&& std::find(job.previous.begin(), job.previous.begin() + job.dependencies, prev)
									   == job.previous.begin() + job.dependencies)
								job.previous[job.dependencies++] = prev;
							prev = job.index;
						}
					}
				}
			}
		}
		result->vector_fmas = fmas;
		return publish(Entry::mixed_lane_jobs, tables.mixed_lane_jobs, std::move(result));
	}
}
