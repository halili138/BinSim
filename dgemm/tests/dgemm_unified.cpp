#include "dgemm/dispatch/hvec.hpp"
#include "dgemm/precompute/builder.hpp"
#include "bshu/blas_threads.hpp"
#include <iostream>

static void reject(std::string_view reason, const auto& work)
{
	try
	{
		work();
	}
	catch (const std::runtime_error& e)
	{
		if (std::string_view(e.what()).find(reason) != std::string_view::npos)
			return;
		throw;
	}
	throw std::runtime_error("Expected DGEMM rejection for " + std::string(reason));
}

static void topology()
{
	using namespace svd2::windowed;
	const auto locate = [](int cpu)
	{
		const auto first = cpu / 8 * 8;
		std::vector<int> group;
		for (int i = first; i < first + 8; ++i)
			group.push_back(i);
		return ThreadGroups::Location{ cpu / 16, cpu % 16, std::move(group) };
	};
	reject("overlap", [&] { ThreadGroups::group_bound({ { 0, { 0 } }, { 1, { 0 } } }, locate); });
	reject("physical core", [&] { ThreadGroups::group_bound({ { 0, { 0, 1 } } }, locate); });
	reject("L3", [&] { ThreadGroups::parse_cpu_list("0-4,3", 0); });
	std::vector<ThreadGroups::Binding> places;
	for (int cpu : { 16, 0, 17, 1, 18, 2, 3, 4, 5, 6, 7 })
		places.push_back({ cpu, { cpu } });
	auto t = ThreadGroups::group_bound(places, locate);
	require(t.sockets.size() == 2 && t.groups.size() == 2, "Incorrect socket or CCD count");
	QuartetWindows windows;
	windows.prepare(t, places.size(), 512, 0, 0);
	for (size_t tid = 0; tid < places.size(); ++tid)
	{
		auto team = windows.group(tid);
		require(team.size == (places[tid].place < 16 ? 4 : 1), "Incorrect partial CCD group");
		require(team.leader + team.member == windows.index(tid), "Inconsistent window rank");
	}
	std::vector<uint64_t> zero(10);
	Space ci(10, 4, 3, 1, 0, "aabb", zero, zero, zero, zero);
	const svd2::Compiled<double> op;
	precompute::Space tables;
	precompute::Builder build(tables, ci, op, places.size());
	const auto& numa = build.pure_numa(t);
	require(&build.pure_numa(t) == &numa, "DGEMM NUMA rows were rebuilt");
	for (size_t i = 0; i < ci.blocks.size(); ++i)
	{
		auto a = numa.socket(0).rows[i], b = numa.socket(1).rows[i];
		require(!a.first && a.end == b.first && b.end == ci.blocks[i].na
					&& (a.end == b.end || a.end % quartet_columns == 0),
				"Incorrect NUMA split");
	}
}

// One adjacent hop on each axis, with at most two active alpha rows when
// na = 1. The two rectangular spaces exercise both long spectator axes.
static Matrix<double> scalar(double value)
{
	Matrix<double> m(1, 1);
	m(0, 0) = value;
	return m;
}

static void check(int norb, int na, int nb, Mask phase_a, Mask phase_b, bool subsets, bool split = false)
{
	using namespace svd2::windowed;
	std::vector<uint64_t> zero(norb);
	auto labels = zero;
	if (split)
		labels[0] = 1;
	Space ci(norb, na, nb, 1, 0, "aabb", zero, zero, labels, labels);
	svd2::Compiled<double> op;
	op.norb	 = norb;
	op.order = "aabb";
	op.alpha.push_back({ 3, 3, { 0 }, scalar(1.) });
	op.beta.push_back({ 3, 3, { 0 }, scalar(1.) });
	op.groups.push_back({ 3, 3, 0, 0, scalar(0.25) });
	auto& g = op.diagonal.emplace_back();
	g.az	= { phase_a };
	g.bz	= { phase_b };
	g.wa	= scalar(1.);
	g.wb	= scalar(0.5);
	svd2::validate(op);
	std::vector<double> x(ci.dim), expected(ci.dim), y(ci.dim);
	for (size_t i = 0; i < ci.dim; ++i)
		x[i] = (int(i % 4093) - 2046) / 2048.;
	for (const auto& block : ci.blocks)
		for (size_t i = 0; i < block.na; ++i)
			for (size_t j = 0; j < block.nb; ++j)
			{
				const auto a = ci.alpha.at(block.ai, i), b = ci.beta.at(block.bi, j);
				const auto k   = block.offset + i * block.nb + j;
				const auto odd = (popcnt(a & phase_a) + popcnt(b & phase_b)) % 2;
				expected[k]	   = (odd ? -0.5 : 0.5) * x[k];
				if (popcnt(a & 3) == 1 && popcnt(b & 3) == 1)
				{
					const auto [source, row] = ci.locate(a ^ 3, b ^ 3);
					expected[k] += 0.25 * x[ci.blocks[source].offset + row];
				}
			}
#if !defined(__AVX512F__) || !defined(__AVX512DQ__) || !defined(__FMA__)
	reject("build with AVX-512F", [&] { WindowedHv hv(ci, op, 1); });
	return;
#endif
	if (split)
	{
		const auto plan = prepare_hv(ci, op, 1);
		const auto& t	= plan.tables;
		require(ci.blocks.size() == 4 && !t.mixed_factors && t.mixed_lane_jobs && !t.socket_replica,
				"Unexpected resident DGEMM lane tables");
		require(t.mixed_lane_beta->routes.size() == 4 && t.mixed_lane_beta->layouts.size() == 2,
				"Duplicated mixed beta lane layouts");
		require(!t.x2_edges->by_pair[0].capacity() && !t.x2_fields->by_pair[1].capacity()
					&& !t.x4_panels->by_pair.capacity() && !t.x4_panels->couplings.capacity(),
				"Pure preparation indices are still resident");
		if (subsets)
		{
			const auto& blocks = t.diagonal_subsets->blocks;
			require(blocks[0].alpha == blocks[1].alpha && blocks[0].beta == blocks[2].beta,
					"Duplicated DGEMM occupation tables");
		}
		else
		{
			const auto& blocks = t.diagonal->blocks;
			require(blocks[0].alpha.data() == blocks[1].alpha.data() && blocks[0].beta.data() == blocks[2].beta.data(),
					"Duplicated DGEMM diagonal factors");
		}
	}
	for (int p : { 1, 2, 8, 11 })
	{
		if (p > omp_get_max_threads())
			continue;
		WindowedHv hv(ci, op, p);
		require(hv.x4_statistics().use_quartets, "Unexpected X4 plan");
		const auto& usage = hv.precomputed_usage();
		require(usage[size_t(precompute::Entry::diagonal_subsets)].builds == size_t(subsets),
				"Unexpected diagonal representation");
		const auto& source = usage[size_t(precompute::Entry::mixed_factors)];
		require(source.builds == 1 && !source.bytes && usage[size_t(precompute::Entry::mixed_lane_beta)].builds == 1
					&& usage[size_t(precompute::Entry::mixed_lane_jobs)].builds == 1,
				"Unexpected DGEMM lane usage");
		std::fill(y.begin(), y.end(), NAN);
		const auto t = hv.apply<true>(x, y);
		require(t.seeded_elements == ci.dim && y == expected, "Incorrect full Hv");
		if (p == 8)
		{
			std::fill(y.begin(), y.end(), NAN);
			bool refused = false;
#pragma omp parallel num_threads(2)
#pragma omp single
			{
				try
				{
					hv.apply(x, y);
				}
				catch (const std::runtime_error& ex)
				{
					refused = std::string_view(ex.what()).find("team size") != std::string_view::npos;
				}
			}
			require(refused && std::ranges::all_of(y, [](double v) { return std::isnan(v); }),
					"Reduced team modified the output");
			hv.apply(x, y);
			require(y == expected, "Incorrect Hv after team rejection");
		}
	}
	std::cout << ci.alpha.strings.size() << " x " << ci.beta.strings.size() << " blocks=" << ci.blocks.size()
			  << " subsets=" << subsets << " exact" << std::endl;
}

int main(int argc, char** argv)
{
	pin_openblas_single_thread();
	omp_set_dynamic(0);
	omp_set_max_active_levels(1);
	if (argc == 2)
	{
		reject(argv[1], [] { svd2::windowed::ThreadGroups::require_bound(2); });
		return 0;
	}
	topology();
	using svd2::windowed::ThreadGroups;
	auto changed			  = ThreadGroups::require_bound(2);
	changed.bindings[1].place = -1;
	std::atomic<int> calls{ 0 };
	reject("binding", [&] { changed.run_team([&](size_t) { ++calls; }); });
	require(calls.load() == 0, "Mismatched team entered the kernel");
	check(6, 1, 2, 1, 2, true);
	check(16, 1, 8, 1, 2, true);
	check(16, 8, 1, 1, 2, true);
	// A three-body diagonal does not admit the two-body occupation expansion.
	check(9, 2, 4, 3, 4, false);
	check(6, 2, 3, 0, 2, true, true);
	check(6, 2, 3, 3, 2, false, true);
}
