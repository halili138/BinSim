#pragma once

#include "cache_io.hpp"
#include "svd1/compiler.hpp"

#include <array>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

// Unified BSH cache. One file carries the complete SVD1 group set (diagonal, pure, mixed)
// plus the SVD2 factor panels and couplings, so every execution path can read it.
//
// Layout (little endian):
//   magic, version, scalar, reserved, section count
//   per section: id, reserved, offset, bytes
//   concatenated section payloads
//
// Sections are addressed by the HamPart bits below. A reader seeks only the requested ones.

inline constexpr uint32_t ham_file_magic  = 0x55485342; // "BSHU"
inline constexpr int32_t ham_file_version = 1;

enum HamPart : uint32_t
{
	ham_space	  = 1u << 0,
	ham_options	  = 1u << 1,
	ham_diagonal  = 1u << 2,
	ham_pure	  = 1u << 3,
	ham_mixed	  = 1u << 4,
	ham_alpha	  = 1u << 5,
	ham_beta	  = 1u << 6,
	ham_couplings = 1u << 7,
	// The SVD1 groups keep the pre-clearing factors used by the svd1 backend; the SVD2 view
	// carries its own diagonal group with the factor clearing applied.
	ham_shared_diagonal = 1u << 8,
	ham_svd1			= ham_diagonal | ham_pure | ham_mixed,
	ham_svd2			= ham_shared_diagonal | ham_alpha | ham_beta | ham_couplings,
	ham_all = ham_space | ham_options | ham_svd1 | ham_shared_diagonal | ham_alpha | ham_beta | ham_couplings
};

template <class T>
struct HamFactorRecord
{
	uint64_t mask = 0;
	int32_t kind  = 0;
	std::vector<Mask> zs;
	size_t rows = 0, cols = 0;
	AlignedVector<T> values;
};

template <class T>
struct HamGroupRecord
{
	uint64_t ax = 0, bx = 0, ai = 0, bi = 0;
	size_t rows = 0, cols = 0;
	AlignedVector<T> values;
};

template <class T>
struct HamFile
{
	// Header-only: large axis spaces must not be expanded while reading a cache.
	SpaceHeader space;
	CompileOptions options;
	std::string request, id;
	double discarded = 0, clearing = 0, shared_error = 0;
	std::optional<std::vector<Retained<T>>> diagonal, pure, mixed, shared_diagonal;
	std::optional<std::vector<HamFactorRecord<T>>> alpha, beta;
	std::optional<std::vector<HamGroupRecord<T>>> couplings;

	size_t payload_bytes() const
	{
		size_t bytes		   = sizeof(*this);
		const auto group_bytes = [](const auto& groups)
		{
			size_t total = groups.capacity() * sizeof(Retained<T>);
			for (const auto& g : groups)
				total += product(g.az.capacity() + g.bz.capacity(), sizeof(Mask))
					   + product(g.wa.data.capacity() + g.wb.data.capacity(), sizeof(T));
			return total;
		};
		for (const auto* groups : { &diagonal, &pure, &mixed, &shared_diagonal })
			if (*groups)
				bytes += group_bytes(**groups);
		for (const auto* factors : { &alpha, &beta })
			if (*factors)
			{
				bytes += factors->value().capacity() * sizeof(HamFactorRecord<T>);
				for (const auto& f : **factors)
					bytes += product(f.zs.capacity(), sizeof(Mask)) + product(f.values.capacity(), sizeof(T));
			}
		if (couplings)
		{
			bytes += couplings->capacity() * sizeof(HamGroupRecord<T>);
			for (const auto& g : *couplings)
				bytes += product(g.values.capacity(), sizeof(T));
		}
		return bytes;
	}
};

inline uint32_t ham_file_magic_of(const std::string& path)
{
	std::ifstream f(path, std::ios::binary);
	require(f.good(), "cannot open " + path);
	return get_value<uint32_t>(f);
}

inline void put_string(std::ofstream& f, const std::string& s)
{
	put_value<size_t>(f, s.size());
	if (!s.empty())
		put(f, s.data(), s.size());
}

inline std::string get_string(std::istream& f)
{
	const auto n = get_value<size_t>(f);
	require(n <= (size_t(1) << 28), "cache string is too large");
	std::string s(n, '\0');
	if (n)
		get(f, s.data(), n);
	return s;
}

template <class T>
void put_retained(std::ofstream& f, const Retained<T>& g)
{
	put_value<uint64_t>(f, g.ax);
	put_value<uint64_t>(f, g.bx);
	put_value<int32_t>(f, int32_t(g.wa.cols));
	put_vector(f, g.az);
	put_vector(f, g.bz);
	put_value<size_t>(f, g.wa.data.size());
	if (!g.wa.data.empty())
		put(f, g.wa.data.data(), product(g.wa.data.size(), sizeof(T)));
	put_value<size_t>(f, g.wb.data.size());
	if (!g.wb.data.empty())
		put(f, g.wb.data.data(), product(g.wb.data.size(), sizeof(T)));
}

template <class T>
std::vector<Retained<T>> get_retained(std::istream& f, bool real_file)
{
	const auto count = get_value<uint64_t>(f);
	require(count <= (size_t(1) << 31), "cache group count is too large");
	std::vector<Retained<T>> groups{ size_t(count) };
	for (auto& g : groups)
	{
		g.ax			= get_value<uint64_t>(f);
		g.bx			= get_value<uint64_t>(f);
		const auto rank = get_value<int32_t>(f);
		require(rank >= 0, "invalid retained factor rank");
		g.az				   = get_vector<Mask>(f);
		g.bz				   = get_vector<Mask>(f);
		const auto read_matrix = [&](size_t rows) -> Matrix<T>
		{
			const auto total = get_value<size_t>(f);
			require(total == product(rows, size_t(rank)), "inconsistent retained factor size");
			Matrix<T> m(rows, size_t(rank));
			if (total)
				get_scalars(f, m.data.data(), total, real_file);
			return m;
		};
		g.wa = read_matrix(g.az.size());
		g.wb = read_matrix(g.bz.size());
	}
	return groups;
}

template <class T>
void put_factors(std::ofstream& f, const auto& factors)
{
	put_value<uint64_t>(f, uint64_t(factors.size()));
	for (const auto& x : factors)
	{
		put_value<uint64_t>(f, x.mask);
		put_value<int32_t>(f, int32_t(x.kind));
		put_vector(f, x.zs);
		put_value<int32_t>(f, int32_t(x.q.cols));
		put_value<size_t>(f, x.q.data.size());
		if (!x.q.data.empty())
			put(f, x.q.data.data(), product(x.q.data.size(), sizeof(T)));
	}
}

template <class T>
std::vector<HamFactorRecord<T>> get_factors(std::istream& f, bool real_file)
{
	const auto count = get_value<uint64_t>(f);
	require(count <= (size_t(1) << 31), "cache factor count is too large");
	std::vector<HamFactorRecord<T>> factors{ size_t(count) };
	for (auto& x : factors)
	{
		x.mask			= get_value<uint64_t>(f);
		x.kind			= get_value<int32_t>(f);
		x.zs			= get_vector<Mask>(f);
		const auto cols = get_value<int32_t>(f);
		require(cols >= 0, "invalid factor column count");
		x.rows			 = x.zs.size();
		x.cols			 = size_t(cols);
		const auto total = get_value<size_t>(f);
		require(total == product(x.rows, x.cols), "inconsistent factor size");
		x.values.resize(total);
		if (total)
			get_scalars(f, x.values.data(), total, real_file);
	}
	return factors;
}

template <class T>
void put_groups(std::ofstream& f, const auto& groups)
{
	put_value<uint64_t>(f, uint64_t(groups.size()));
	for (const auto& g : groups)
	{
		put_value<uint64_t>(f, g.ax);
		put_value<uint64_t>(f, g.bx);
		put_value<uint64_t>(f, g.ai);
		put_value<uint64_t>(f, g.bi);
		put_value<int32_t>(f, int32_t(g.core.rows));
		put_value<int32_t>(f, int32_t(g.core.cols));
		put_value<size_t>(f, g.core.data.size());
		if (!g.core.data.empty())
			put(f, g.core.data.data(), product(g.core.data.size(), sizeof(T)));
	}
}

template <class T>
std::vector<HamGroupRecord<T>> get_groups(std::istream& f, bool real_file)
{
	const auto count = get_value<uint64_t>(f);
	require(count <= (size_t(1) << 31), "cache coupling count is too large");
	std::vector<HamGroupRecord<T>> groups{ size_t(count) };
	for (auto& g : groups)
	{
		g.ax			= get_value<uint64_t>(f);
		g.bx			= get_value<uint64_t>(f);
		g.ai			= get_value<uint64_t>(f);
		g.bi			= get_value<uint64_t>(f);
		const auto rows = get_value<int32_t>(f);
		const auto cols = get_value<int32_t>(f);
		require(rows >= 0 && cols >= 0, "invalid coupling shape");
		g.rows			 = size_t(rows);
		g.cols			 = size_t(cols);
		const auto total = get_value<size_t>(f);
		require(total == product(g.rows, g.cols), "inconsistent coupling size");
		g.values.resize(total);
		if (total)
			get_scalars(f, g.values.data(), total, real_file);
	}
	return groups;
}

inline void put_options(std::ofstream& f, const CompileOptions& o, const std::string& request, const std::string& id)
{
	put_value<int32_t>(f, int32_t(o.mapping));
	for (auto x : { o.jw_tol, o.svd_tol, o.factor_atol, o.basis_atol, o.basis_rtol })
		put_value<double>(f, x);
	put_value<double>(f, o.penalties.n);
	put_value<double>(f, o.penalties.s2);
	put_value<double>(f, o.penalties.sz);
	put_value<int32_t>(f, o.penalties.two_s);
	put_string(f, request);
	put_string(f, id);
}

inline CompileOptions get_options(std::istream& f, std::string& request, std::string& id)
{
	CompileOptions o;
	o.mapping		  = qubit_mapping(get_value<int32_t>(f));
	o.jw_tol		  = get_value<double>(f);
	o.svd_tol		  = get_value<double>(f);
	o.factor_atol	  = get_value<double>(f);
	o.basis_atol	  = get_value<double>(f);
	o.basis_rtol	  = get_value<double>(f);
	o.penalties.n	  = get_value<double>(f);
	o.penalties.s2	  = get_value<double>(f);
	o.penalties.sz	  = get_value<double>(f);
	o.penalties.two_s = get_value<int32_t>(f);
	request			  = get_string(f);
	id				  = get_string(f);
	return o;
}

class HamFileWriter
{
  public:
	HamFileWriter(const std::string& path, int32_t scalar, std::span<const uint32_t> ids)
		: file_(path, std::ios::binary),
		  ids_(ids.begin(), ids.end()),
		  entries_(ids.size())
	{
		require(file_.good(), "cannot open " + path);
		put_value<uint32_t>(file_, ham_file_magic);
		put_value<int32_t>(file_, ham_file_version);
		put_value<int32_t>(file_, scalar);
		put_value<int32_t>(file_, 0);
		put_value<uint64_t>(file_, uint64_t(ids.size()));
		for (size_t i = 0; i < ids.size(); ++i)
		{
			entries_[i].first = file_.tellp();
			put_value<uint32_t>(file_, ids[i]);
			put_value<uint32_t>(file_, 0);
			put_value<uint64_t>(file_, 0);
			put_value<uint64_t>(file_, 0);
		}
		end_ = file_.tellp();
	}

	std::ofstream& stream()
	{
		return file_;
	}

	template <class Body>
	void section(uint32_t id, Body&& body)
	{
		const auto at = std::find(ids_.begin(), ids_.end(), id);
		require(at != ids_.end(), "cache section was not reserved");
		const auto index = size_t(at - ids_.begin());
		file_.seekp(end_);
		const auto begin = file_.tellp();
		body(file_);
		const auto finish = file_.tellp();
		require(finish >= begin, "cache section write failed");
		file_.seekp(entries_[index].first + std::streamoff(8));
		put_value<uint64_t>(file_, uint64_t(begin));
		put_value<uint64_t>(file_, uint64_t(finish - begin));
		end_ = finish;
	}

	void finish()
	{
		file_.seekp(end_);
		file_.flush();
		require(file_.good(), "Hamiltonian cache write failed");
	}

  private:
	std::ofstream file_;
	std::vector<uint32_t> ids_;
	std::vector<std::pair<std::streampos, std::streampos>> entries_;
	std::streampos end_{};
};

inline int32_t read_ham_scalar(std::istream& f, const std::string& path)
{
	require(f.good(), "cannot open " + path);
	require(get_value<uint32_t>(f) == ham_file_magic, "not a unified ham cache: " + path);
	require(get_value<int32_t>(f) == ham_file_version, "unsupported unified ham cache version");
	const auto scalar = get_value<int32_t>(f);
	require(scalar == 0 || scalar == 1, "invalid unified ham cache scalar tag");
	return scalar;
}

inline auto read_ham_sections(std::istream& f)
{
	get_value<int32_t>(f);
	const auto count = get_value<uint64_t>(f);
	require(count <= 64, "invalid unified ham cache section count");
	std::map<uint32_t, std::pair<uint64_t, uint64_t>> index;
	for (uint64_t i = 0; i < count; ++i)
	{
		const auto id = get_value<uint32_t>(f);
		get_value<uint32_t>(f);
		const auto offset = get_value<uint64_t>(f);
		const auto bytes  = get_value<uint64_t>(f);
		require(index.emplace(id, std::pair{ offset, bytes }).second, "duplicate unified ham cache section");
	}
	return index;
}

template <class T>
HamFile<T> read_ham_sections(std::istream& f, const auto& index, uint32_t parts, bool real_file)
{
	const auto seek = [&](uint32_t id)
	{
		const auto found = index.find(id);
		require(found != index.end(), "unified ham cache is missing a requested section");
		f.seekg(std::streamoff(found->second.first));
	};
	HamFile<T> out;
	if (parts & ham_space)
	{
		seek(ham_space);
		out.space = get_space_header(f, true, true);
	}
	if (parts & ham_options)
	{
		seek(ham_options);
		out.options		 = get_options(f, out.request, out.id);
		out.discarded	 = get_value<double>(f);
		out.clearing	 = get_value<double>(f);
		out.shared_error = get_value<double>(f);
	}
	if (parts & ham_diagonal)
	{
		seek(ham_diagonal);
		out.diagonal = get_retained<T>(f, real_file);
	}
	if (parts & ham_pure)
	{
		seek(ham_pure);
		out.pure = get_retained<T>(f, real_file);
	}
	if (parts & ham_mixed)
	{
		seek(ham_mixed);
		out.mixed = get_retained<T>(f, real_file);
	}
	if (parts & ham_alpha)
	{
		seek(ham_alpha);
		out.alpha = get_factors<T>(f, real_file);
	}
	if (parts & ham_beta)
	{
		seek(ham_beta);
		out.beta = get_factors<T>(f, real_file);
	}
	if (parts & ham_couplings)
	{
		seek(ham_couplings);
		out.couplings = get_groups<T>(f, real_file);
	}
	if (parts & ham_shared_diagonal)
	{
		seek(ham_shared_diagonal);
		out.shared_diagonal = get_retained<T>(f, real_file);
	}
	return out;
}

template <class T>
HamFile<T> read_ham_file(const std::string& path, uint32_t parts, bool allow_real = false)
{
	static_assert(std::is_same_v<T, double> || std::is_same_v<T, Complex>);
	std::ifstream f(path, std::ios::binary);
	const auto scalar	 = read_ham_scalar(f, path);
	const bool real_file = scalar == 0;
	require(scalar == (std::is_same_v<T, double> ? 0 : 1) || (allow_real && real_file),
			"unified ham cache scalar type mismatch");
	const auto index = read_ham_sections(f);
	return read_ham_sections<T>(f, index, parts, real_file);
}

// Write the complete unified cache. `one` supplies the SVD1 group set and the shared
// compile metadata, `two` the SVD2 panels and couplings.
template <class T, class One, class Two>
void write_ham_file(const std::string& path, const SpaceHeader& s, const One& one, const Two& two)
{
	require(s.norb == one.norb && s.order == one.order && s.qubits.kind == one.options.mapping,
			"space and unified Hamiltonian encoding differ");
	const std::array<uint32_t, 9> ids{ ham_space, ham_options, ham_diagonal,  ham_pure,			  ham_mixed,
									   ham_alpha, ham_beta,	   ham_couplings, ham_shared_diagonal };
	HamFileWriter writer(path, std::is_same_v<T, double> ? 0 : 1, ids);
	writer.section(ham_space, [&](std::ofstream& f) { put_space(f, s); });
	writer.section(ham_options,
				   [&](std::ofstream& f)
				   {
					   put_options(f, one.options, one.request, one.id);
					   put_value<double>(f, one.discarded);
					   put_value<double>(f, two.clearing);
					   put_value<double>(f, two.shared_error);
				   });
	const auto groups = [&](uint32_t id, auto keep)
	{
		writer.section(id,
					   [&](std::ofstream& f)
					   {
						   uint64_t count = 0;
						   for (const auto& g : one.groups)
							   if (keep(g))
								   ++count;
						   put_value<uint64_t>(f, count);
						   for (const auto& g : one.groups)
							   if (keep(g))
								   put_retained(f, g);
					   });
	};
	groups(ham_diagonal, [](const auto& g) { return g.ax == 0 && g.bx == 0; });
	groups(ham_pure, [](const auto& g) { return (g.ax == 0) != (g.bx == 0); });
	groups(ham_mixed, [](const auto& g) { return g.ax != 0 && g.bx != 0; });
	writer.section(ham_alpha, [&](std::ofstream& f) { put_factors<T>(f, two.alpha); });
	writer.section(ham_beta, [&](std::ofstream& f) { put_factors<T>(f, two.beta); });
	writer.section(ham_couplings, [&](std::ofstream& f) { put_groups<T>(f, two.groups); });
	writer.section(ham_shared_diagonal,
				   [&](std::ofstream& f)
				   {
					   put_value<uint64_t>(f, uint64_t(two.diagonal.size()));
					   for (const auto& g : two.diagonal)
						   put_retained(f, g);
				   });
	writer.finish();
}
