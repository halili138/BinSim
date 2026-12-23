#pragma once
#include "bshu/svd1/cache.hpp"
#include "compiler.hpp"
#include <optional>

// SVD2 view over the unified BSHU cache: reuse BSI1 input and binary I/O without
// an HDF5 dependency.
namespace svd2
{

	template <class T, class SpaceType = Space>
	struct HamCache
	{
		SpaceType space;
		Compiled<T> compiled;
	};

	template <class T>
	void put_matrix(std::ofstream& f, const Matrix<T>& m)
	{
		put_value<uint64_t>(f, m.rows);
		put_value<uint64_t>(f, m.cols);
		put_vector(f, m.data);
	}

	// Charge large resident arrays before allocation, including the temporary validation keys.
	struct ReadBudget
	{
		size_t limit, used = 0;

		void charge(size_t n, size_t width)
		{
			auto bytes = product(n, width);
			require(bytes <= limit - used, "Hamiltonian cache payload exceeds the memory budget");
			used += bytes;
		}

		template <class T>
		std::vector<T> vector(std::ifstream& f)
		{
			size_t n = get_value<uint64_t>(f);
			charge(n, sizeof(T));
			std::vector<T> v(n);
			if (n)
				get(f, v.data(), n * sizeof(T));
			return v;
		}

		template <class T>
		Matrix<T> matrix(std::ifstream& f, bool real_file)
		{
			const auto rows = get_value<uint64_t>(f), cols = get_value<uint64_t>(f);
			size_t n = product(rows, cols);
			require(get_value<uint64_t>(f) == n, "inconsistent SVD2 matrix payload");
			charge(n, sizeof(T));
			Matrix<T> m(rows, cols);
			get_scalars(f, m.data.data(), n, real_file);
			return m;
		}
	};

	template <class T>
	void validate_pure_svd1(const std::vector<Retained<T>>& groups, int norb)
	{
		std::vector<std::pair<Mask, Mask>> masks;
		masks.reserve(groups.size());
		for (const auto& g : groups)
		{
			require(!g.ax || !g.bx, "mixed group in retained pure SVD1 factors");
			validate_retained(g, norb);
			masks.emplace_back(g.ax, g.bx);
		}
		std::sort(masks.begin(), masks.end());
		require(std::adjacent_find(masks.begin(), masks.end()) == masks.end(), "duplicate retained pure SVD1 mask");
	}

	template <class T>
	void write_ham(const std::string& path,
				   const SpaceHeader& s,
				   const Compiled<T>& h,
				   const std::vector<Retained<T>>* svd1_groups = nullptr)
	{
		validate(h);
		// The exported SVD1 sections carry the diagonal and pure groups; packed label exports
		// keep no mixed SVD1 groups.
		if (svd1_groups)
			validate_pure_svd1(*svd1_groups, h.norb);
		::Compiled<T> one;
		one.norb	  = h.norb;
		one.order	  = h.order;
		one.options	  = h.options;
		one.discarded = h.discarded;
		one.groups	  = svd1_groups ? *svd1_groups : h.diagonal;
		write_ham_file<T>(path, s, one, h);
	}

	template <class T, class SpaceType>
	void unpack_factors(HamFile<T>& file, HamCache<T, SpaceType>& out)
	{
		auto& h		   = out.compiled;
		h.norb		   = out.space.norb;
		h.order		   = out.space.order;
		h.options	   = file.options;
		h.discarded	   = file.discarded;
		h.clearing	   = file.clearing;
		h.shared_error = file.shared_error;
		if (file.shared_diagonal)
			h.diagonal = std::move(*file.shared_diagonal);
		const auto convert_factors = [](auto& records)
		{
			std::vector<Factor<T>> factors;
			factors.reserve(records.size());
			for (auto& r : records)
			{
				Factor<T> factor;
				factor.mask	  = r.mask;
				factor.kind	  = r.kind;
				factor.zs	  = std::move(r.zs);
				factor.q.rows = r.rows;
				factor.q.cols = r.cols;
				factor.q.data = std::move(r.values);
				factors.push_back(std::move(factor));
			}
			return factors;
		};
		if (file.alpha)
			h.alpha = convert_factors(*file.alpha);
		if (file.beta)
			h.beta = convert_factors(*file.beta);
		if (file.couplings)
		{
			h.groups.reserve(file.couplings->size());
			for (auto& r : *file.couplings)
			{
				Coupling<T> g;
				g.ax		= r.ax;
				g.bx		= r.bx;
				g.ai		= r.ai;
				g.bi		= r.bi;
				g.core.rows = r.rows;
				g.core.cols = r.cols;
				g.core.data = std::move(r.values);
				h.groups.push_back(std::move(g));
			}
		}
		validate(h);
	}

	template <class T = double, class SpaceType = Space>
	HamCache<T, SpaceType> read_unified_ham(const std::string& path,
											size_t limit,
											size_t* resident,
											bool allow_real_factors,
											uint32_t parts)
	{
		auto file		 = read_ham_file<T>(path, parts, allow_real_factors);
		const auto bytes = limit != SIZE_MAX || resident ? file.payload_bytes() : 0;
		require(bytes <= limit, "SVD2 cache payload exceeds the memory budget");
		HamCache<T, SpaceType> out{ SpaceType(file.space), {} };
		unpack_factors(file, out);
		if (resident)
			*resident = bytes;
		return out;
	}

	template <class T = double, class SpaceType = Space>
	HamCache<T, SpaceType> read_ham(const std::string& path,
									size_t limit			= SIZE_MAX,
									size_t* resident		= nullptr,
									bool allow_real_factors = false,
									uint32_t parts			= ham_space | ham_options | ham_svd2)
	{
		static_assert(std::is_same_v<T, double> || std::is_same_v<T, Complex>);
		require(ham_file_magic_of(path) == ham_file_magic, "not a unified SVD2 ham cache: " + path);
		return read_unified_ham<T, SpaceType>(path, limit, resident, allow_real_factors, parts);
	}
} // namespace svd2

namespace bshu
{
	// One immutable BSHU input per Space. Borrowers keep the Space alive through
	// the last apply. The numerical sections are needed only during preparation.
	class InputSpace
	{
		friend class InputBuilder;

		const std::string path;
		std::optional<std::ifstream> file;
		std::optional<decltype(read_ham_sections(std::declval<std::ifstream&>()))> index;
		std::optional<SpaceHeader> header;
		std::optional<::Space> basis;
		std::optional<std::vector<size_t>> blocks;
		// The shared diagonal and the remaining SVD2 sections can be requested
		// separately. Empty sections are valid, hence the explicit ready flags.
		svd2::Compiled<double> payload;
		bool diagonal_ready = false, off_diagonal_ready = false;
		size_t diagonal_reads = 0, factor_reads = 0;

	  public:
		explicit InputSpace(std::string path) : path(std::move(path))
		{}
	};

	class InputBuilder
	{
		InputSpace& data;

		HamFile<double> read(uint32_t parts)
		{
			if (!data.index)
			{
				auto& file = data.file.emplace(data.path, std::ios::binary);
				require(file.good(), "Cannot open " + data.path);
				require(read_ham_scalar(file, data.path) == 0, "Expected a real BSHU input");
				data.index.emplace(read_ham_sections(file));
			}
			data.file->clear();
			return read_ham_sections<double>(*data.file, *data.index, parts, true);
		}

	  public:
		explicit InputBuilder(InputSpace& data) : data(data)
		{}

		const SpaceHeader& header()
		{
			if (!data.header)
				data.header.emplace(read(ham_space).space);
			return *data.header;
		}

		const ::Space& basis()
		{
			if (!data.basis)
				data.basis.emplace(header());
			return *data.basis;
		}

		std::span<const size_t> blocks()
		{
			if (!data.blocks)
			{
				std::vector<size_t> ids(basis().blocks.size());
				std::iota(ids.begin(), ids.end(), size_t{});
				data.blocks.emplace(std::move(ids));
			}
			return *data.blocks;
		}

		std::span<const Retained<double>> diagonal()
		{
			if (data.diagonal_ready)
				return data.payload.diagonal;
			const auto& ci = header();
			auto part	   = read(ham_shared_diagonal);
			svd2::HamCache<double, const SpaceHeader&> result{ ci, {} };
			svd2::unpack_factors(part, result);
			data.payload.diagonal = std::move(result.compiled.diagonal);
			data.diagonal_ready	  = true;
			++data.diagonal_reads;
			return data.payload.diagonal;
		}

		const svd2::Compiled<double>& off_diagonal()
		{
			if (data.off_diagonal_ready)
				return data.payload;
			const auto& ci = header();
			auto part	   = read(ham_options | ham_alpha | ham_beta | ham_couplings);
			require(part.options.mapping == ci.qubits.kind, "BSHU factor encoding differs from the basis");
			svd2::HamCache<double, const SpaceHeader&> result{ ci, {} };
			svd2::unpack_factors(part, result);
			// Preserve any diagonal storage already borrowed by a solver.
			result.compiled.diagonal = std::move(data.payload.diagonal);
			data.payload			 = std::move(result.compiled);
			data.off_diagonal_ready	 = true;
			++data.factor_reads;
			return data.payload;
		}

		const svd2::Compiled<double>& factors()
		{
			off_diagonal();
			diagonal();
			return data.payload;
		}

		size_t diagonal_reads() const
		{
			return data.diagonal_reads;
		}

		size_t factor_reads() const
		{
			return data.factor_reads;
		}

		// A solver may still need the shared diagonal after Hv preparation.
		void release_off_diagonal()
		{
			data.file.reset();
			data.index.reset();
			svd2::Compiled<double> remaining;
			remaining.diagonal		= std::move(data.payload.diagonal);
			data.payload			= std::move(remaining);
			data.off_diagonal_ready = false;
		}

		void release_diagonal()
		{
			std::vector<Retained<double>>().swap(data.payload.diagonal);
			data.diagonal_ready = false;
		}

		void release_factors()
		{
			release_off_diagonal();
			release_diagonal();
		}
	};
}
