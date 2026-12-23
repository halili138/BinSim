#pragma once
#include "base.hpp"
#include "block_index.hpp"
#include "types.hpp"
#include "label.hpp"
#include "qubit_mapping.hpp"

struct Axis
{
	std::vector<Mask> strings;
	std::vector<uint64_t> orbital_labels;
	std::vector<uint64_t> labels;
	std::vector<int64_t> order;
	std::vector<int64_t> positions;
	std::vector<int64_t> offsets;
	LabelMasks label_masks;
	Axis() = default;

	Axis(int n, int ne, const std::vector<uint64_t>& ls) : orbital_labels(ls)
	{
		require(n > 0 && n <= max_orbitals && ne >= 0 && ne <= n && ls.size() == size_t(n), "invalid axis parameters");
		label_masks	   = LabelMasks(std::span<const uint64_t>(ls));
		uint64_t count = 1;
		for (int k = 1; k <= std::min(ne, n - ne); ++k)
		{
			count = count * (n - k + 1) / k;
			require(count <= 10000000, "axis exceeds 10000000 strings");
		}
		strings.reserve(count);
		Mask s = ne ? (Mask(1) << ne) - 1 : 0;
		for (uint64_t i = 0; i < count; ++i)
		{
			strings.push_back(s);
			if (i + 1 < count)
			{
				Mask low  = s & -s;
				Mask next = s + low;
				s		  = (((next ^ s) >> 2) / low) | next;
			}
		}
		order.resize(count);
		positions.resize(count);
		if (label_masks.width() <= 12)
		{
			// Stable bucket scatter retains the enumeration order within each label.
			std::vector<uint16_t> codes(count);
			std::vector<size_t> next(size_t(1) << label_masks.width());
			for (size_t i = 0; i < count; ++i)
			{
				codes[i] = uint16_t(label_masks(strings[i]));
				++next[codes[i]];
			}
			size_t offset = 0;
			for (size_t g = 0; g < next.size(); ++g)
				if (const size_t rows = next[g])
				{
					labels.push_back(g);
					offsets.push_back(offset);
					next[g] = offset;
					offset += rows;
				}
			for (size_t i = 0; i < count; ++i)
			{
				const size_t row = next[codes[i]]++;
				order[row]		 = i + 1;
				positions[i]	 = row;
			}
		}
		else
		{
			std::iota(order.begin(), order.end(), 1);
			std::stable_sort(order.begin(),
							 order.end(),
							 [&](auto a, auto b) { return label_masks(strings[a - 1]) < label_masks(strings[b - 1]); });
			for (size_t i = 0; i < count; ++i)
			{
				positions[order[i] - 1] = i;
				const auto g			= label_masks(strings[order[i] - 1]);
				if (labels.empty() || labels.back() != g)
				{
					labels.push_back(g);
					offsets.push_back(i);
				}
			}
		}
		offsets.push_back(count);
		for (size_t i = 0; i < labels.size(); ++i)
			require(offsets[i + 1] - offsets[i] <= INT32_MAX, "axis bucket exceeds supported local indices");
	}

	Mask at(size_t bucket, size_t row) const
	{
		return strings[order[offsets[bucket] + row] - 1];
	}
};

struct SpaceBlock
{
	uint64_t ga;
	uint64_t gb;
	size_t ai;
	size_t bi;
	size_t na;
	size_t nb;
	size_t offset;
};

struct SpaceHeader
{
	int norb				 = 0;
	int na					 = 0;
	int nb					 = 0;
	uint64_t physical_irreps = 1;
	uint64_t sector			 = 0;
	std::string order		 = "aabb";
	QubitMapping qubits;
	std::vector<uint64_t> a_physical;
	std::vector<uint64_t> b_physical;
	std::vector<uint64_t> a_virtual;
	std::vector<uint64_t> b_virtual;
	LabelMasks a_physical_masks;
	LabelMasks b_physical_masks;
	SpaceHeader() = default;

	SpaceHeader(int n,
				int nea,
				int neb,
				uint64_t phys,
				uint64_t sec,
				std::string spin,
				std::vector<uint64_t> ap,
				std::vector<uint64_t> bp,
				std::vector<uint64_t> av = {},
				std::vector<uint64_t> bv = {},
				ham::Mapping mapping	 = ham::Mapping::JW)
		: norb(n),
		  na(nea),
		  nb(neb),
		  physical_irreps(phys),
		  sector(sec),
		  order(std::move(spin)),
		  qubits(n, order, mapping),
		  a_physical(std::move(ap)),
		  b_physical(std::move(bp)),
		  a_virtual(std::move(av)),
		  b_virtual(std::move(bv))
	{
		require(n > 0 && n <= max_orbitals && na >= 0 && nb >= 0 && na <= n && nb <= n, "invalid space dimensions");
		require(std::has_single_bit(phys) && sec < phys, "invalid physical sector");
		require(order == "aabb" || order == "abab", "invalid space fermion order");
		if (a_virtual.empty())
			a_virtual.resize(n);
		if (b_virtual.empty())
			b_virtual.resize(n);
		a_physical_masks = LabelMasks(std::span<const uint64_t>(a_physical));
		b_physical_masks = LabelMasks(std::span<const uint64_t>(b_physical));
		validate_labels(a_physical, a_virtual);
		validate_labels(b_physical, b_virtual);
	}

	void validate_labels(const std::vector<uint64_t>& physical, const std::vector<uint64_t>& virt) const
	{
		require(physical.size() == size_t(norb) && virt.size() == size_t(norb), "orbital label lengths differ");
		for (size_t i = 0; i < physical.size(); ++i)
			require(physical[i] < physical_irreps && virt[i] <= UINT64_MAX / physical_irreps,
					"invalid physical or virtual label");
	}

	std::vector<uint64_t> combined(bool alpha) const
	{
		const auto& physical = alpha ? a_physical : b_physical;
		const auto& virt	 = alpha ? a_virtual : b_virtual;
		validate_labels(physical, virt);
		std::vector<uint64_t> result(norb);
		for (int i = 0; i < norb; ++i)
			result[i] = physical[i] | (virt[i] * physical_irreps);
		return result;
	}
};

struct Space : SpaceHeader
{
	Axis alpha;
	Axis beta;
	std::vector<SpaceBlock> blocks;
	size_t dim = 0;
	BlockMap block_map;
	Space() = default;

	Space(int n,
		  int nea,
		  int neb,
		  uint64_t phys,
		  uint64_t sec,
		  std::string spin,
		  std::vector<uint64_t> ap,
		  std::vector<uint64_t> bp,
		  std::vector<uint64_t> av = {},
		  std::vector<uint64_t> bv = {},
		  ham::Mapping mapping	   = ham::Mapping::JW)
		: Space(SpaceHeader(n,
							nea,
							neb,
							phys,
							sec,
							std::move(spin),
							std::move(ap),
							std::move(bp),
							std::move(av),
							std::move(bv),
							mapping))
	{}

	explicit Space(SpaceHeader header) : SpaceHeader(std::move(header))
	{
		alpha = Axis(norb, na, combined(true));
		beta  = Axis(norb, nb, combined(false));
		for (size_t a = 0; a < alpha.labels.size(); ++a)
			for (size_t b = 0; b < beta.labels.size(); ++b)
			{
				auto ga = alpha.labels[a];
				auto gb = beta.labels[b];
				if (((ga ^ gb) & (physical_irreps - 1)) != sector)
					continue;
				size_t ar = alpha.offsets[a + 1] - alpha.offsets[a];
				size_t br = beta.offsets[b + 1] - beta.offsets[b];
				size_t sz = product(ar, br);
				require(dim <= size_t(INT64_MAX) - sz, "FCI dimension overflow");
				block_map[{ ga, gb }] = blocks.size();
				blocks.push_back({ ga, gb, a, b, ar, br, dim });
				dim += sz;
			}
		require(dim > 0, "physical sector is empty");
	}

	std::pair<size_t, size_t> locate(Mask a, Mask b) const
	{
		auto ia = std::lower_bound(alpha.strings.begin(), alpha.strings.end(), a);
		auto ib = std::lower_bound(beta.strings.begin(), beta.strings.end(), b);
		require(ia != alpha.strings.end() && *ia == a && ib != beta.strings.end() && *ib == b,
				"initial determinant is outside the axes");
		auto it = block_map.find({ alpha.label_masks(a), beta.label_masks(b) });
		require(it != block_map.end(), "initial determinant is outside the physical sector");
		auto& bl = blocks[it->second];
		return { size_t(it->second),
				 size_t(alpha.positions[ia - alpha.strings.begin()] - alpha.offsets[bl.ai]) * bl.nb
					 + size_t(beta.positions[ib - beta.strings.begin()] - beta.offsets[bl.bi]) };
	}

	QubitMask encoded(Mask a, Mask b) const
	{
		return qubits.encode(qubits.join(a, b));
	}

	QubitMask encoded_at(const SpaceBlock& block, size_t a, size_t b) const
	{
		return encoded(alpha.at(block.ai, a), beta.at(block.bi, b));
	}

	std::pair<size_t, size_t> locate_encoded(QubitMask bits) const
	{
		const auto [a, b] = qubits.split(qubits.decode(bits));
		return locate(a, b);
	}

	QubitMask hf_state() const
	{
		return encoded((Mask(1) << na) - 1, (Mask(1) << nb) - 1);
	}
};

template <class Vector>
struct vector_scalar;

template <class T>
struct BlockVector;

template <class T>
struct vector_scalar<BlockVector<T>>
{
	using type = T;
};

// Exact physical-space metadata for vector compatibility; no numerical hash.
struct SpaceDescriptor
{
	int norb, na, nb;
	uint64_t physical_irreps, sector;
	std::string order;
	ham::Mapping mapping;
	std::vector<uint64_t> a_physical, b_physical, a_virtual, b_virtual;

	explicit SpaceDescriptor(const Space& s)
		: norb(s.norb),
		  na(s.na),
		  nb(s.nb),
		  physical_irreps(s.physical_irreps),
		  sector(s.sector),
		  order(s.order),
		  mapping(s.qubits.kind),
		  a_physical(s.a_physical),
		  b_physical(s.b_physical),
		  a_virtual(s.a_virtual),
		  b_virtual(s.b_virtual)
	{}

	bool matches(const SpaceHeader& s) const
	{
		return norb == s.norb && na == s.na && nb == s.nb && physical_irreps == s.physical_irreps && sector == s.sector
			&& order == s.order && mapping == s.qubits.kind && a_physical == s.a_physical && b_physical == s.b_physical
			&& a_virtual == s.a_virtual && b_virtual == s.b_virtual;
	}

	bool operator==(const SpaceDescriptor&) const = default;
};

// A compact, owned description for kernels that do not retain the whole Space.
struct BlockLayout
{
	SpaceDescriptor descriptor;
	std::vector<size_t> sizes;

	explicit BlockLayout(const Space& s) : descriptor(s)
	{
		sizes.reserve(s.blocks.size());
		for (const auto& b : s.blocks)
			sizes.push_back(product(b.na, b.nb));
	}
};

template <class T>
struct BlockVector
{
	SpaceDescriptor descriptor;
	std::vector<AlignedVector<T>> blocks;

	explicit BlockVector(const Space& s) : descriptor(s)
	{
		blocks.reserve(s.blocks.size());
		for (auto& b : s.blocks)
			blocks.emplace_back(product(b.na, b.nb));
	}

	void check(const Space& s) const
	{
		require(descriptor.matches(s) && blocks.size() == s.blocks.size(), "block vector space identity differs");
		for (size_t i = 0; i < blocks.size(); ++i)
			require(blocks[i].size() == product(s.blocks[i].na, s.blocks[i].nb), "block vector shape differs");
	}

	void check(const BlockLayout& layout) const
	{
		require(descriptor == layout.descriptor && blocks.size() == layout.sizes.size(),
				"block vector space identity differs");
		for (size_t i = 0; i < blocks.size(); ++i)
			require(blocks[i].size() == layout.sizes[i], "block vector shape differs");
	}

	void zero()
	{
#pragma omp parallel
		{
			for (auto& b : blocks)
			{
#pragma omp for schedule(static) nowait
				for (size_t i = 0; i < b.size(); ++i)
					b[i] = T{};
			}
		}
	}
};

template <class T, class Layout>
void check_hvec_vectors(const BlockVector<T>& src, const BlockVector<T>& dst, const Layout& layout)
{
	src.check(layout);
	dst.check(layout);
	require(&src != &dst, "hvec input and output overlap");
}

template <class T>
void check_hvec_buffers(const T* src, T* dst, size_t dim)
{
	require(src && dst, "null Hvec buffer");
	const auto bytes = product(dim, sizeof(T));
	const auto a = reinterpret_cast<uintptr_t>(src), b = reinterpret_cast<uintptr_t>(dst);
	require((a < b ? b - a : a - b) >= bytes, "hvec input and output overlap");
}

template <class T>
T inner(const BlockVector<T>& a, const BlockVector<T>& b)
{
	require(a.descriptor == b.descriptor && a.blocks.size() == b.blocks.size(), "vector identities differ");
	T sum{};
	for (size_t k = 0; k < a.blocks.size(); ++k)
	{
		require(a.blocks[k].size() == b.blocks[k].size(), "vector shapes differ");
		T block{};
#pragma omp parallel for reduction(+ : block) schedule(static)
		for (size_t i = 0; i < a.blocks[k].size(); ++i)
			block += conjugate(a.blocks[k][i]) * b.blocks[k][i];
		sum += block;
	}
	return sum;
}

template <class T>
double norm(const BlockVector<T>& x)
{
	double n = std::real(inner(x, x));
	require(std::isfinite(n) && n >= 0, "invalid vector norm");
	return std::sqrt(n);
}

template <class T>
void axpy(T c, const BlockVector<T>& x, BlockVector<T>& y)
{
	require(x.descriptor == y.descriptor && x.blocks.size() == y.blocks.size(), "vector identities differ");
	for (size_t k = 0; k < x.blocks.size(); ++k)
	{
		require(x.blocks[k].size() == y.blocks[k].size(), "vector shapes differ");
#pragma omp parallel for schedule(static)
		for (size_t i = 0; i < x.blocks[k].size(); ++i)
			y.blocks[k][i] += c * x.blocks[k][i];
	}
}

template <class T>
void scale(BlockVector<T>& x, double c)
{
	for (auto& b : x.blocks)
	{
#pragma omp parallel for schedule(static)
		for (size_t i = 0; i < b.size(); ++i)
			b[i] *= c;
	}
}

template <class T>
void normalize(BlockVector<T>& x)
{
	double n = norm(x);
	require(n > 0, "initial state has zero norm");
	scale(x, 1 / n);
}

template <class T>
std::vector<T> assemble(const BlockVector<T>& v, const Space& s)
{
	v.check(s);
	std::vector<T> result;
	result.reserve(s.dim);
	for (auto& b : v.blocks)
		result.insert(result.end(), b.begin(), b.end());
	return result;
}

template <class T>
BlockVector<T> scatter(const std::vector<T>& v, const Space& s)
{
	require(v.size() == s.dim, "flat vector dimension mismatch");
	BlockVector<T> result(s);
	for (size_t i = 0; i < s.blocks.size(); ++i)
		std::copy_n(v.begin() + s.blocks[i].offset, result.blocks[i].size(), result.blocks[i].begin());
	return result;
}

template <class T>
BlockVector<T> reference(const Space& s,
						 const std::vector<Mask>& a,
						 const std::vector<Mask>& b,
						 const std::vector<T>& c)
{
	require(a.size() == b.size() && a.size() == c.size() && !a.empty(), "invalid initial determinant list");
	check_finite(c);
	BlockVector<T> v(s);
	for (size_t i = 0; i < a.size(); ++i)
	{
		auto [k, j] = s.locate(a[i], b[i]);
		v.blocks[k][j] += c[i];
	}
	normalize(v);
	return v;
}

template <class T>
BlockVector<T> hf(const Space& s)
{
	return reference<T>(s, { (Mask(1) << s.na) - 1 }, { (Mask(1) << s.nb) - 1 }, { T(1) });
}
