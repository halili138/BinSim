#pragma once
#include "ham_types.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <omp.h>
#include <span>
#include <stdexcept>
#include <vector>

// All mappings share one coefficient engine and write encoded masks directly,
// without a complete JW intermediate.
// P(x,z) = X^x Z^z and b = A n imply (x,z) -> (A x,A^{-T} z), with unchanged
// coefficients. The mapping acts on ALL modes in the selected spin order.
// HamResult's two components pack the original even/odd (ABAB) or first/last
// (AABB) qubit positions. Encoded bits need not carry a definite physical spin.
// Outputs retain JW generation order: unique and deterministic for all mappings,
// numerically sorted by (x,z) only for JW. No qubit reduction is performed.
namespace ham
{
	// Force only the per-integral and per-term kernels. Planning, allocation,
	// whole-tile loops, and OpenMP orchestration keep normal inlining heuristics.
	constexpr int tile_size = 512;
	constexpr int max_modes = 512;

	enum class Mapping
	{
		JW,
		Parity,
		BK,
		Linear
	};

	constexpr const char* mapping_name(Mapping mapping)
	{
		switch (mapping)
		{
			case Mapping::JW: return "jw";
			case Mapping::Parity: return "parity";
			case Mapping::BK: return "bk";
			case Mapping::Linear: return "linear";
		}
		return "invalid";
	}

	constexpr int mask_bits(int n)
	{
		return n <= 0 || n > 256 ? 0 : n <= 64 ? 64 : n <= 128 ? 128 : 256;
	}

	// Prepared square binary encoding b = A n, in the caller's global spin order.
	// Input is row-major bytes, each exactly 0 or 1. Own the derived columns so
	// callers can reuse this object after the input matrix has been released.
	class LinearEncoding
	{
	  public:
		using Column = std::array<uint64, (max_modes + 63) / 64>;

	  private:
		std::vector<Column> x_, z_;

	  public:
		explicit LinearEncoding(int qubits, std::span<const uint8_t> matrix)
		{
			if (qubits <= 0 || qubits > max_modes || matrix.size() != size_t(qubits) * qubits)
				throw std::invalid_argument("linear encoding requires a square matrix with 1..512 modes");
			std::vector<Column> rows(qubits);
			x_.resize(qubits);
			z_.resize(qubits);
			for (int i = 0; i < qubits; ++i)
			{
				z_[i][i / 64] = uint64(1) << (i % 64);
				for (int j = 0; j < qubits; ++j)
				{
					const auto value = matrix[size_t(i) * qubits + j];
					if (value > 1)
						throw std::invalid_argument("linear encoding matrix entries must be 0 or 1");
					if (value)
					{
						rows[i][j / 64] |= uint64(1) << (j % 64);
						x_[j][i / 64] |= uint64(1) << (i % 64);
					}
				}
			}
			// Reduce [A | I] to [I | A^{-1}] over GF(2), once per prepared code.
			// Row i of A^{-1} is column i of A^{-T}, the image of Z_i.
			const int words = (qubits + 63) / 64;
			for (int j = 0; j < qubits; ++j)
			{
				const uint64 bit = uint64(1) << (j % 64);
				int pivot		 = j;
				while (pivot < qubits && !(rows[pivot][j / 64] & bit))
					++pivot;
				if (pivot == qubits)
					throw std::invalid_argument("linear encoding matrix is singular over GF(2)");
				std::swap(rows[j], rows[pivot]);
				std::swap(z_[j], z_[pivot]);
				for (int i = 0; i < qubits; ++i)
					if (i != j && (rows[i][j / 64] & bit))
						for (int k = 0; k < words; ++k)
						{
							rows[i][k] ^= rows[j][k];
							z_[i][k] ^= z_[j][k];
						}
			}
		}

		int qubits() const
		{
			return int(x_.size());
		}

		const Column& x_column(int mode) const
		{
			return x_.at(mode);
		}

		const Column& z_column(int mode) const
		{
			return z_.at(mode);
		}
	};

	struct Pair
	{
		int16_t a;
		int16_t b;
	};

	enum class Kind : uint8_t
	{
		diagonal,
		two,
		four
	};

	struct Task
	{
		Kind kind;
		uint8_t pair_class;
		int16_t c;
		int16_t d;
		uint32_t begin;
		uint32_t end;
	};

	// mask selects independent lower-half endpoint patterns; the complementary
	// patterns share their coefficient (with a minus sign for hopping). member
	// is the quartet offset in a tile or spectator+1 (zero means no spectator).
	struct Packet
	{
		uint16_t member;
		uint16_t mask;
	};

	template <class T>
	struct TileResult
	{
		std::span<const Packet> packets;
		std::span<const T> values;
		size_t count = 0;
	};

	template <class T>
	struct Free
	{
		void operator()(T* p) const
		{
			std::free(p);
		}
	};

	template <class T>
	std::unique_ptr<T, Free<T>> allocate(size_t count)
	{
		count = std::max<size_t>(1, count);
		if (count > std::numeric_limits<size_t>::max() / sizeof(T))
			throw std::bad_alloc();
		auto* p = static_cast<T*>(std::malloc(count * sizeof(T)));
		if (!p)
			throw std::bad_alloc();
		return std::unique_ptr<T, Free<T>>(p);
	}

	// Append-only slabs keep every tile's span valid without one allocation per
	// tile. Construction, reading, and destruction stay with the same worker.
	template <class T>
	class Arena
	{
		static_assert(std::is_trivially_destructible_v<T>);
		std::vector<std::unique_ptr<T, Free<T>>> slabs_;
		size_t slab_size_, used_ = 0, capacity_ = 0, reserved_ = 0;

	  public:
		explicit Arena(size_t slab_size = (2u << 20) / sizeof(T)) : slab_size_(slab_size)
		{}

		size_t reserved_bytes() const
		{
			return reserved_ * sizeof(T);
		}

		size_t slab_count() const
		{
			return slabs_.size();
		}

		std::span<const T> append(const T* data, size_t count)
		{
			if (!count)
				return {};
			if (capacity_ - used_ < count)
			{
				capacity_ = std::max(slab_size_, count);
				slabs_.push_back(allocate<T>(capacity_));
				reserved_ += capacity_;
				used_ = 0;
			}
			T* target = slabs_.back().get() + used_;
			std::uninitialized_copy_n(data, count, target);
			used_ += count;
			return { target, count };
		}
	};

	template <class T>
	struct Storage
	{
		Arena<Packet> packets;
		Arena<T> values;
	};

	template <SpinOrder Order>
	constexpr int mode_spin(int i, int n)
	{
		if constexpr (Order == SpinOrder::ABAB)
			return i & 1;
		else
			return i / n;
	}

	template <SpinOrder Order>
	constexpr int mode_orbital(int i, int n)
	{
		if constexpr (Order == SpinOrder::ABAB)
			return i / 2;
		else
			return i % n;
	}

	template <SpinOrder Order, class T, bool Symmetric>
	class Integrals
	{
		const T* h1_;
		const T* h2_;

		struct Coordinate
		{
			size_t p, q, r, s;
			int spin;
		};

		size_t n_, n2_, n3_;
		double tol_;
		std::array<Coordinate, max_modes> coordinates_{};

		BINSIM_FORCE_INLINE T read(int p, int q, int r, int s) const
		{
			return read(coordinates_[p], coordinates_[q], coordinates_[r], coordinates_[s]);
		}

		BINSIM_FORCE_INLINE T read(const Coordinate& p,
								   const Coordinate& q,
								   const Coordinate& r,
								   const Coordinate& s) const
		{
			const T v = h2_[p.p + q.q + r.r + s.s];
			// Input screening precedes antisymmetrization and orbit factors.
			return std::abs(v) > tol_ ? v : T{};
		}

	  public:
		Integrals(const T* h1, const T* h2, int n, double tol)
			: h1_(h1),
			  h2_(h2),
			  n_(n),
			  n2_(size_t(n) * n),
			  n3_(size_t(n) * n * n),
			  tol_(tol)
		{
			for (int i = 0; i < 2 * n; ++i)
			{
				const size_t p	= mode_orbital<Order>(i, n);
				coordinates_[i] = { p, n_ * p, n2_ * p, n3_ * p, mode_spin<Order>(i, n) };
			}
		}

		BINSIM_FORCE_INLINE T one(int i, int j) const
		{
			if (coordinates_[i].spin != coordinates_[j].spin)
				return {};
			const T v = h1_[coordinates_[i].p + coordinates_[j].q];
			return std::abs(v) > tol_ ? v : T{};
		}

		// Coefficient of a_i^dagger a_j^dagger a_l a_k, i<j and k<l.
		// All four signed permutations include the electronic 1/2 exactly once.
		BINSIM_FORCE_INLINE T pair(int i, int j, int k, int l) const
		{
			T direct{}, exchange{};
			if (coordinates_[i].spin == coordinates_[k].spin && coordinates_[j].spin == coordinates_[l].spin)
			{
				direct = read(i, j, l, k);
				if constexpr (!Symmetric)
					direct += read(j, i, k, l);
			}
			if (coordinates_[i].spin == coordinates_[l].spin && coordinates_[j].spin == coordinates_[k].spin)
			{
				exchange = read(i, j, k, l);
				if constexpr (!Symmetric)
					exchange += read(j, i, l, k);
			}
			if constexpr (Symmetric)
				return direct - exchange;
			else
				return T(0.5) * (direct - exchange);
		}

		struct QuartetRow
		{
			const Integrals& input;
			Coordinate c, d;

			BINSIM_FORCE_INLINE auto operator()(int i, int j) const
			{
				const Coordinate& a = input.coordinates_[i];
				const Coordinate& b = input.coordinates_[j];
				std::array<T, 3> direct{}, exchange{}, reverse_direct{}, reverse_exchange{};
				// The three spin pairings enable two channels each. All-same
				// spin enables all three, while a 2+2 support enables one.
				if (a.spin == c.spin && b.spin == d.spin)
				{
					direct[0]	= input.read(a, b, d, c);
					exchange[2] = input.read(a, d, b, c);
					if constexpr (!Symmetric)
					{
						direct[0] += input.read(b, a, c, d);
						exchange[2] += input.read(d, a, c, b);
						reverse_direct[0]	= input.read(c, d, b, a) + input.read(d, c, a, b);
						reverse_exchange[2] = input.read(b, c, a, d) + input.read(c, b, d, a);
					}
				}
				if (a.spin == b.spin && c.spin == d.spin)
				{
					direct[1] = input.read(a, c, d, b);
					direct[2] = input.read(a, d, c, b);
					if constexpr (!Symmetric)
					{
						direct[1] += input.read(c, a, b, d);
						direct[2] += input.read(d, a, b, c);
						reverse_direct[1] = input.read(b, d, c, a) + input.read(d, b, a, c);
						reverse_direct[2] = input.read(b, c, d, a) + input.read(c, b, a, d);
					}
				}
				if (a.spin == d.spin && b.spin == c.spin)
				{
					exchange[0] = input.read(a, b, c, d);
					exchange[1] = input.read(a, c, b, d);
					if constexpr (!Symmetric)
					{
						exchange[0] += input.read(b, a, d, c);
						exchange[1] += input.read(c, a, d, b);
						reverse_exchange[0] = input.read(c, d, a, b) + input.read(d, c, b, a);
						reverse_exchange[1] = input.read(b, d, a, c) + input.read(d, b, c, a);
					}
				}
				std::array<T, 3> forward, backward;
				for (int k = 0; k < 3; ++k)
				{
					if constexpr (Symmetric)
					{
						forward[k]	= direct[k] - exchange[k];
						backward[k] = math_conj(forward[k]);
					}
					else
					{
						forward[k]	= T(0.5) * (direct[k] - exchange[k]);
						backward[k] = T(0.5) * (reverse_direct[k] - reverse_exchange[k]);
					}
				}
				return std::pair{ forward, backward };
			}
		};

		BINSIM_FORCE_INLINE QuartetRow quartet_row(int c, int d) const
		{
			return { *this, coordinates_[c], coordinates_[d] };
		}
	};

	struct Plan
	{
		std::array<std::vector<Pair>, 2> pairs;
		std::vector<Pair> diagonal;
		std::vector<Task> tasks;
	};

	template <SpinOrder Order>
	Plan make_plan(int n)
	{
		const int q = 2 * n;
		Plan plan;
		std::array<std::array<uint32_t, max_modes + 1>, 2> prefix{};
		for (int b = 0; b < q; ++b)
		{
			for (int a = 0; a < b; ++a)
			{
				const int parity = mode_spin<Order>(a, n) ^ mode_spin<Order>(b, n);
				plan.pairs[parity].push_back({ int16_t(a), int16_t(b) });
			}
			for (int p = 0; p < 2; ++p)
				prefix[p][b + 1] = uint32_t(plan.pairs[p].size());
		}

		// x=0 first. Within this sector, I, Z_b, and Z_a Z_b are in z order.
		plan.diagonal.push_back({ -1, -1 });
		for (int b = 0; b < q; ++b)
		{
			plan.diagonal.push_back({ -1, int16_t(b) });
			for (int a = 0; a < b; ++a)
				plan.diagonal.push_back({ int16_t(a), int16_t(b) });
		}
		for (uint32_t b = 0; b < plan.diagonal.size(); b += tile_size)
			plan.tasks.push_back(
				{ Kind::diagonal, 0, 0, 0, b, std::min(b + tile_size, uint32_t(plan.diagonal.size())) });

		// Colexicographic endpoint order is numeric x order. For fixed c,d the
		// two-flip sector precedes every four-flip sector with lower pair a,b.
		for (int d = 1; d < q; ++d)
			for (int c = 0; c < d; ++c)
			{
				const int parity = mode_spin<Order>(c, n) ^ mode_spin<Order>(d, n);
				if (parity == 0)
					plan.tasks.push_back({ Kind::two, 0, int16_t(c), int16_t(d), 0, 0 });
				const uint32_t count = prefix[parity][c];
				for (uint32_t b = 0; b < count; b += tile_size)
					plan.tasks.push_back(
						{ Kind::four, uint8_t(parity), int16_t(c), int16_t(d), b, std::min(b + tile_size, count) });
			}
		return plan;
	}

	template <class T>
	BINSIM_FORCE_INLINE std::array<T, 2> hopping(T forward, T backward)
	{
		return { T(0.25) * (forward + backward), T(0.25) * (forward - backward) };
	}

	template <class T, bool Symmetric>
	BINSIM_FORCE_INLINE std::array<T, 8> quartet(const std::array<T, 3>& forward, const std::array<T, 3>& backward)
	{
		// c[t ^ 15] == c[t]: store the lower eight endpoint patterns once.
		// The source additions retain their original order before screening.
		const T s0 = forward[0] + backward[0];
		const T s1 = forward[1] + backward[1];
		const T s2 = forward[2] + backward[2];
		std::array<T, 8> result{};
		result[0] = T(0.0625) * ((s0 + s1) + s2);
		result[3] = T(0.0625) * ((s0 - s1) - s2);
		result[5] = T(0.0625) * ((-s0 + s1) - s2);
		result[6] = T(0.0625) * ((-s0 - s1) + s2);
		if constexpr (!(Symmetric && std::is_arithmetic_v<T>))
		{
			const T d0 = forward[0] - backward[0];
			const T d1 = forward[1] - backward[1];
			const T d2 = forward[2] - backward[2];
			result[1]  = T(0.0625) * ((d0 + d1) + d2);
			result[2]  = T(0.0625) * ((d0 - d1) - d2);
			result[4]  = T(0.0625) * ((-d0 + d1) - d2);
			result[7]  = T(0.0625) * ((-d0 - d1) + d2);
		}
		return result;
	}

	template <class T>
	struct Scratch
	{
		std::array<Packet, tile_size> packets;
		std::array<T, 8 * tile_size> values;
		size_t packet_count = 0;
		size_t value_count	= 0;
		size_t output_count = 0;

		template <size_t K>
		BINSIM_FORCE_INLINE void pack(uint16_t member, const std::array<T, K>& coefficients, double tol)
		{
			uint16_t live = 0;
			for (size_t k = 0; k < K; ++k)
				if (std::abs(coefficients[k]) > tol)
				{
					live |= uint16_t(1u << k);
					values[value_count++] = coefficients[k];
					output_count += K == 1 ? 1 : 2;
				}
			if (live)
				packets[packet_count++] = { member, live };
		}

		void save(TileResult<T>& result, Storage<T>& storage) const
		{
			result.packets = storage.packets.append(packets.data(), packet_count);
			result.values  = storage.values.append(values.data(), value_count);
			result.count   = output_count;
		}
	};

	// Exceptions cannot escape an OpenMP region. Keep allocation failures on
	// the calling thread and let RAII release every completed tile.
	template <class Function>
	void parallel_for(size_t count, Function function)
	{
		std::exception_ptr error;
		std::atomic<bool> failed{ false };
#pragma omp parallel for schedule(dynamic, 1)
		for (size_t i = 0; i < count; ++i)
		{
			if (failed.load(std::memory_order_relaxed))
				continue;
			try
			{
				function(i);
			}
			catch (...)
			{
#pragma omp critical(binsim_ham_error)
				{
					if (!error)
						error = std::current_exception();
				}
				failed.store(true, std::memory_order_relaxed);
			}
		}
		if (error)
			std::rethrow_exception(error);
	}

	template <class T, bool Symmetric, class Input>
	void evaluate(const Task& task,
				  const Plan& plan,
				  const Input& input,
				  const std::vector<T>& diagonal,
				  int q,
				  double tol,
				  TileResult<T>& result,
				  Storage<T>& storage,
				  Scratch<T>& scratch)
	{
		scratch.packet_count = scratch.value_count = scratch.output_count = 0;
		if (task.kind == Kind::diagonal)
		{
			for (uint32_t m = task.begin; m < task.end; ++m)
			{
				const auto [a, b] = plan.diagonal[m];
				const T value	  = a < 0 ? diagonal[b + 1] : T(0.25) * input.pair(a, b, a, b);
				scratch.pack(uint16_t(m - task.begin), std::array<T, 1>{ value }, tol);
			}
		}
		else if (task.kind == Kind::two)
		{
			const int i = task.c, j = task.d;
			const T f = input.one(i, j);
			const T b = Symmetric ? math_conj(f) : input.one(j, i);
			auto base = hopping(f, b);
			for (int k = 0; k < q; ++k)
			{
				if (k == i || k == j)
					continue;
				const int a = std::min(i, k), b = std::max(i, k);
				const int c = std::min(j, k), d = std::max(j, k);
				const T sign	 = i < k && k < j ? T(-1) : T(1);
				const T forward	 = sign * input.pair(a, b, c, d);
				const T backward = Symmetric ? math_conj(forward) : sign * input.pair(c, d, a, b);
				auto spectator	 = hopping(T(0.5) * forward, T(0.5) * backward);
				for (int t = 0; t < 2; ++t)
				{
					base[t] += spectator[t];
					spectator[t] = -spectator[t];
				}
				scratch.pack(uint16_t(k + 1), spectator, tol);
			}
			scratch.pack(0, base, tol);
		}
		else
		{
			const int c = task.c, d = task.d;
			const auto& pairs = plan.pairs[task.pair_class];
			const auto row	  = [&]
			{
				if constexpr (requires { input.quartet_row(c, d); })
					return input.quartet_row(c, d);
				else
					return [&input, c, d](int a, int b)
					{
						const std::array<T, 3> forward{ input.pair(a, b, c, d),
														input.pair(a, c, b, d),
														input.pair(a, d, b, c) };
						std::array<T, 3> backward;
						if constexpr (Symmetric)
							for (int k = 0; k < 3; ++k)
								backward[k] = math_conj(forward[k]);
						else
							backward = { input.pair(c, d, a, b), input.pair(b, d, a, c), input.pair(b, c, a, d) };
						return std::pair{ forward, backward };
					};
			}();
			for (uint32_t m = task.begin; m < task.end; ++m)
			{
				const auto [a, b]			   = pairs[m];
				const auto [forward, backward] = row(a, b);
				scratch.pack(uint16_t(m - task.begin), quartet<T, Symmetric>(forward, backward), tol);
			}
		}
		scratch.save(result, storage);
	}

	template <SpinOrder Order, class Half, class T>
	class Output
	{
		size_t count_;
		std::unique_ptr<Half, Free<Half>> ax_, az_, bx_, bz_;
		std::unique_ptr<T, Free<T>> cs_;

	  public:
		explicit Output(size_t count)
			: count_(count),
			  ax_(allocate<Half>(count)),
			  az_(allocate<Half>(count)),
			  bx_(allocate<Half>(count)),
			  bz_(allocate<Half>(count)),
			  cs_(allocate<T>(count))
		{}

		BINSIM_FORCE_INLINE void write_parts(size_t at, Half ax, Half az, Half bx, Half bz, T value)
		{
			ax_.get()[at] = ax;
			az_.get()[at] = az;
			bx_.get()[at] = bx;
			bz_.get()[at] = bz;
			cs_.get()[at] = value;
		}

		HamResult<T> release()
		{
			return { ax_.release(), az_.release(), bx_.release(), bz_.release(), cs_.release(), count_ };
		}
	};

	template <Mapping Map, SpinOrder Order, class Half>
	struct Masks
	{
		static_assert(Map == Mapping::JW || Map == Mapping::Parity || Map == Mapping::BK || Map == Mapping::Linear);
		static constexpr int capacity = 16 * sizeof(Half);
		std::array<Half, capacity> x_alpha{}, x_beta{}, prefix_alpha{}, prefix_beta{};
		// JW X/Z endpoints coincide. Its specialization uses the same table,
		// allowing the writer to reuse endpoint XORs and omit encoded Z storage.
		std::array<Half, Map == Mapping::JW ? 0 : capacity> encoded_z_alpha{}, encoded_z_beta{};

		BINSIM_FORCE_INLINE const Half& z_alpha(int i) const
		{
			if constexpr (Map == Mapping::JW)
				return x_alpha[i];
			else
				return encoded_z_alpha[i];
		}

		BINSIM_FORCE_INLINE const Half& z_beta(int i) const
		{
			if constexpr (Map == Mapping::JW)
				return x_beta[i];
			else
				return encoded_z_beta[i];
		}

		explicit Masks(int n, const LinearEncoding* encoding = nullptr)
		{
			if (n <= 0 || n > int(sizeof(Half) * 8) || n > max_modes / 2)
				throw std::invalid_argument("invalid encoded mask size");
			if constexpr (Map == Mapping::Linear)
				if (!encoding || encoding->qubits() != 2 * n)
					throw std::invalid_argument("linear encoding dimension does not match the fermion modes");
			const Half zero = get_zero<Half>(), one = get_one<Half>();
			const auto toggle = [&](Half& a, Half& b, int mode)
			{
				Half& part = mode_spin<Order>(mode, n) == 0 ? a : b;
				part	   = part ^ (one << mode_orbital<Order>(mode, n));
			};
			Half pa = zero, pb = zero;
			for (int i = 0; i < 2 * n; ++i)
			{
				if constexpr (Map == Mapping::JW)
					toggle(x_alpha[i], x_beta[i], i);
				else if constexpr (Map == Mapping::Parity)
				{
					// b_j = n_0 xor ... xor n_j, n_j = b_j xor b_{j-1}.
					for (int k = i; k < 2 * n; ++k)
						toggle(x_alpha[i], x_beta[i], k);
					toggle(encoded_z_alpha[i], encoded_z_beta[i], i);
					if (i)
						toggle(encoded_z_alpha[i], encoded_z_beta[i], i - 1);
				}
				else if constexpr (Map == Mapping::BK)
				{
					// Standard binary-indexed BK, including non-power-of-two Q.
					// Row j stores [j+1-lowbit(j+1),j]. This matches
					// OpenFermion bravyi_kitaev, not bravyi_kitaev_tree.
					for (int k = i + 1; k <= 2 * n; k += k & -k)
						toggle(x_alpha[i], x_beta[i], k - 1);
					// Recover n_i as the difference of two prefix queries.
					for (int k = i + 1; k; k -= k & -k)
						toggle(encoded_z_alpha[i], encoded_z_beta[i], k - 1);
					for (int k = i; k; k -= k & -k)
						toggle(encoded_z_alpha[i], encoded_z_beta[i], k - 1);
				}
				else
				{
					const auto& x = encoding->x_column(i);
					const auto& z = encoding->z_column(i);
					for (int k = 0; k < 2 * n; ++k)
					{
						if ((x[k / 64] >> (k % 64)) & 1)
							toggle(x_alpha[i], x_beta[i], k);
						if ((z[k / 64] >> (k % 64)) & 1)
							toggle(encoded_z_alpha[i], encoded_z_beta[i], k);
					}
				}
				// A^{-T} of the original global JW prefix, across both spins.
				prefix_alpha[i] = pa;
				prefix_beta[i]	= pb;
				pa				= pa ^ z_alpha(i);
				pb				= pb ^ z_beta(i);
			}
		}
	};

	struct TwoOrder
	{
		int base, i_step, j_step;

		BINSIM_FORCE_INLINE uint16_t operator()(unsigned endpoints) const
		{
			return uint16_t(base + ((endpoints & 1) ? i_step : 0) + ((endpoints & 2) ? j_step : 0));
		}
	};

	BINSIM_FORCE_INLINE TwoOrder two_order(int i, int j, int spectator)
	{
		// The common Z prefix is the open interval (i,j). Above j, a
		// spectator sorts by increasing index. Inside it, holes sort by
		// decreasing index. Below i, the empty spectator (-1) comes first.
		if (spectator > j)
			return { 4 * (spectator - 1), 1, 2 };
		if (spectator > i)
			return { 2 * (j - 1 - spectator), 1, 2 * j };
		return { 2 * (j - i - 1) + spectator + 1, i + 1, 2 * j };
	}

	template <Mapping Map, SpinOrder Order, class Half, class T>
	void write(const Task& task,
			   const Plan& plan,
			   const TileResult<T>& tile,
			   const Masks<Map, Order, Half>& masks,
			   Output<Order, Half, T>& output,
			   size_t offset)
	{
		size_t value	= 0;
		const Half zero = get_zero<Half>();
		if (task.kind == Kind::diagonal)
		{
			for (const auto packet : tile.packets)
			{
				const auto [a, b] = plan.diagonal[task.begin + packet.member];
				const Half za	  = (a < 0 ? zero : masks.z_alpha(a)) ^ (b < 0 ? zero : masks.z_alpha(b));
				const Half zb	  = (a < 0 ? zero : masks.z_beta(a)) ^ (b < 0 ? zero : masks.z_beta(b));
				output.write_parts(offset++, zero, za, zero, zb, tile.values[value++]);
			}
		}
		else if (task.kind == Kind::two)
		{
			struct Term
			{
				uint16_t rank, member;
				uint8_t endpoints;
				T value;
			};

			// Preserve the original JW generation order for all mappings.
			// Encoded masks are unique but need not be numerically sorted.
			std::array<Term, 4 * Masks<Map, Order, Half>::capacity> terms;
			size_t count = 0;
			for (const auto packet : tile.packets)
			{
				const auto rank = two_order(task.c, task.d, int(packet.member) - 1);
				for (int t = 0; t < 2; ++t)
					if (packet.mask & (1u << t))
					{
						const T c	   = tile.values[value++];
						terms[count++] = { rank(t), packet.member, uint8_t(t), c };
						terms[count++] = { rank(t ^ 3), packet.member, uint8_t(t ^ 3), -c };
					}
			}
			std::sort(terms.begin(),
					  terms.begin() + count,
					  [](const auto& a, const auto& b) { return a.rank < b.rank; });
			const Half xa	   = masks.x_alpha[task.c] ^ masks.x_alpha[task.d];
			const Half xb	   = masks.x_beta[task.c] ^ masks.x_beta[task.d];
			const Half za_flip = masks.z_alpha(task.c) ^ masks.z_alpha(task.d);
			const Half zb_flip = masks.z_beta(task.c) ^ masks.z_beta(task.d);
			const Half pa	   = masks.prefix_alpha[task.c] ^ masks.prefix_alpha[task.d] ^ masks.z_alpha(task.c);
			const Half pb	   = masks.prefix_beta[task.c] ^ masks.prefix_beta[task.d] ^ masks.z_beta(task.c);
			const std::array<Half, 4> za{ pa, pa ^ masks.z_alpha(task.c), pa ^ masks.z_alpha(task.d), pa ^ za_flip };
			const std::array<Half, 4> zb{ pb, pb ^ masks.z_beta(task.c), pb ^ masks.z_beta(task.d), pb ^ zb_flip };
			for (size_t t = 0; t < count; ++t)
			{
				const auto& term = terms[t];
				output.write_parts(offset++,
								   xa,
								   za[term.endpoints] ^ (term.member ? masks.z_alpha(term.member - 1) : zero),
								   xb,
								   zb[term.endpoints] ^ (term.member ? masks.z_beta(term.member - 1) : zero),
								   term.value);
			}
		}
		else
		{
			const int c = task.c, d = task.d;
			const Half xca = masks.x_alpha[c] ^ masks.x_alpha[d], xcb = masks.x_beta[c] ^ masks.x_beta[d];
			const Half zca = masks.z_alpha(c) ^ masks.z_alpha(d), zcb = masks.z_beta(c) ^ masks.z_beta(d);
			const Half pca	  = masks.prefix_alpha[c] ^ masks.prefix_alpha[d] ^ masks.z_alpha(c);
			const Half pcb	  = masks.prefix_beta[c] ^ masks.prefix_beta[d] ^ masks.z_beta(c);
			const auto& pairs = plan.pairs[task.pair_class];
			for (const auto packet : tile.packets)
			{
				const auto pair = pairs[task.begin + packet.member];
				const int a = pair.a, b = pair.b;
				const Half xa	   = masks.x_alpha[a] ^ masks.x_alpha[b] ^ xca;
				const Half xb	   = masks.x_beta[a] ^ masks.x_beta[b] ^ xcb;
				const Half za_flip = masks.z_alpha(a) ^ masks.z_alpha(b) ^ zca;
				const Half zb_flip = masks.z_beta(a) ^ masks.z_beta(b) ^ zcb;
				const Half pa	   = masks.prefix_alpha[a] ^ masks.prefix_alpha[b] ^ masks.z_alpha(a) ^ pca;
				const Half pb	   = masks.prefix_beta[a] ^ masks.prefix_beta[b] ^ masks.z_beta(a) ^ pcb;
				std::array<Half, 8> za, zb;
				const T* coefficients = tile.values.data() + value;
				size_t count		  = 0;
				for (unsigned live = packet.mask; live; live &= live - 1)
				{
					const unsigned t = std::countr_zero(live);
					za[count]		 = pa ^ ((t & 1) ? masks.z_alpha(a) : zero) ^ ((t & 2) ? masks.z_alpha(b) : zero)
							  ^ ((t & 4) ? masks.z_alpha(c) : zero);
					zb[count] = pb ^ ((t & 1) ? masks.z_beta(a) : zero) ^ ((t & 2) ? masks.z_beta(b) : zero)
							  ^ ((t & 4) ? masks.z_beta(c) : zero);
					output.write_parts(offset++, xa, za[count], xb, zb[count], coefficients[count]);
					++count;
				}
				value += count;
				// Complementary patterns come in reverse order in the upper half.
				while (count)
				{
					--count;
					output.write_parts(offset++, xa, za[count] ^ za_flip, xb, zb[count] ^ zb_flip, coefficients[count]);
				}
			}
		}
	}

	template <Mapping Map, SpinOrder Order, class Half, class T, bool Symmetric>
	HamResult<T> generate(T energy,
						  const T* h1,
						  const T* h2,
						  int n,
						  double tol,
						  bool verbose,
						  const LinearEncoding* encoding = nullptr)
	{
		using Clock		 = std::chrono::steady_clock;
		const auto start = Clock::now();
		const int q		 = 2 * n;
		const auto plan	 = make_plan<Order>(n);
		const Integrals<Order, T, Symmetric> input(h1, h2, n, tol);
		std::vector<T> diagonal(q + 1), constants(q);
		parallel_for(q,
					 [&](size_t index)
					 {
						 const int i = int(index);
						 T row{};
						 for (int j = 0; j < q; ++j)
							 if (i != j)
								 row += input.pair(std::min(i, j), std::max(i, j), std::min(i, j), std::max(i, j));
						 const T h		 = input.one(i, i);
						 diagonal[i + 1] = -T(0.5) * h - T(0.25) * row;
						 constants[i]	 = T(0.5) * h + T(0.125) * row;
					 });
		diagonal[0] = std::abs(energy) > tol ? energy : T{};
		for (const T c : constants)
			diagonal[0] += c;
		const Masks<Map, Order, Half> masks(n, encoding);
		const auto planned = Clock::now();

		std::vector<TileResult<T>> tiles(plan.tasks.size());
		std::vector<size_t> offsets(tiles.size() + 1, 0), work(tiles.size() + 1, 0);
		for (size_t i = 0; i < tiles.size(); ++i)
			work[i + 1] =
				work[i] + (plan.tasks[i].kind == Kind::two ? size_t(q) : plan.tasks[i].end - plan.tasks[i].begin);
		std::unique_ptr<Output<Order, Half, T>> output;
		std::exception_ptr error;
		std::atomic<bool> failed{ false };
		size_t coefficient_bytes = 0, packet_bytes = 0, arena_bytes = 0, arena_slabs = 0;
		auto accumulated = planned, allocated = planned;
		// One persistent team owns contiguous weighted ranges in both passes.
		// Prefix offsets preserve generation order independently of the team.
#pragma omp parallel reduction(+ : arena_bytes, arena_slabs)
		{
			Storage<T> storage;
			Scratch<T> scratch;
			const size_t worker = omp_get_thread_num(), workers = omp_get_num_threads();
			const auto boundary = [&](size_t t)
			{
				return t == workers
						 ? tiles.size()
						 : size_t(std::lower_bound(work.begin(), work.end(), work.back() * t / workers) - work.begin());
			};
			const size_t begin = boundary(worker), end = boundary(worker + 1);
			const auto capture = [&]
			{
#pragma omp critical(binsim_ham_error)
				{
					if (!error)
						error = std::current_exception();
				}
				failed.store(true, std::memory_order_relaxed);
			};
			try
			{
				for (size_t i = begin; i < end && !failed.load(std::memory_order_relaxed); ++i)
					evaluate<T, Symmetric>(plan.tasks[i], plan, input, diagonal, q, tol, tiles[i], storage, scratch);
			}
			catch (...)
			{
				capture();
			}
#pragma omp barrier
#pragma omp single
			{
				accumulated = Clock::now();
				if (!failed.load(std::memory_order_relaxed))
				{
					try
					{
						for (size_t i = 0; i < tiles.size(); ++i)
						{
							if (tiles[i].count > std::numeric_limits<size_t>::max() - offsets[i])
								throw std::overflow_error("Hamiltonian v2 output size overflow");
							offsets[i + 1] = offsets[i] + tiles[i].count;
							coefficient_bytes += tiles[i].values.size_bytes();
							packet_bytes += tiles[i].packets.size_bytes();
						}
						output = std::make_unique<Output<Order, Half, T>>(offsets.back());
					}
					catch (...)
					{
						capture();
					}
				}
				allocated = Clock::now();
			}
			if (!failed.load(std::memory_order_relaxed))
			{
				try
				{
					for (size_t i = begin; i < end; ++i)
						write(plan.tasks[i], plan, tiles[i], masks, *output, offsets[i]);
				}
				catch (...)
				{
					capture();
				}
			}
			arena_bytes += storage.packets.reserved_bytes() + storage.values.reserved_bytes();
			arena_slabs += storage.packets.slab_count() + storage.values.slab_count();
			// Each worker releases its slabs after its own final reads.
		}
		if (error)
			std::rethrow_exception(error);
		const auto finished = Clock::now();
		if (verbose)
		{
			const auto seconds = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
			std::printf("[Summary] Engine:                ham\n"
						"[Summary] Mapping:               %s\n"
						"[Summary] Orbital number:       %d\n"
						"[Summary] Number of threads:    %d\n"
						"[Summary] Output task blocks:   %zu\n"
						"[Summary] Number of cs:         %zu\n"
						"[Memory] Compact coefficients:  %zu bytes\n"
						"[Memory] Compact packets:       %zu bytes\n"
						"[Memory] Arena reservation:     %zu bytes\n"
						"[Summary] Arena slabs:          %zu\n"
						"[Time] Planning:      %.6f seconds\n"
						"[Time] Coefficients:  %.6f seconds\n"
						"[Time] Allocation:    %.6f seconds\n"
						"[Time] Writing:       %.6f seconds\n"
						"[Time] Total:         %.6f seconds\n",
						mapping_name(Map),
						n,
						omp_get_max_threads(),
						plan.tasks.size(),
						offsets.back(),
						coefficient_bytes,
						packet_bytes,
						arena_bytes,
						arena_slabs,
						seconds(start, planned),
						seconds(planned, accumulated),
						seconds(accumulated, allocated),
						seconds(allocated, finished),
						seconds(start, finished));
		}
		return output->release();
	}

	// Symmetric requires h1[p,q] = conj(h1[q,p]) and
	// h2[p,q,r,s] = h2[q,p,s,r] = conj(h2[s,r,q,p]) = conj(h2[r,s,p,q]).
	// Generic accepts arbitrary real/complex spatial tensors; real does not
	// imply Hermitian. Tensors use Fortran layout, with h2[p,q,r,s] = (p s | q r).
	template <Mapping Map, class Half, class T, bool Symmetric, int MaxNorb = 256>
	HamResult<T> dispatch_parts(T energy,
								const T* h1,
								const T* h2,
								int n,
								double tol,
								bool verbose,
								const char* spin,
								const LinearEncoding* encoding = nullptr)
	{
		static_assert(Map == Mapping::JW || Map == Mapping::Parity || Map == Mapping::BK || Map == Mapping::Linear);
		static_assert(std::is_same_v<Half, uint64> || std::is_same_v<Half, uint128> || std::is_same_v<Half, uint256>);
		constexpr int width_limit = int(sizeof(Half) * 8);
		if (n <= 0 || n > std::min({ MaxNorb, width_limit, max_modes / 2 }) || !h1 || !h2 || !spin
			|| !std::isfinite(tol) || tol < 0)
			return {};
		if constexpr (Map == Mapping::Linear)
		{
			if (!encoding || encoding->qubits() != 2 * n)
				return {};
		}
		else if (encoding)
			return {};
		try
		{
			if (std::strcmp(spin, "aabb") == 0)
				return generate<Map, SpinOrder::AABB, Half, T, Symmetric>(energy, h1, h2, n, tol, verbose, encoding);
			if (std::strcmp(spin, "abab") == 0)
				return generate<Map, SpinOrder::ABAB, Half, T, Symmetric>(energy, h1, h2, n, tol, verbose, encoding);
		}
		catch (const std::exception& error)
		{
			std::fprintf(stderr, "Hamiltonian construction failed: %s\n", error.what());
		}
		return {};
	}

	// Runtime convenience entry: select one compiled mapping specialization.
	template <class Half, class T, bool Symmetric, int MaxNorb = 256>
	HamResult<T> dispatch_parts(T energy,
								const T* h1,
								const T* h2,
								int n,
								double tol,
								bool verbose,
								const char* spin,
								const char* mapping			   = "jw",
								const LinearEncoding* encoding = nullptr)
	{
		if (!mapping)
			return {};
		if (std::strcmp(mapping, "jw") == 0)
			return dispatch_parts<Mapping::JW, Half, T, Symmetric, MaxNorb>(energy,
																			h1,
																			h2,
																			n,
																			tol,
																			verbose,
																			spin,
																			encoding);
		if (std::strcmp(mapping, "parity") == 0)
			return dispatch_parts<Mapping::Parity, Half, T, Symmetric, MaxNorb>(energy,
																				h1,
																				h2,
																				n,
																				tol,
																				verbose,
																				spin,
																				encoding);
		if (std::strcmp(mapping, "bk") == 0)
			return dispatch_parts<Mapping::BK, Half, T, Symmetric, MaxNorb>(energy,
																			h1,
																			h2,
																			n,
																			tol,
																			verbose,
																			spin,
																			encoding);
		if (std::strcmp(mapping, "linear") == 0)
			return dispatch_parts<Mapping::Linear, Half, T, Symmetric, MaxNorb>(energy,
																				h1,
																				h2,
																				n,
																				tol,
																				verbose,
																				spin,
																				encoding);
		return {};
	}

	// Compile-time mapping with automatic width for each packed component.
	template <Mapping Map, class T, bool Symmetric>
	HamResult<T> dispatch(T energy,
						  const T* h1,
						  const T* h2,
						  int n,
						  double tol,
						  bool verbose,
						  const char* spin,
						  const LinearEncoding* encoding = nullptr)
	{
		switch (mask_bits(n))
		{
			case 64: return dispatch_parts<Map, uint64, T, Symmetric>(energy, h1, h2, n, tol, verbose, spin, encoding);
			case 128:
				return dispatch_parts<Map, uint128, T, Symmetric>(energy, h1, h2, n, tol, verbose, spin, encoding);
			case 256:
				return dispatch_parts<Map, uint256, T, Symmetric>(energy, h1, h2, n, tol, verbose, spin, encoding);
			default: return {};
		}
	}

	// Preserve the string interface, including the default JW mapping.
	template <class T, bool Symmetric>
	HamResult<T> dispatch(T energy,
						  const T* h1,
						  const T* h2,
						  int n,
						  double tol,
						  bool verbose,
						  const char* spin,
						  const char* mapping			 = "jw",
						  const LinearEncoding* encoding = nullptr)
	{
		if (!mapping)
			return {};
		if (std::strcmp(mapping, "jw") == 0)
			return dispatch<Mapping::JW, T, Symmetric>(energy, h1, h2, n, tol, verbose, spin, encoding);
		if (std::strcmp(mapping, "parity") == 0)
			return dispatch<Mapping::Parity, T, Symmetric>(energy, h1, h2, n, tol, verbose, spin, encoding);
		if (std::strcmp(mapping, "bk") == 0)
			return dispatch<Mapping::BK, T, Symmetric>(energy, h1, h2, n, tol, verbose, spin, encoding);
		if (std::strcmp(mapping, "linear") == 0)
			return dispatch<Mapping::Linear, T, Symmetric>(energy, h1, h2, n, tol, verbose, spin, encoding);
		return {};
	}
}
