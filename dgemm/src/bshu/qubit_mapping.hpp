#pragma once
#include "base.hpp"
#include "ham.hpp"
#include <string_view>

inline ham::Mapping qubit_mapping(std::string_view name)
{
	if (name == "jw")
		return ham::Mapping::JW;
	if (name == "parity")
		return ham::Mapping::Parity;
	if (name == "bk")
		return ham::Mapping::BK;
	throw std::runtime_error("qubit mapping must be jw, parity or bk");
}

inline ham::Mapping qubit_mapping(int32_t code)
{
	require(code >= 0 && code <= 2, "invalid qubit mapping code");
	return static_cast<ham::Mapping>(code);
}

// The compact basis is {|A n>}, indexed by physical alpha/beta occupations n.
// Encoded bits may mix spins. Particle counts and symmetry labels always apply
// to n, never to the popcount or spin split of b = A n.
class QubitMapping
{
  public:
	ham::Mapping kind = ham::Mapping::JW;

	QubitMapping() = default;

	QubitMapping(int norb, const std::string& order, ham::Mapping mapping = ham::Mapping::JW)
		: kind(mapping),
		  n(norb),
		  aabb(order == "aabb")
	{
		require(n > 0 && n <= max_orbitals && (order == "aabb" || order == "abab"),
				"invalid qubit mapping dimensions/order");
		qubit_mapping(int32_t(kind));
		if (kind == ham::Mapping::JW)
			return;
		if (aabb)
			initialize<SpinOrder::AABB>();
		else
			initialize<SpinOrder::ABAB>();
	}

	const char* name() const
	{
		return ham::mapping_name(kind);
	}

	QubitMask join(Mask alpha, Mask beta) const
	{
		if (aabb)
			return join_aabb(alpha, beta, n);
		return uzip_even_bit_bmi2(alpha) | uzip_odd_bit_bmi2(beta);
	}

	std::pair<Mask, Mask> split(QubitMask bits) const
	{
		if (aabb)
			return { split_spin<SpinOrder::AABB>(bits, 0, n), split_spin<SpinOrder::AABB>(bits, 1, n) };
		return { split_spin<SpinOrder::ABAB>(bits, 0, n), split_spin<SpinOrder::ABAB>(bits, 1, n) };
	}

	QubitMask encode(QubitMask occupation) const
	{
		require((occupation >> (2 * n)) == QubitMask{}, "occupation exceeds the qubit register");
		if (kind == ham::Mapping::JW)
			return occupation;
		QubitMask bits{};
		for (int i = 0; i < 2 * n; ++i)
			if ((occupation & (get_one<QubitMask>() << i)) != QubitMask{})
				bits = bits ^ xs[i];
		return bits;
	}

	QubitMask decode(QubitMask bits) const
	{
		require((bits >> (2 * n)) == QubitMask{}, "encoded state exceeds the qubit register");
		if (kind == ham::Mapping::JW)
			return bits;
		QubitMask occupation{};
		for (int i = 0; i < 2 * n; ++i)
			if (popcnt(bits & zs[i]) & 1)
				occupation = occupation | (get_one<QubitMask>() << i);
		return occupation;
	}

	QubitMask x(int mode) const
	{
		return kind == ham::Mapping::JW ? get_one<QubitMask>() << mode : xs.at(mode);
	}

	QubitMask z(int mode) const
	{
		return kind == ham::Mapping::JW ? get_one<QubitMask>() << mode : zs.at(mode);
	}

	// X^x Z^z |A n> = (-1)^(z.A n) |A(n xor A^{-1}x)>.
	// Compile this action once into the physical-axis coordinates used by the
	// factorized kernels. No dense state permutation or extra state vector is needed.
	Pauli<QubitMask> coordinates(const Pauli<QubitMask>& encoded) const
	{
		if (kind == ham::Mapping::JW)
			return encoded;
		QubitMask phase{};
		for (int i = 0; i < 2 * n; ++i)
			if (popcnt(encoded.z & xs[i]) & 1)
				phase = phase | (get_one<QubitMask>() << i);
		return { phase, decode(encoded.x) };
	}

  private:
	static uint128 join_aabb(uint64 alpha, uint64 beta, int n)
	{
		return uint128(alpha) | (uint128(beta) << n);
	}

	static uint256 join_aabb(uint128 alpha, uint128 beta, int n)
	{
		return uint256{ alpha, 0 } | (uint256{ beta, 0 } << n);
	}

	template <ham::Mapping Map, SpinOrder Order>
	void initialize_masks()
	{
		const ham::Masks<Map, Order, Mask> masks(n);
		xs.resize(2 * n);
		zs.resize(2 * n);
		for (int i = 0; i < 2 * n; ++i)
		{
			xs[i] = join(masks.x_alpha[i], masks.x_beta[i]);
			zs[i] = join(masks.z_alpha(i), masks.z_beta(i));
		}
	}

	template <SpinOrder Order>
	void initialize()
	{
		if (kind == ham::Mapping::Parity)
			initialize_masks<ham::Mapping::Parity, Order>();
		else
			initialize_masks<ham::Mapping::BK, Order>();
	}

	int n	  = 0;
	bool aabb = true;
	std::vector<QubitMask> xs, zs;
};
