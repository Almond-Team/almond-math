#pragma once
#include <array>
#include <cstddef>

#include "almond/math/ga/products.hpp"

namespace almond::math::tests::cases
{
	struct SignedBlade
	{
		std::size_t mask;
		int sign;
	};

	template <typename Algebra, typename T, typename N, std::size_t Size, typename Components>
	auto compare_basis(const std::array<N, Size>& basis, const std::array<SignedBlade, Size>& blades,
	                   Components components) -> bool
	{
		const auto embed = [&](const N& x)
		{
			ga::Multivector<Algebra, T> result;
			const auto values = components(x);
			for (std::size_t i = 0; i < Size; ++i)
			{
				auto blade = blades.at(i);
				result.at({blade.mask}) = static_cast<T>(blade.sign) * values.at(i);
			}
			return result;
		};
		for (const auto& a : basis)
		{
			for (const auto& b : basis)
			{
				const auto expected = ga::geometric_product(embed(a), embed(b));
				const auto actual = embed(a * b);
				for (std::size_t i = 0; i < algebra_traits<Algebra>::blade_count; ++i)
				{
					if (actual.at({i}) != expected.at({i}))
						return false;
				}
			}
		}
		return true;
	}
} // namespace almond::math::tests::cases
