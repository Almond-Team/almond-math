#include <cmath>
#include <smooth/polynomial/basis.hpp>
#include <span>

#include "almond/math/polynomial.hpp"

namespace
{
	using namespace almond::math::polynomial;
	template <Basis B, std::size_t D>
	auto check() -> bool
	{
		constexpr auto mode =
			B == Basis::bernstein ? smooth::PolynomialBasis::Bernstein : smooth::PolynomialBasis::Chebyshev1st;
		constexpr auto basis = smooth::polynomial_basis<mode, D, double>();
		Polynomial<double, D, B> p;
		if constexpr (B == Basis::chebyshev)
			p.domain.lower = -1;
		for (std::size_t j = 0; j <= D; ++j)
		{
			p[j] = 1;
			auto powers = convert<Basis::power>(p);
			if (!powers)
				return false;
			for (std::size_t i = 0; i <= D; ++i)
				if (std::abs((*powers)[i] - basis[i][j]) > 1.e-12)
					return false;
			p[j] = 0;
		}
		return true;
	}
} // namespace
auto polynomial_smooth() -> bool
{
	return check<Basis::bernstein, 2>() && check<Basis::bernstein, 4>() && check<Basis::chebyshev, 2>() &&
	       check<Basis::chebyshev, 4>();
}
