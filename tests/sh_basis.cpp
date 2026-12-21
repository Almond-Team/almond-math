#include <vector>

#include "cases/harmonics.hpp"
#include "harmonic_cases.hpp"
namespace almond::math::tests
{
	auto sh_basis() -> bool
	{
		using namespace cases::harmonics;
		static_assert(sh::size(0) == 1 && sh::size(3) == 16 && sh::index(3, 3) == 15 && sh::index(3, -3) == 9 &&
		              !sh::index(3, -4) && !sh::size(SIZE_MAX));
		std::array<double, 16> b{};
		if (sh::basis(3, D{}, b) || sh::low_basis(D{}) || sh::basis(4, directions[0], b))
			return false;
		for (auto d : directions)
		{
			const auto explicit_basis = sh::low_basis(d).value();
			if (!sh::basis(3, d, b))
				return false;
			for (int l = 0; l <= 3; ++l)
				for (int m = -l; m <= l; ++m)
				{
					const auto i = *sh::index(static_cast<unsigned>(l), m);
					const auto expected = reference(d, static_cast<unsigned>(l), m);
					if (std::abs(b[i] - expected) > 1e-13 || std::abs(explicit_basis[i] - expected) > 1e-13)
						return false;
				}
		}
		constexpr unsigned L = 256;
		std::vector<double> high(*sh::size(L));
		for (auto d : directions)
		{
			if (!sh::basis(L, d, high))
				return false;
			for (unsigned l = 0; l <= L; ++l)
			{
				double sum = 0;
				for (unsigned i = l * l; i < (l + 1) * (l + 1); ++i)
					sum += high[i] * high[i];
				if (!std::isfinite(sum) || std::abs(sum * 4 * std::numbers::pi / (2 * l + 1) - 1) > 1e-10)
					return false;
			}
		}
		return true;
	}
} // namespace almond::math::tests
