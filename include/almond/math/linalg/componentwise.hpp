#pragma once

#include <functional>

#include "almond/math/linalg/matrix.hpp"
#include "almond/math/linalg/vector.hpp"

namespace almond::math::linalg
{
	template <typename Space, detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto hadamard(const Element<Space, T>& lhs, const Element<Space, T>& rhs) noexcept
		-> Element<Space, T>
	{
		return detail::transform_coefficients(std::multiplies<>{}, lhs, rhs);
	}
} // namespace almond::math::linalg
