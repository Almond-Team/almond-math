#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <numeric>
#include <span>

#include "almond/math/core/coefficient_traits.hpp"
#include "almond/math/core/element.hpp"
#include "almond/math/core/space.hpp"

namespace almond::math::linalg
{
	template <detail::SupportedCoefficient T, std::size_t Dimension, typename Tag = void>
	using Vec = Element<VectorSpace<Dimension, Tag>, T>;

	template <detail::SupportedCoefficient T = float, typename Tag = void>
	using Vec2 = Vec<T, 2, Tag>;

	template <detail::SupportedCoefficient T = float, typename Tag = void>
	using Vec3 = Vec<T, 3, Tag>;

	template <detail::SupportedCoefficient T = float, typename Tag = void>
	using Vec4 = Vec<T, 4, Tag>;

	/// Constructs the ordered coefficients of a vector.
	template <detail::SupportedCoefficient T, typename Tag = void, typename... Components>
	requires((std::same_as<T, Components> && ...))
	[[nodiscard]] constexpr auto make_vec(T first, Components... rest) noexcept -> Vec<T, 1 + sizeof...(rest), Tag>
	{
		const std::array values{first, rest...};
		Vec<T, 1 + sizeof...(rest), Tag> result;
		std::ranges::copy(values, result.coefficients().data());
		return result;
	}

	/// Uses the Euclidean metric in the space's ordered orthonormal basis.
	template <typename Space, detail::SupportedCoefficient T>
	requires detail::is_vector_space<Space>
	[[nodiscard]] constexpr auto dot(const Element<Space, T>& lhs, const Element<Space, T>& rhs) noexcept -> T
	{
		const auto left = std::span{lhs.coefficients().data(), space_traits<Space>::dimension};
		const auto right = std::span{rhs.coefficients().data(), space_traits<Space>::dimension};
		return std::inner_product(left.begin(), left.end(), right.begin(), coefficient_traits<T>::zero());
	}
	/// Uses the orientation of the ordered three-dimensional basis.
	template <detail::SupportedCoefficient T, typename Tag>
	[[nodiscard]] constexpr auto cross(const Vec3<T, Tag>& lhs, const Vec3<T, Tag>& rhs) noexcept -> Vec3<T, Tag>
	{
		// All operands have exactly three coefficients.
		// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		return make_vec<T, Tag>((lhs[1] * rhs[2]) - (lhs[2] * rhs[1]), (lhs[2] * rhs[0]) - (lhs[0] * rhs[2]),
		                        (lhs[0] * rhs[1]) - (lhs[1] * rhs[0]));
		// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
	}
} // namespace almond::math::linalg
