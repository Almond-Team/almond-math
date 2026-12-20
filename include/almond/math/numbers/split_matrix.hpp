#pragma once
#include "almond/math/linalg/matrix_ops.hpp"
#include "almond/math/linalg/vector_ops.hpp"
#include "almond/math/numbers/split_quaternion.hpp"
namespace almond::math::numbers
{
	template <detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto split_matrix(const Extension<T, 1>& x) noexcept -> linalg::Mat2<T>
	{
		linalg::Mat2<T> m;
		m(0, 0) = m(1, 1) = x.real;
		m(0, 1) = m(1, 0) = x.imaginary;
		return m;
	}
	template <typename T>
	[[nodiscard]] constexpr auto split_matrix(const SplitQuat<T>& x) noexcept -> linalg::Mat2<T>
	{
		const auto& q = x.coefficients();
		linalg::Mat2<T> m;
		m(0, 0) = q[0] + q[2];
		m(1, 1) = q[0] - q[2];
		m(0, 1) = q[3] - q[1];
		m(1, 0) = q[3] + q[1];
		return m;
	}
	template <typename T>
	[[nodiscard]] auto split_complex_from(const linalg::Mat2<T>& m) noexcept
		-> std::expected<SplitComplex<T>, NumericError>
	{
		if (!detail::finite(m))
			return std::unexpected(NumericError::non_finite);
		if (m(0, 0) != m(1, 1) || m(1, 0) != m(0, 1))
			return std::unexpected(NumericError::invalid_argument);
		return SplitComplex<T>{m(0, 0), m(1, 0)};
	}
	template <typename T>
	[[nodiscard]] auto split_quat_from(const linalg::Mat2<T>& m) noexcept -> std::expected<SplitQuat<T>, NumericError>
	{
		if (!detail::finite(m))
			return std::unexpected(NumericError::non_finite);
		return SplitQuat<T>{std::midpoint(m(0, 0), m(1, 1)), std::midpoint(m(1, 0), -m(0, 1)),
		                    std::midpoint(m(0, 0), -m(1, 1)), std::midpoint(m(1, 0), m(0, 1))};
	}
} // namespace almond::math::numbers
