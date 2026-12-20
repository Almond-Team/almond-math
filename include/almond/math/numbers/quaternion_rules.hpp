#pragma once

#include "almond/math/linalg/vector.hpp"

namespace almond::math::numbers
{
	template <int Beta>
	requires(Beta == 1 || Beta == -1)
	struct QuaternionAlgebra {};

	namespace quaternion_detail
	{
		/// Ordered basis 1, i, j, ij. The sign of j² also fixes (ij)² and the jk term.
		template <int Beta, typename Q>
		constexpr auto product(const Q& a, const Q& b) noexcept -> Q
		{
			const auto x = a.imaginary();
			const auto y = b.imaginary();
			auto antisymmetric = linalg::cross(x, y);
			auto symmetric = linalg::dot(x, y);
			if constexpr (Beta == 1)
			{
				antisymmetric[0] = -antisymmetric[0];
				symmetric = x[0] * y[0] - (x[1] * y[1] + x[2] * y[2]);
			}
			return {a.real() * b.real() - symmetric, scale(y, a.real()) + scale(x, b.real()) + antisymmetric};
		}

		template <typename Q>
		constexpr auto conjugated(const Q& a) noexcept -> Q
		{
			return {a.real(), -a.imaginary()};
		}

		template <typename Q>
		struct QuaternionCoefficient
		{
			using storage_type = Q;
			static constexpr auto zero() noexcept -> Q
			{
				return {};
			}
			static constexpr auto one() noexcept -> Q
			{
				return {1, 0, 0, 0};
			}
			static constexpr auto conjugate(const Q& x) noexcept -> Q
			{
				return conjugated(x);
			}
		};
	} // namespace quaternion_detail
} // namespace almond::math::numbers
