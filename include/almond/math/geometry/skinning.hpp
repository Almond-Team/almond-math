#pragma once
#include "almond/math/geometry/blending.hpp"
#include "almond/math/geometry/skin_palette.hpp"
namespace almond::math::geometry
{
	namespace blending
	{
		/// Round each decision separately even when the caller enables floating point contraction.
		template <typename T>
		[[nodiscard]] auto ordered_dot(const linalg::Vec4<T>& a, const linalg::Vec4<T>& b) noexcept -> T
		{
			volatile T p0 = a[0] * b[0], p1 = a[1] * b[1], p2 = a[2] * b[2], p3 = a[3] * b[3];
			volatile T s = p0 + p1, t = s + p2;
			return t + p3;
		}
		template <typename T>
		[[nodiscard]] auto flip(const linalg::Quat<T>& reference, const linalg::Quat<T>& q) noexcept -> bool
		{
			const auto& a = reference.coefficients();
			const auto& b = q.coefficients();
			const T dot = ordered_dot(a, b);
			if (dot != 0)
				return dot < 0;
			for (std::size_t i = 1; i <= 3; ++i)
			{
				auto j = i % 3 + 1, k = j % 3 + 1;
				T c = ordered_dot(linalg::make_vec(a[0], -a[i], -a[j], a[k]), linalg::make_vec(b[i], b[0], b[k], b[j]));
				if (c != 0)
					return c < 0;
			}
			return false;
		}
		template <typename T>
		[[nodiscard]] auto normalize_pair(linalg::Quat<T> a, linalg::Quat<T> b) noexcept
			-> std::expected<numbers::DualQuat<T>, NumericError>
		{
			T n = linalg::norm(a);
			if (!std::isfinite(n) || !linalg::is_finite(b))
				return std::unexpected(NumericError::non_finite);
			if (n < 64 * std::numeric_limits<T>::epsilon())
				return std::unexpected(NumericError::zero_length);
			auto q = a * (T{1} / n), d = b * (T{1} / n);
			d = d - q * linalg::dot(q.coefficients(), d.coefficients());
			return numbers::checked_result(numbers::DualQuat<T>{q, d});
		}
		/// The four pairs must come from validated bones.
		template <typename T, typename Read>
		[[nodiscard]] auto blend(std::array<T, 4> weights, Read read) noexcept
			-> std::expected<numbers::DualQuat<T>, NumericError>
		{
			auto pivot = normalize_weights(weights);
			if (!pivot)
				return std::unexpected(pivot.error());
			auto ref = read(*pivot).real;
			linalg::Quat<T> a{0, 0, 0, 0}, b{0, 0, 0, 0};
			for (std::size_t i = 0; i < 4; ++i)
			{
				if (weights.at(i) == 0)
					continue;
				const auto& q = read(i);
				T w = flip(ref, q.real) ? -weights.at(i) : weights.at(i);
				a = a + q.real * w;
				b = b + q.imaginary * w;
			}
			return normalize_pair(a, b);
		}
	} // namespace blending
	template <typename T, typename A, typename B>
	[[nodiscard]] auto dqs4(const std::array<SkinBone<T, A, B>, 4>& bones,
	                        std::array<std::type_identity_t<T>, 4> weights) noexcept
		-> std::expected<Rigid<T, A, B>, NumericError>
	{
		auto pair = blending::blend(weights,
		                            [&](std::size_t i) -> const auto&
		                            {
										return bones.at(i).pair();
									});
		if (!pair)
			return std::unexpected(pair.error());
		return try_rigid<A, B>(*pair);
	}
	template <typename T, typename A, typename B>
	[[nodiscard]] auto transform_normal(const Rigid<T, A, B>& map, Normal<T, A> n) noexcept -> Normal<T, B>
	{
		return Normal<T, B>{linalg::rotate(map.rotation, n.coordinates())};
	}
	template <typename T, typename A, typename B>
	[[nodiscard]] auto transform_direction(const Rigid<T, A, B>& map, Direction<T, A> v) noexcept -> Direction<T, B>
	{
		return Direction<T, B>{linalg::rotate(map.rotation, v.coordinates())};
	}
} // namespace almond::math::geometry
