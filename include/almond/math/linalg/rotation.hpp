#pragma once

#include <cmath>
#include <expected>
#include <numbers>
#include <type_traits>

#include "almond/math/linalg/basis.hpp"
#include "almond/math/linalg/quaternion.hpp"

namespace almond::math::linalg
{
	template <detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto operator+(const Quat<T>& a, const Quat<T>& b) noexcept -> Quat<T>
	{
		return Quat<T>{a.coefficients() + b.coefficients()};
	}

	template <detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto operator-(const Quat<T>& a, const Quat<T>& b) noexcept -> Quat<T>
	{
		return Quat<T>{a.coefficients() - b.coefficients()};
	}

	template <detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto operator-(const Quat<T>& value) noexcept -> Quat<T>
	{
		return Quat<T>{-value.coefficients()};
	}

	template <detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto operator*(const Quat<T>& a, std::type_identity_t<T> factor) noexcept -> Quat<T>
	{
		return Quat<T>{scale(a.coefficients(), factor)};
	}

	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto norm(const Quat<T>& value) noexcept -> T
	{
		return length(value.coefficients());
	}

	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto try_inverse(const Quat<T>& value) noexcept -> std::expected<Quat<T>, NumericError>
	{
		if (!detail::finite(value.coefficients()))
		{
			return std::unexpected(NumericError::non_finite);
		}
		const auto coefficients = std::span{value.coefficients().coefficients().data(), 4};
		const auto maximum = std::abs(std::ranges::max(coefficients, {},
		                                               [](T x)
		                                               {
														   return std::abs(x);
													   }));
		if (maximum == T{})
		{
			return std::unexpected(NumericError::zero_length);
		}
		const auto scaled = value.coefficients() / maximum;
		const auto output = (conjugate(Quat<T>{scaled}).coefficients() / dot(scaled, scaled)) / maximum;
		if (!detail::finite(output))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return Quat<T>{output};
	}

	template <detail::SupportedCoefficient T, typename Tag>
	[[nodiscard]] auto rotation_between(const Vec3<T, Tag>& first, const Vec3<T, Tag>& second) noexcept
		-> std::expected<UnitQuat<T, Tag>, NumericError>
	{
		const auto a = try_normalize(first);
		const auto b = try_normalize(second);
		if (!a || !b)
		{
			return std::unexpected(!a ? a.error() : b.error());
		}
		const auto cross_product = cross(*a, *b);
		const auto sine = length(cross_product);
		const auto cosine = dot(*a, *b);
		if (sine == T{})
		{
			if (cosine >= T{})
			{
				return UnitQuat<T, Tag>::identity();
			}
			const auto axis = try_basis(*a)->tangent;
			return UnitQuat<T, Tag>::from_quat(Quat<T>{T{}, make_vec(axis.at({0}), axis.at({1}), axis.at({2}))});
		}
		return UnitQuat<T, Tag>::from_axis_angle(cross_product, std::atan2(sine, cosine));
	}

	namespace rotation_detail
	{
		template <detail::SupportedCoefficient T>
		[[nodiscard]] constexpr auto canonical(const Quat<T>& q) noexcept -> Quat<T>
		{
			const auto values = std::span{q.coefficients().coefficients().data(), 4};
			for (const auto value : values)
			{
				if (value != T{})
				{
					return value < T{} ? -q : q;
				}
			}
			return q;
		}
	} // namespace rotation_detail

	template <detail::SupportedCoefficient T, typename Tag>
	struct AxisAngle
	{
		Vec3<T, Tag> axis;
		T radians;
	};

	template <detail::SupportedCoefficient T, typename Tag>
	[[nodiscard]] auto axis_angle(const UnitQuat<T, Tag>& rotation) noexcept -> AxisAngle<T, Tag>
	{
		const auto q = rotation_detail::canonical(rotation.raw());
		const auto imaginary = q.imaginary();
		const auto size = length(imaginary);
		if (size == T{})
		{
			return {make_vec<T, Tag>(T{1}, T{}, T{}), T{}};
		}
		return {make_vec<T, Tag>(imaginary.at({0}) / size, imaginary.at({1}) / size, imaginary.at({2}) / size),
		        T{2} * std::atan2(size, q.real())};
	}

	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto same_rotation(const UnitQuat<T, From, To>& a, const UnitQuat<T, From, To>& b,
	                                 std::type_identity_t<T> tolerance) noexcept -> bool
	{
		const auto& left = a.raw().coefficients();
		const auto& right = b.raw().coefficients();
		const auto aligned = dot(left, right) < T{} ? -right : right;
		const auto distance = T{4} * std::atan2(length(left - aligned), length(left + aligned));
		return std::isfinite(tolerance) && tolerance >= T{} && distance <= tolerance;
	}

	/// Extrinsic X, Y, Z in radians. A column vector receives Rz Ry Rx.
	template <detail::SupportedCoefficient T, typename Tag>
	[[nodiscard]] auto from_euler_xyz(const Vec3<T, Tag>& angles) noexcept
		-> std::expected<UnitQuat<T, Tag>, NumericError>
	{
		if (!detail::finite(angles))
		{
			return std::unexpected(NumericError::non_finite);
		}
		const auto x = angles.at({0}) / T{2};
		const auto y = angles.at({1}) / T{2};
		const auto z = angles.at({2}) / T{2};
		const Quat<T> qx{std::cos(x), std::sin(x), T{}, T{}};
		const Quat<T> qy{std::cos(y), T{}, std::sin(y), T{}};
		const Quat<T> qz{std::cos(z), T{}, T{}, std::sin(z)};
		return UnitQuat<T, Tag>::from_quat(hamilton_product(qz, hamilton_product(qy, qx)));
	}

	template <detail::SupportedCoefficient T, typename Tag>
	[[nodiscard]] auto to_euler_xyz(const UnitQuat<T, Tag>& rotation) noexcept -> Vec3<T, Tag>
	{
		const auto matrix = to_matrix(rotation);
		const auto cos_y = std::hypot(matrix(0, 0), matrix(1, 0));
		const auto y = std::atan2(-matrix(2, 0), cos_y);
		if (cos_y <= T{8} * std::numeric_limits<T>::epsilon())
		{
			return make_vec<T, Tag>(std::atan2(-matrix(1, 2), matrix(1, 1)), y, T{});
		}
		return make_vec<T, Tag>(std::atan2(matrix(2, 1), matrix(2, 2)), y, std::atan2(matrix(1, 0), matrix(0, 0)));
	}

	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto nlerp(const UnitQuat<T, From, To>& a, const UnitQuat<T, From, To>& b,
	                         std::type_identity_t<T> parameter) noexcept
		-> std::expected<UnitQuat<T, From, To>, NumericError>
	{
		if (!std::isfinite(parameter))
		{
			return std::unexpected(NumericError::non_finite);
		}
		if (parameter < T{} || parameter > T{1})
		{
			return std::unexpected(NumericError::invalid_argument);
		}
		const auto left = rotation_detail::canonical(a.raw());
		const auto right = rotation_detail::canonical(b.raw());
		const auto aligned = dot(left.coefficients(), right.coefficients()) < T{} ? -right : right;
		return UnitQuat<T, From, To>::from_quat(Quat<T>{mix(left.coefficients(), aligned.coefficients(), parameter)});
	}

	/// Principal rotation vector, expressed in the endomorphism's frame.
	template <detail::SupportedCoefficient T, typename Tag>
	[[nodiscard]] auto log_rotation(const UnitQuat<T, Tag>& rotation) noexcept -> Vec3<T, Tag>
	{
		const auto [axis, angle] = axis_angle(rotation);
		return scale(axis, angle);
	}

	template <detail::SupportedCoefficient T, typename Tag>
	[[nodiscard]] auto exp_rotation(const Vec3<T, Tag>& tangent) noexcept
		-> std::expected<UnitQuat<T, Tag>, NumericError>
	{
		if (!detail::finite(tangent))
		{
			return std::unexpected(NumericError::non_finite);
		}
		const auto angle = length(tangent);
		if (!std::isfinite(angle))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		const auto half = angle / T{2};
		const auto factor = half == T{} ? T{0.5} : (std::sin(half) / half) * T{0.5};
		const auto imaginary = scale(tangent, factor);
		return UnitQuat<T, Tag>::from_quat(
			Quat<T>{std::cos(half), imaginary.at({0}), imaginary.at({1}), imaginary.at({2})});
	}

	/// Interpolates the middle segment of four ordered keys. The parameter is in [0,1].
	template <detail::SupportedCoefficient T, typename Tag>
	[[nodiscard]] auto squad(const UnitQuat<T, Tag>& previous, const UnitQuat<T, Tag>& start,
	                         const UnitQuat<T, Tag>& end, const UnitQuat<T, Tag>& next,
	                         std::type_identity_t<T> parameter) noexcept
		-> std::expected<UnitQuat<T, Tag>, NumericError>
	{
		const auto q0 = *UnitQuat<T, Tag>::from_quat(rotation_detail::canonical(start.raw()));
		const auto q1 = *UnitQuat<T, Tag>::from_quat(rotation_detail::canonical(end.raw()));
		const auto direct = slerp(q0, q1, parameter);
		if (!direct)
		{
			return std::unexpected(direct.error());
		}
		const auto control = [](const UnitQuat<T, Tag>& left, const UnitQuat<T, Tag>& at, const UnitQuat<T, Tag>& right)
		{
			const auto relative_left = compose(inverse(at), left);
			const auto relative_right = compose(inverse(at), right);
			const auto tangent = scale(log_rotation(relative_left) + log_rotation(relative_right), T{-0.25});
			return compose(at, *exp_rotation(tangent));
		};
		const auto a = control(previous, q0, q1);
		const auto b = control(q0, q1, next);
		const auto guide = *slerp(a, b, parameter);
		return slerp(*direct, guide, (T{2} * parameter) * (T{1} - parameter));
	}
} // namespace almond::math::linalg
