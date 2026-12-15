#pragma once

#include <algorithm>
#include <cmath>
#include <expected>

#include "almond/math/ga/pga3/incidence.hpp"
#include "almond/math/geometry/affine.hpp"
#include "almond/math/geometry/rigid_motion.hpp"

namespace almond::math::ga::pga3
{
	template <almond::math::detail::SupportedCoefficient T = float, typename From = void, typename To = From>
	class Motor
	{
	public:
		using Coefficients = SparseMV<Pga3<From>, T, 0, 3, 5, 6, 9, 10, 12, 15>;

		[[nodiscard]] static auto make(geometry::Rigid<T, From, To> transform) noexcept
			-> std::expected<Motor, NumericError>
		{
			if (!almond::math::detail::finite(transform.translation.coordinates()))
			{
				return std::unexpected(NumericError::non_finite);
			}
			const Motor motor{transform};
			const auto values = motor.coefficients();
			if (!std::ranges::all_of(values.coefficients(),
			                         [](T coefficient)
			                         {
										 return std::isfinite(coefficient);
									 }))
			{
				return std::unexpected(NumericError::out_of_range);
			}
			return motor;
		}

		[[nodiscard]] constexpr auto coefficients() const noexcept -> Coefficients
		{
			const auto q = transform_.rotation.raw();
			const auto axis = q.imaginary();
			const auto& offset = transform_.translation.coordinates();
			// A translator uses 1 - (tx e01 + ty e02 + tz e03)/2 in this basis.
			// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			const SparseMV<Pga3<From>, T, 0, 3, 5, 9> translation{
				{T{1}, -offset[0] / T{2}, -offset[1] / T{2}, -offset[2] / T{2}}};
			const SparseMV<Pga3<From>, T, 0, 6, 10, 12> rotation{{q.real(), -axis[2], axis[1], -axis[0]}};
			// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			return geometric_product(translation, rotation);
		}

		[[nodiscard]] constexpr auto to_rigid() const noexcept -> geometry::Rigid<T, From, To>
		{
			return transform_;
		}

	private:
		explicit constexpr Motor(geometry::Rigid<T, From, To> transform) noexcept : transform_{transform} {}
		geometry::Rigid<T, From, To> transform_;
	};

	template <almond::math::detail::SupportedCoefficient T, typename From, typename Middle, typename To>
	[[nodiscard]] auto compose(const Motor<T, Middle, To>& after, const Motor<T, From, Middle>& before) noexcept
		-> std::expected<Motor<T, From, To>, NumericError>
	{
		return Motor<T, From, To>::make(geometry::compose(after.to_rigid(), before.to_rigid()));
	}

	template <almond::math::detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto apply(const Motor<T, From, To>& motor, const Point<T, From>& point) noexcept
		-> std::expected<Point<T, To>, NumericError>
	{
		const auto rigid = motor.to_rigid();
		const auto numerator =
			linalg::rotate(rigid.rotation, point.numerator()) + scale(rigid.translation.coordinates(), point.weight());
		return Point<T, To>::make(numerator, point.weight());
	}

	template <almond::math::detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto apply(const Motor<T, From, To>& motor, const Plane<T, From>& plane) noexcept
		-> std::expected<Plane<T, To>, NumericError>
	{
		const auto rigid = motor.to_rigid();
		const auto normal = geometry::Normal<T, To>{linalg::rotate(rigid.rotation, plane.normal().coordinates())};
		return Plane<T, To>::make(normal, plane.offset() - geometry::pair(normal, rigid.translation));
	}

	template <almond::math::detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto apply(const Motor<T, From, To>& motor, const Line<T, From>& line) noexcept
		-> std::expected<Line<T, To>, NumericError>
	{
		const auto coefficients = motor.coefficients();
		const auto image =
			geometric_product(geometric_product(coefficients, line.coefficients()), reverse(coefficients));
		const auto bivector = grade<2>(image);
		return Line<T, To>::from_coefficients(typename Line<T, To>::Coefficients{bivector.coefficients()});
	}

	template <almond::math::detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto sclerp(const Motor<T, From, To>& start, const Motor<T, From, To>& end,
	                          std::type_identity_t<T> parameter) noexcept
		-> std::expected<Motor<T, From, To>, NumericError>
	{
		return geometry::sclerp(start.to_rigid(), end.to_rigid(), parameter)
		    .and_then(
				[](auto pose)
				{
					return Motor<T, From, To>::make(pose);
				});
	}
} // namespace almond::math::ga::pga3
