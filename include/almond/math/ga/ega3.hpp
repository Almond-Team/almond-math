#pragma once

#include <expected>

#include "almond/math/ga/sparse.hpp"
#include "almond/math/geometry/roles.hpp"
#include "almond/math/linalg/rotation.hpp"

namespace almond::math::ga::ega3
{
	template <almond::math::detail::SupportedCoefficient T = float, typename Frame = void>
	using Vector = SparseMV<Ega3<Frame>, T, 1, 2, 4>;
	template <almond::math::detail::SupportedCoefficient T = float, typename Frame = void>
	using Bivector = SparseMV<Ega3<Frame>, T, 3, 5, 6>;
	template <almond::math::detail::SupportedCoefficient T = float, typename Frame = void>
	using Even = SparseMV<Ega3<Frame>, T, 0, 3, 5, 6>;

	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] constexpr auto from_vector(const linalg::Vec3<T, Frame>& value) noexcept -> Vector<T, Frame>
	{
		// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		return Vector<T, Frame>{{value[0], value[1], value[2]}};
	}

	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] constexpr auto to_vector(const Vector<T, Frame>& value) noexcept -> linalg::Vec3<T, Frame>
	{
		return linalg::make_vec<T, Frame>(value.coefficient(1), value.coefficient(2), value.coefficient(4));
	}

	template <almond::math::detail::SupportedCoefficient T = float, typename From = void, typename To = From>
	class Rotor
	{
	public:
		explicit constexpr Rotor(linalg::UnitQuat<T, From, To> rotation) noexcept : rotation_{rotation} {}

		/// The quaternion basis (i, j, k) corresponds to (-e23, +e13, -e12).
		[[nodiscard]] constexpr auto coefficients() const noexcept -> Even<T, From>
		{
			const auto axis = rotation_.raw().imaginary();
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			return Even<T, From>{{rotation_.raw().real(), -axis[2], axis[1], -axis[0]}};
		}

		[[nodiscard]] static auto from_coefficients(const Even<T, From>& value) noexcept
			-> std::expected<Rotor, NumericError>
		{
			const auto raw = linalg::Quat<T>{value.coefficient(0), -value.coefficient(6), value.coefficient(5),
			                                 -value.coefficient(3)};
			return linalg::UnitQuat<T, From, To>::from_quat(raw).transform(
				[](auto unit)
				{
					return Rotor{unit};
				});
		}

		[[nodiscard]] constexpr auto to_quaternion() const noexcept -> linalg::UnitQuat<T, From, To>
		{
			return rotation_;
		}

	private:
		linalg::UnitQuat<T, From, To> rotation_;
	};

	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto rotation_between(geometry::Direction<T, Frame> first,
	                                    geometry::Direction<T, Frame> second) noexcept
		-> std::expected<Rotor<T, Frame>, NumericError>
	{
		return linalg::rotation_between(first.coordinates(), second.coordinates())
		    .transform(
				[](const auto& rotation)
				{
					return Rotor<T, Frame>{rotation};
				});
	}

	template <almond::math::detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] constexpr auto apply(const Rotor<T, From, To>& rotor, const Vector<T, From>& value) noexcept
		-> Vector<T, To>
	{
		return from_vector(linalg::rotate(rotor.to_quaternion(), to_vector(value)));
	}

	template <almond::math::detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] constexpr auto apply(const Rotor<T, From, To>& rotor, geometry::Direction<T, From> value) noexcept
		-> geometry::Direction<T, To>
	{
		return geometry::Direction<T, To>{linalg::rotate(rotor.to_quaternion(), value.coordinates())};
	}

	template <almond::math::detail::SupportedCoefficient T, typename From, typename Middle, typename To>
	[[nodiscard]] auto compose(const Rotor<T, Middle, To>& after, const Rotor<T, From, Middle>& before) noexcept
		-> Rotor<T, From, To>
	{
		return Rotor<T, From, To>{linalg::compose(after.to_quaternion(), before.to_quaternion())};
	}
} // namespace almond::math::ga::ega3
