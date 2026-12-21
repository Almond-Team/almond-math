#pragma once
#include "almond/math/fields/section.hpp"
#include "almond/math/geometry/affine_frame.hpp"
#include "almond/math/interpolation/catmull_rom.hpp"
#include "almond/math/linalg/rotation.hpp"

namespace almond::math::interpolation
{
	template <detail::SupportedCoefficient T, class F, std::size_t N>
	[[nodiscard]] auto blend(geometry::Point<T, F, N> a, geometry::Point<T, F, N> b, T t)
	{
		return geometry::affine_combination(std::array{a, b}, std::array{1 - t, t});
	}
	template <detail::SupportedCoefficient T, class F, std::size_t N>
	[[nodiscard]] auto blend(const linalg::Vec<T, N, F>& a, const linalg::Vec<T, N, F>& b, T t)
		-> Result<linalg::Vec<T, N, F>>
	{
		if (!detail::finite(a) || !detail::finite(b) || !std::isfinite(t))
			return std::unexpected(NumericError::non_finite);
		auto v = linalg::mix(a, b, t);
		if (!detail::finite(v))
			return std::unexpected(NumericError::out_of_range);
		return v;
	}
	template <detail::SupportedCoefficient T, class F, std::size_t N>
	[[nodiscard]] auto blend(geometry::UnitDirection<T, F, N> a, geometry::UnitDirection<T, F, N> b, T t)
		-> Result<geometry::UnitDirection<T, F, N>>
	{
		if (!(t >= 0 && t <= 1))
			return std::unexpected(NumericError::invalid_argument);
		if (t == 0 || t == 1)
			return t == 0 ? a : b;
		auto x = a.direction().coordinates(), y = b.direction().coordinates();
		const T c = std::clamp(linalg::dot(x, y), T{-1}, T{1});
		auto normal = y - scale(x, c);
		const T s = linalg::length(normal);
		if (s <= 8 * std::numeric_limits<T>::epsilon())
		{
			if (c < 0)
				return std::unexpected(NumericError::branch_cut);
			return a;
		}
		auto angle = t * std::atan2(s, c);
		return geometry::UnitDirection<T, F, N>::make(
			geometry::Direction<T, F, N>{scale(x, std::cos(angle)) + scale(normal, std::sin(angle) / s)});
	}
	template <class C>
	using TangentSection = fields::Section<C, fields::Tangent<C>>;
	template <class C, class Transport = std::nullptr_t>
	[[nodiscard]] auto blend(const TangentSection<C>& a, const TangentSection<C>& b, typename C::Scalar t,
	                         Transport transport = nullptr) -> Result<TangentSection<C>>
	{
		auto other = b;
		if (a.anchor != b.anchor)
		{
			if constexpr (std::same_as<Transport, std::nullptr_t>)
				return std::unexpected(NumericError::wrong_component);
			else
			{
				auto mapped = transport(b, a.anchor);
				if (!mapped)
					return std::unexpected(mapped.error());
				if (mapped->anchor != a.anchor)
					return std::unexpected(NumericError::wrong_component);
				other = *mapped;
			}
		}
		auto value = blend(a.value, other.value, t);
		if (!value)
			return std::unexpected(value.error());
		return TangentSection<C>{a.anchor, *value};
	}
	template <detail::SupportedCoefficient T, class F = void>
	struct CameraKey
	{
		geometry::Point<T, F> position;
		linalg::UnitQuat<T, F> rotation;
		T focus;
	};
	template <detail::SupportedCoefficient T, class F>
	[[nodiscard]] auto camera(const std::array<CameraKey<T, F>, 4>& keys, T t,
	                          Parameterization mode = Parameterization::uniform) -> Result<CameraKey<T, F>>
	{
		const auto& [a, b, c, d] = keys;
		auto position = catmull_rom(a.position, b.position, c.position, d.position, t, mode);
		auto rotation = linalg::squad(a.rotation, b.rotation, c.rotation, d.rotation, t);
		auto focus = geometry::monotone_cubic(a.focus, b.focus, c.focus, d.focus, t);
		if (!position || !rotation || !focus)
			return std::unexpected(!position ? position.error() : !rotation ? rotation.error() : focus.error());
		return CameraKey<T, F>{position->point, *rotation, *focus};
	}

	template <detail::SupportedCoefficient T, class F, std::size_t N>
	[[nodiscard]] auto tangent(const linalg::Vec<T, N, F>& velocity)
	{
		return geometry::UnitDirection<T, F, N>::make(geometry::Direction<T, F, N>{velocity});
	}
	template <detail::SupportedCoefficient T, class F, std::size_t N>
	[[nodiscard]] auto curvature(const linalg::Vec<T, N, F>& velocity, const linalg::Vec<T, N, F>& acceleration)
		-> Result<T>
	{
		auto axis = linalg::try_normalize(velocity);
		if (!axis)
			return std::unexpected(axis.error());
		if (!detail::finite(acceleration))
			return std::unexpected(NumericError::non_finite);
		const auto speed = linalg::length(velocity);
		if (!std::isfinite(speed))
			return std::unexpected(NumericError::out_of_range);
		auto perpendicular = acceleration - scale(*axis, linalg::dot(*axis, acceleration));
		T k = linalg::length(perpendicular) / speed / speed;
		if (!std::isfinite(k))
			return std::unexpected(NumericError::out_of_range);
		return k;
	}
} // namespace almond::math::interpolation
