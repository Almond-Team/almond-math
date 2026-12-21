#pragma once
#include <array>
#include <cmath>
#include <expected>
#include <numbers>
#include <tuple>

#include "almond/math/core/numeric_error.hpp"
#include "almond/math/linalg/vector.hpp"
namespace almond::math::coordinates
{
	enum class Unit
	{
		length,
		radians,
		dimensionless
	};
	enum class Range
	{
		real,
		nonnegative,
		inclination,
		latitude,
		periodic,
		signed_periodic
	};
	template <class Name, Unit U, Range R = Range::real>
	struct Axis
	{
		using name = Name;
		static constexpr Unit unit = U;
		static constexpr Range range = R;
		template <class T>
		struct Value
		{
			T value;
		};
		template <std::floating_point T>
		static auto canonical(T x) -> std::expected<T, NumericError>
		{
			if (!std::isfinite(x))
				return std::unexpected(NumericError::non_finite);
			constexpr auto pi = std::numbers::pi_v<T>;
			if constexpr (R == Range::periodic || R == Range::signed_periodic)
			{
				x = std::fmod(x, 2 * pi);
				if constexpr (R == Range::periodic)
				{
					if (x < 0)
						x += 2 * pi;
					if (x >= 2 * pi)
						x = 0;
				}
				else
				{
					if (x >= pi)
						x -= 2 * pi;
					else if (x < -pi)
						x += 2 * pi;
				}
			}
			if ((R == Range::nonnegative && x < 0) || (R == Range::inclination && (x < 0 || x > pi)) ||
			    (R == Range::latitude && std::abs(x) > pi / 2))
				return std::unexpected(NumericError::out_of_range);
			return x;
		}
	};
	using Radius = Axis<struct Radial, Unit::length, Range::nonnegative>;
	using Azimuth = Axis<struct Longitude, Unit::radians, Range::periodic>;
	using SignedAzimuth = Axis<Longitude, Unit::radians, Range::signed_periodic>;
	using Latitude = Axis<struct GeographicLatitude, Unit::radians, Range::latitude>;
	template <std::size_t I>
	struct AngleIndex {};
	template <std::size_t I = 0>
	using Inclination = Axis<AngleIndex<I>, Unit::radians, Range::inclination>;
	template <std::size_t I>
	struct CartesianIndex {};
	template <std::size_t I>
	using CartesianAxis = Axis<CartesianIndex<I>, Unit::length>;
	template <std::floating_point T>
	auto inclination(Latitude::Value<T> v) -> std::expected<typename Inclination<>::template Value<T>, NumericError>
	{
		auto a = Latitude::canonical(v.value);
		if (!a)
			return std::unexpected(a.error());
		return Inclination<>::Value<T>{std::numbers::pi_v<T> / 2 - *a};
	}
	namespace axes
	{
		template <class... A>
		inline constexpr bool distinct = true;
		template <class A, class... B>
		inline constexpr bool distinct<A, B...> = (!std::same_as<A, B> && ...) && distinct<B...>;
	} // namespace axes
	template <class Tag, class... Axes>
	requires(sizeof...(Axes) > 0 && axes::distinct<typename Axes::name...>)
	struct Domain
	{
		using tag = Tag;
		static constexpr std::size_t dimension = sizeof...(Axes);
		template <std::size_t I>
		using axis = std::tuple_element_t<I, std::tuple<Axes...>>;
		using Space = VectorSpace<dimension, Domain>;
		template <class T>
		using Parameters = Element<Space, T>;
	};
	template <class D, detail::SupportedCoefficient T = double>
	class Coordinates;
	template <class Tag, class... A, detail::SupportedCoefficient T>
	class Coordinates<Domain<Tag, A...>, T>
	{
	public:
		using domain_type = Domain<Tag, A...>;
		using Parameters = typename domain_type::template Parameters<T>;
		[[nodiscard]] static auto make(typename A::template Value<T>... values)
			-> std::expected<Coordinates, NumericError>
		{
			return from_components(linalg::make_vec<T, domain_type>(values.value...));
		}
		[[nodiscard]] static auto from_components(Parameters p) -> std::expected<Coordinates, NumericError>
		{
			std::size_t i = 0;
			const std::array checked{A::canonical(p[i++])...};
			i = 0;
			for (auto value : checked)
			{
				if (!value)
					return std::unexpected(value.error());
				p[i++] = *value;
			}
			return Coordinates{p};
		}
		[[nodiscard]] auto components() const noexcept -> Parameters
		{
			return values_;
		}
		template <class AxisType>
		requires(std::same_as<AxisType, A> || ...)
		[[nodiscard]] auto get() const noexcept -> typename AxisType::template Value<T>
		{
			constexpr std::array matches{std::same_as<AxisType, A>...};
			for (std::size_t i = 0; i < matches.size(); ++i)
				if (matches[i])
					return {values_[i]};
			return {};
		}

	private:
		explicit Coordinates(Parameters p) : values_(p) {}
		Parameters values_;
	};
	template <class Az = Azimuth>
	using Polar = Domain<struct PolarTag, Radius, Az>;
	template <class Az = Azimuth>
	using Cylindrical = Domain<struct CylinderTag, Radius, Az, CartesianAxis<2>>;
	template <class Az = Azimuth>
	using Spherical = Domain<struct SphereTag, Radius, Inclination<>, Az>;
	namespace axes
	{
		template <class Tag, std::size_t... I>
		auto cartesian(std::index_sequence<I...>) -> Domain<Tag, CartesianAxis<I>...>;
		template <class Az, std::size_t... I>
		auto hyper(std::index_sequence<I...>) -> Domain<struct HypersphereTag, Radius, Inclination<I>..., Az>;
	} // namespace axes
	template <std::size_t N, class Tag = void>
	using Cartesian = decltype(axes::cartesian<Tag>(std::make_index_sequence<N>{}));
	template <std::size_t N, class Az = Azimuth>
	requires(N >= 2)
	using Hyperspherical = decltype(axes::hyper<Az>(std::make_index_sequence<N - 2>{}));
} // namespace almond::math::coordinates
