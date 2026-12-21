#pragma once

#include <numbers>

#include "almond/math/geometry/primitives.hpp"
#include "almond/math/probability/measure.hpp"

namespace almond::math::sampling
{
	namespace geometric_detail
	{
		using probability::Measure;
		using probability::Support;
		inline constexpr double tau = 2 * std::numbers::pi;
		template <class Value, Measure M>
		using Draw = std::expected<probability::Sample<Value, M>, NumericError>;

		template <Measure M, class Value>
		[[nodiscard]] auto result(Support support, Value x, double density) noexcept -> Draw<Value, M>
		{
			if constexpr (requires { x.coordinates(); })
				if (!detail::finite(x.coordinates()))
					return std::unexpected(NumericError::out_of_range);
			auto w = probability::Density<M>::make(support, density);
			if (!w.valid() || density == 0)
				return std::unexpected(NumericError::out_of_range);
			return probability::Sample<Value, M>{x, w};
		}
		constexpr bool unit(double x) noexcept
		{
			return x >= 0 && x < 1;
		}
		template <class Frame>
		auto direction(double height, double v) noexcept -> geometry::Direction<double, Frame>
		{
			const double r = std::sqrt(height * (2 - height)), phi = tau * v;
			return geometry::Direction<double, Frame>{
				linalg::make_vec<double, Frame>(r * std::cos(phi), r * std::sin(phi), 1 - height)};
		}
	} // namespace geometric_detail

	/// Unit parameters are in [0,1). Local frames are right-handed, azimuth runs from +X to +Y.
	template <class Frame = void>
	struct Geometric
	{
		using Point = geometry::Point<double, Frame>;
		using Direction = geometry::Direction<double, Frame>;
		using Support = probability::Support;
		using Measure = probability::Measure;
		template <Measure M>
		using Position = geometric_detail::Draw<Point, M>;
		using Angular = geometric_detail::Draw<Direction, Measure::solid_angle>;

		[[nodiscard]] static auto segment(Support s, const geometry::Segment<double, Frame>& line, double u) noexcept
			-> Position<Measure::length>
		{
			if (!geometric_detail::unit(u))
				return std::unexpected(NumericError::invalid_argument);
			auto point = line.at(u);
			if (!point)
				return std::unexpected(point.error());
			return geometric_detail::result<Measure::length>(
				s, *point, 1 / linalg::length((line.last() - line.first()).coordinates()));
		}

		[[nodiscard]] static auto circle(Support s, double radius, double u) noexcept -> Position<Measure::length>
		{
			using namespace geometric_detail;
			if (!unit(u) || !(radius > 0))
				return std::unexpected(NumericError::invalid_argument);
			return result<Measure::length>(s, polar(radius, u), 1 / tau / radius);
		}

		[[nodiscard]] static auto disk(Support s, double radius, double u, double v) noexcept -> Position<Measure::area>
		{
			using namespace geometric_detail;
			if (!unit(u) || !unit(v) || !(radius > 0))
				return std::unexpected(NumericError::invalid_argument);
			return result<Measure::area>(s, polar(radius * std::sqrt(u), v), 2 / tau / radius / radius);
		}

		/// The cap occupies z >= cos_min on the unit sphere.
		[[nodiscard]] static auto cone(Support s, double cos_min, double u, double v) noexcept -> Angular
		{
			using namespace geometric_detail;
			if (!unit(u) || !unit(v) || !(cos_min >= -1 && cos_min < 1))
				return std::unexpected(NumericError::invalid_argument);
			return result<Measure::solid_angle>(s, direction<Frame>((1 - cos_min) * u, v), 1 / (tau * (1 - cos_min)));
		}
		[[nodiscard]] static auto sphere(Support s, double u, double v) noexcept -> Angular
		{
			return cone(s, -1, u, v);
		}
		[[nodiscard]] static auto hemisphere(Support s, double u, double v) noexcept -> Angular
		{
			return cone(s, 0, u, v);
		}
		[[nodiscard]] static auto cosine_hemisphere(Support s, double u, double v) noexcept -> Angular
		{
			using namespace geometric_detail;
			if (!unit(u) || !unit(v))
				return std::unexpected(NumericError::invalid_argument);
			const double z = std::sqrt(1 - u);
			return result<Measure::solid_angle>(
				s,
				Direction{linalg::make_vec<double, Frame>(std::sqrt(u) * std::cos(tau * v),
				                                          std::sqrt(u) * std::sin(tau * v), z)},
				2 * z / tau);
		}
		[[nodiscard]] static auto sphere_surface(Support s, double radius, double u, double v) noexcept
			-> Position<Measure::area>
		{
			using namespace geometric_detail;
			if (!unit(u) || !unit(v) || !(radius > 0))
				return std::unexpected(NumericError::invalid_argument);
			return result<Measure::area>(s, Point{scale(direction<Frame>(2 * u, v).coordinates(), radius)},
			                             .5 / tau / radius / radius);
		}
		[[nodiscard]] static auto ball(Support s, double radius, double u, double v, double w) noexcept
			-> Position<Measure::volume>
		{
			using namespace geometric_detail;
			if (!unit(u) || !unit(v) || !unit(w) || !(radius > 0))
				return std::unexpected(NumericError::invalid_argument);
			return result<Measure::volume>(
				s, Point{scale(direction<Frame>(2 * u, v).coordinates(), radius * std::cbrt(w))},
				1.5 / tau / radius / radius / radius);
		}

	private:
		static auto polar(double r, double u) noexcept -> Point
		{
			const double angle = geometric_detail::tau * u;
			return Point{linalg::make_vec<double, Frame>(r * std::cos(angle), r * std::sin(angle), 0.)};
		}
	};
} // namespace almond::math::sampling
