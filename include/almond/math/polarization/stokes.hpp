#pragma once
#include <numbers>
#include <optional>

#include "almond/math/geometry/roles.hpp"
#include "almond/math/linalg/basis.hpp"
namespace almond::math::polarization
{
	/// A right-handed frame with d along propagation, a x b = d.
	template <class Space = void>
	class Frame
	{
	public:
		using Vector = linalg::Vec3<double, Space>;
		using Direction = geometry::Direction<double, Space>;
		[[nodiscard]] static auto make(Vector a, Vector b, Direction direction) noexcept
			-> std::expected<Frame, NumericError>
		{
			const auto d = direction.coordinates();
			if (!detail::finite(a) || !detail::finite(b) || !detail::finite(d))
				return std::unexpected(NumericError::non_finite);
			if (std::abs(linalg::dot(a, a) - 1) > tolerance || std::abs(linalg::dot(b, b) - 1) > tolerance ||
			    std::abs(linalg::dot(d, d) - 1) > tolerance || std::abs(linalg::dot(a, b)) > tolerance ||
			    linalg::length(linalg::cross(a, b) - d) > tolerance)
				return std::unexpected(NumericError::invalid_argument);
			return Frame{{a, b, d}};
		}
		[[nodiscard]] static auto along(Direction direction, Vector preferred = {}) noexcept
			-> std::expected<Frame, NumericError>
		{
			auto basis = linalg::try_basis(direction.coordinates(), preferred);
			if (!basis)
				return std::unexpected(basis.error());
			return Frame{*basis};
		}
		[[nodiscard]] auto a() const noexcept
		{
			return axes_.tangent;
		}
		[[nodiscard]] auto b() const noexcept
		{
			return axes_.bitangent;
		}
		[[nodiscard]] auto d() const noexcept
		{
			return axes_.axis;
		}
		[[nodiscard]] auto direction() const noexcept
		{
			return Direction{d()};
		}
		[[nodiscard]] auto reversed() const noexcept -> Frame
		{
			return Frame{{a(), -b(), -d()}};
		}
		[[nodiscard]] auto twist(double psi) const noexcept -> std::expected<Frame, NumericError>
		{
			const auto c = std::cos(psi), s = std::sin(psi);
			return make(scale(a(), c) + scale(b(), s), scale(b(), c) - scale(a(), s), direction());
		}
		[[nodiscard]] auto same_ray(const Frame& rhs) const noexcept -> bool
		{
			return linalg::distance_squared(d(), rhs.d()) <= tolerance * tolerance;
		}
		[[nodiscard]] auto matches(const Frame& rhs) const noexcept -> bool
		{
			return same_ray(rhs) && linalg::distance_squared(a(), rhs.a()) <= tolerance * tolerance;
		}

	private:
		static constexpr double tolerance = 128 * std::numeric_limits<double>::epsilon();
		explicit Frame(linalg::OrthonormalBasis3<double, Space> axes) : axes_(axes) {}
		linalg::OrthonormalBasis3<double, Space> axes_;
	};
	/// For exp(-i omega t), V = 2 Im(E_a conj(E_b)).
	template <class Space = void>
	struct Stokes
	{
		Frame<Space> frame;
		double i{}, q{}, u{}, v{};
		[[nodiscard]] auto finite() const noexcept -> bool
		{
			return std::isfinite(i) && std::isfinite(q) && std::isfinite(u) && std::isfinite(v);
		}
	};
	struct Diagnostics
	{
		bool physical;
		std::optional<double> dop, dolp, docp, aolp;
	};
	template <class S>
	[[nodiscard]] auto diagnose(const Stokes<S>& light, double absolute_tolerance = 0) noexcept
		-> std::expected<Diagnostics, NumericError>
	{
		if (!light.finite() || !std::isfinite(absolute_tolerance))
			return std::unexpected(NumericError::non_finite);
		if (absolute_tolerance < 0)
			return std::unexpected(NumericError::invalid_argument);
		const auto [frame, i, q, u, v] = light;
		const double linear = std::hypot(q, u), polar = std::hypot(linear, v);
		Diagnostics result{i >= -absolute_tolerance && polar - i <= absolute_tolerance, {}, {}, {}, {}};
		if (i > 0)
		{
			result.dop = polar / i;
			result.dolp = linear / i;
			result.docp = v / i;
		}
		if (q != 0 || u != 0)
		{
			double angle = .5 * std::atan2(u, q);
			if (angle < 0)
				angle += std::numbers::pi;
			result.aolp = angle == std::numbers::pi ? 0 : angle;
		}
		return result;
	}
	/// Keep nonnegative intensity and project the polarization vector radially.
	template <class S>
	[[nodiscard]] auto limit_polarization(Stokes<S> x) noexcept -> std::expected<Stokes<S>, NumericError>
	{
		if (!x.finite())
			return std::unexpected(NumericError::non_finite);
		if (x.i <= 0)
			return Stokes<S>{x.frame};
		const double scale = std::max({std::abs(x.q), std::abs(x.u), std::abs(x.v)});
		if (scale > 0)
		{
			const double length = std::hypot(x.q / scale, x.u / scale, x.v / scale);
			if (scale > x.i / length)
			{
				x.q = x.q / scale * (x.i / length);
				x.u = x.u / scale * (x.i / length);
				x.v = x.v / scale * (x.i / length);
			}
		}
		return x;
	}
	template <class S>
	[[nodiscard]] auto change_frame(const Stokes<S>& x, const Frame<S>& target) noexcept
		-> std::expected<Stokes<S>, NumericError>
	{
		if (!x.finite())
			return std::unexpected(NumericError::non_finite);
		if (!x.frame.same_ray(target))
			return std::unexpected(NumericError::invalid_argument);
		const auto c = linalg::dot(x.frame.a(), target.a()), s = linalg::dot(x.frame.b(), target.a());
		const double re = c * c - s * s, im = -2 * c * s;
		Stokes<S> result{target, x.i, re * x.q - im * x.u, im * x.q + re * x.u, x.v};
		if (!result.finite())
			return std::unexpected(NumericError::out_of_range);
		return result;
	}
	/// Shortest great-circle arc. Compose two arcs to specify a route to the antipode.
	template <class S>
	[[nodiscard]] auto transport(Stokes<S> x, const Frame<S>& target) noexcept -> std::expected<Stokes<S>, NumericError>
	{
		const auto bisector = linalg::try_normalize(x.frame.d() + target.d());
		if (!bisector || linalg::dot(x.frame.d(), target.d()) <= -1 + 64 * std::numeric_limits<double>::epsilon())
			return std::unexpected(NumericError::degenerate);
		const auto a = x.frame.a() - scale(*bisector, 2 * linalg::dot(x.frame.a(), *bisector));
		auto moved = Frame<S>::along(target.direction(), a);
		if (!moved)
			return std::unexpected(moved.error());
		x.frame = *moved;
		return change_frame(x, target);
	}
} // namespace almond::math::polarization
