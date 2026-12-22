#pragma once

#include <array>
#include <optional>

#include "almond/math/geometry/differential_camera.hpp"
#include "almond/math/gs/conic.hpp"
#include "almond/math/gs/geometry.hpp"

namespace almond::math::gs
{
	template <typename T>
	struct Ewa
	{
		T x{}, y{};
		std::expected<ScreenCovariance<T>, NumericError> covariance;
	};

	namespace projection_detail
	{
		template <typename T, geometry::ClipConvention C, typename Frame, typename Latent>
		[[nodiscard]] auto project_factor(const geometry::Projective<T, C, Frame>& projection,
		                                  geometry::Point<T, Frame> point,
		                                  const linalg::LinearMap<Latent, VectorSpace<3, Frame>, T>& factor,
		                                  geometry::Viewport<T> viewport) -> std::expected<Ewa<T>, NumericError>
		{
			const auto p = geometry::project_with_jacobian(projection, point, viewport);
			if (!p)
				return std::unexpected(p.error());
			const auto& xy = p->screen.coordinates();
			if (!p->differential)
				return Ewa<T>{xy[0], xy[1], std::unexpected(p->differential.error())};
			if (!almond::math::detail::finite(factor))
				return Ewa<T>{xy[0], xy[1], std::unexpected(NumericError::non_finite)};
			const auto b = linalg::compose(p->differential->jacobian, factor);
			const auto c = linalg::compose(b, linalg::transpose(b));
			if (!almond::math::detail::finite(c))
				return Ewa<T>{xy[0], xy[1], std::unexpected(NumericError::out_of_range)};
			return Ewa<T>{xy[0], xy[1], ScreenCovariance<T>{c(0, 0), c(0, 1), c(1, 1)}};
		}
	} // namespace projection_detail

	template <typename T, geometry::ClipConvention C, typename Frame>
	[[nodiscard]] auto ewa(const geometry::Projective<T, C, Frame>& projection, const Geometry<T, Frame>& splat,
	                       geometry::Viewport<T> viewport)
	{
		return projection_detail::project_factor(projection, splat.center, splat.factor, viewport);
	}

	template <typename T, geometry::ClipConvention C, typename Frame, typename World>
	[[nodiscard]] auto ewa(const geometry::Projective<T, C, Frame>& projection,
	                       const geometry::Affine<T, World, Frame>& camera, const Geometry<T, World>& splat,
	                       geometry::Viewport<T> viewport)
	{
		return projection_detail::project_factor(projection, geometry::transform_point(camera, splat.center),
		                                         linalg::compose(camera.linear, splat.factor), viewport);
	}

	enum class NearStatus
	{
		visible,
		crossing,
		clipped
	};

	template <typename T>
	[[nodiscard]] auto near_status(T center_depth, T radius, T near_distance) -> NearStatus
	{
		if (center_depth + radius < near_distance)
			return NearStatus::clipped;
		return center_depth - radius <= near_distance ? NearStatus::crossing : NearStatus::visible;
	}

	template <typename T>
	struct LinearizationCheck
	{
		NearStatus near_status{};
		std::optional<T> max_error_pixels;
	};

	/// The endpoint diagnostic is independent of the near-plane classification.
	/// No finite error is claimed when an endpoint leaves the forward half-space.
	template <typename T, geometry::ClipConvention C, typename Frame>
	[[nodiscard]] auto check_linearization(const geometry::Projective<T, C, Frame>& projection,
	                                       const Geometry<T, Frame>& splat, geometry::Viewport<T> viewport,
	                                       T near_distance, T radius = T{3})
		-> std::expected<LinearizationCheck<T>, NumericError>
	{
		if (!std::isfinite(radius) || !std::isfinite(near_distance) || radius < 0 || near_distance <= 0)
			return std::unexpected(NumericError::invalid_argument);
		auto axes = linalg::principal_axes(splat.factor);
		if (!axes)
			return std::unexpected(axes.error());
		const auto& b = splat.factor;
		const T extent = radius * std::hypot(b(2, 0), b(2, 1), b(2, 2));
		constexpr T sign = C.handedness == geometry::Handedness::left ? T{1} : T{-1};
		const T z = sign * splat.center.coordinates()[2];
		if (!std::isfinite(extent) || !std::isfinite(z))
			return std::unexpected(NumericError::non_finite);
		LinearizationCheck<T> result{near_status(z, extent, near_distance), std::nullopt};
		if (z <= 0)
			return result;
		const auto p = geometry::project_with_jacobian(projection, splat.center, viewport);
		if (!p)
			return std::unexpected(p.error());
		if (!p->differential)
			return std::unexpected(p->differential.error());
		T maximum{};
		for (std::size_t j = 0; j < 3; ++j)
			for (T side : {-radius, radius})
			{
				geometry::Displacement<T, Frame> delta{
					scale(linalg::column(axes->orientation, j), side * axes->lengths[j])};
				const auto end = splat.center + delta;
				if (sign * end.coordinates()[2] <= 0)
					return result;
				const auto sample = geometry::project(projection, end, viewport);
				if (!sample)
					return result;
				const auto diff = p->differential->apply(delta);
				const auto& xy = sample->coordinates();
				const auto& base = p->screen.coordinates();
				const T error = std::hypot(xy[0] - base[0] - diff[0], xy[1] - base[1] - diff[1]);
				if (!std::isfinite(error))
					return result;
				maximum = std::max(maximum, error);
			}
		result.max_error_pixels = maximum;
		return result;
	}

	template <typename T>
	struct ScreenSample
	{
		T x{}, y{};
	};

	template <typename T>
	struct SigmaProjection
	{
		T x{}, y{};
		ScreenCovariance<T> covariance;
		static constexpr bool approximate = true;
	};

	/// Positions share one chart centred at the first sample. A zero period disables unwrapping.
	template <typename T, std::size_t N>
	requires(N > 0)
	[[nodiscard]] auto sigma_moments(std::array<ScreenSample<T>, N> points, const std::array<T, N>& mean_weights,
	                                 const std::array<T, N>& covariance_weights, T x_period = T{})
		-> std::expected<SigmaProjection<T>, NumericError>
	{
		if (!std::isfinite(x_period) || x_period < 0)
			return std::unexpected(NumericError::invalid_argument);
		SigmaProjection<T> out{};
		const auto origin = points[0];
		T total{};
		for (std::size_t i = 0; i < N; ++i)
		{
			auto& v = points[i];
			if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(mean_weights[i]) ||
			    !std::isfinite(covariance_weights[i]))
				return std::unexpected(NumericError::non_finite);
			v.x -= origin.x;
			v.y -= origin.y;
			if (x_period > 0)
			{
				v.x = std::remainder(v.x, x_period);
				if (std::abs(v.x) == x_period / 2)
					return std::unexpected(NumericError::branch_cut);
			}
			total += mean_weights[i];
			out.x += v.x * mean_weights[i];
			out.y += v.y * mean_weights[i];
		}
		if (std::abs(total - T{1}) >
		    T{32} * std::numeric_limits<T>::epsilon() * std::max(T{1}, std::abs(mean_weights[0])))
			return std::unexpected(NumericError::invalid_argument);
		auto& c = out.covariance;
		for (std::size_t i = 0; i < N; ++i)
		{
			const T dx = points[i].x - out.x, dy = points[i].y - out.y, w = covariance_weights[i];
			c.xx += w * dx * dx;
			c.xy += w * dx * dy;
			c.yy += w * dy * dy;
		}
		out.x += origin.x;
		out.y += origin.y;
		if (!std::isfinite(out.x) || !std::isfinite(out.y))
			return std::unexpected(NumericError::out_of_range);
		auto valid = conic_detail::scaled_determinant(c);
		if (!valid)
			return std::unexpected(valid.error());
		return out;
	}

	template <typename T>
	struct SigmaParameters
	{
		T alpha{1}, beta{2}, kappa{0}, x_period{0};
	};

	/// The camera callback returns expected<ScreenSample<T>,NumericError>. All seven probes must be valid.
	template <typename T, typename Frame, typename Project>
	[[nodiscard]] auto project_sigma(const Geometry<T, Frame>& splat, Project&& camera, SigmaParameters<T> params = {})
		-> std::expected<SigmaProjection<T>, NumericError>
	{
		const auto [alpha, beta, kappa, period] = params;
		const T spread = alpha * alpha * (3 + kappa);
		if (alpha <= 0 || !std::isfinite(spread) || spread <= 0 || !std::isfinite(beta))
			return std::unexpected(NumericError::invalid_argument);
		std::array<T, 7> wm{}, wc{};
		wm.fill(T{0.5} / spread);
		wm[0] = 1 - 3 / spread;
		wc = wm;
		wc[0] += 1 - alpha * alpha + beta;
		std::array<ScreenSample<T>, 7> points{};
		for (std::size_t i = 0; i < points.size(); ++i)
		{
			auto p = splat.center;
			if (i)
			{
				const auto axis = linalg::column(splat.factor, (i - 1) / 2);
				p = p + geometry::Displacement<T, Frame>{scale(axis, i % 2 ? std::sqrt(spread) : -std::sqrt(spread))};
			}
			if (!almond::math::detail::finite(p.coordinates()))
				return std::unexpected(NumericError::non_finite);
			const auto q = camera(p);
			if (!q)
				return std::unexpected(q.error());
			points[i] = *q;
		}
		return sigma_moments(points, wm, wc, period);
	}
} // namespace almond::math::gs
