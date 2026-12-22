#pragma once

#include "almond/math/gs/parameter_derivatives.hpp"
#include "almond/math/gs/projection.hpp"

namespace almond::math::gs
{
	template <typename T>
	struct ScreenVariation
	{
		T x{}, y{};
		ScreenCovariance<T> covariance{};
	};

	template <typename T, typename F = void>
	struct CameraVariation
	{
		GeometryVariation<T, F> geometry{};
		std::array<T, 4> calibration{}; // fx, fy, cx, cy
	};

	namespace projection_detail
	{
		template <typename T>
		[[nodiscard]] auto finite(const ScreenVariation<T>& v) -> bool
		{
			return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.covariance.xx) &&
			       std::isfinite(v.covariance.xy) && std::isfinite(v.covariance.yy);
		}
		template <typename T, typename F>
		[[nodiscard]] auto finite(const GeometryVariation<T, F>& g) -> bool
		{
			return detail::finite(g.center) && detail::finite(g.factor);
		}
	} // namespace projection_detail

	template <typename T, geometry::ClipConvention C, typename F = geometry::frame::View>
	class EwaAD
	{
	public:
		using Input = CameraVariation<T, F>;
		using Output = ScreenVariation<T>;
		using Camera = geometry::Projective<T, C, F>;
		using Observation = geometry::Observation<T, C, F>;
		[[nodiscard]] static auto prepare(const Camera& projection, const Geometry<T, F>& g,
		                                  geometry::Viewport<T> viewport) -> std::expected<EwaAD, NumericError>
		{
			auto p = geometry::project_with_jacobian(projection, g.center, viewport);
			if (!p)
				return std::unexpected(p.error());
			if (!p->differential)
				return std::unexpected(p->differential.error());
			if (!detail::finite(g.factor))
				return std::unexpected(NumericError::non_finite);
			EwaAD out{};
			out.d_ = *p->differential;
			out.b_ = g.factor;
			out.a_ = linalg::compose(out.d_.jacobian, g.factor);
			const auto c = linalg::compose(out.a_, linalg::transpose(out.a_));
			if (!detail::finite(c))
				return std::unexpected(NumericError::out_of_range);
			return out;
		}

		[[nodiscard]] static auto calibrated(geometry::CameraIntrinsics<T> camera, T near_plane, T far_plane,
		                                     const Geometry<T, F>& g, geometry::Viewport<T> viewport)
			-> std::expected<EwaAD, NumericError>
		{
			const auto projection = geometry::perspective_intrinsics<C, F>(camera, near_plane, far_plane);
			if (!projection)
				return std::unexpected(projection.error());
			auto out = prepare(*projection, g, viewport);
			if (!out)
				return out;
			const auto obs = geometry::observe<C>(camera, near_plane, far_plane, g.center, viewport, {});
			if (!obs)
				return std::unexpected(obs.error());
			out->intrinsics_ = obs->intrinsics;
			out->focal_ = {camera.fx, camera.fy};
			return out;
		}

		[[nodiscard]] auto jvp(const Input& delta) const -> std::expected<Output, NumericError>
		{
			if (!intrinsics_ && delta.calibration != std::array<T, 4>{})
				return std::unexpected(NumericError::invalid_argument);
			const geometry::Displacement<T, F> v{delta.geometry.center};
			auto dj = geometry::jacobian_derivative(d_, v);
			auto pixel = d_.apply(v);
			if (intrinsics_)
			{
				for (std::size_t i = 0; i < 2; ++i)
				{
					for (std::size_t j = 0; j < 4; ++j)
						pixel[i] += (*intrinsics_)(i, j) * delta.calibration[j];
					for (std::size_t j = 0; j < 3; ++j)
						dj(i, j) += d_.jacobian(i, j) * delta.calibration[i] / focal_[i];
				}
			}
			const auto da = linalg::compose(dj, b_) + linalg::compose(d_.jacobian, delta.geometry.factor);
			const auto dc = covariance_jvp(a_, da);
			const Output out{pixel[0], pixel[1], {dc.at({0}), dc.at({1}), dc.at({2})}};
			if (!projection_detail::finite(out))
				return std::unexpected(NumericError::out_of_range);
			return out;
		}

		[[nodiscard]] auto vjp(const Output& seed) const -> std::expected<Input, NumericError>
		{
			using Pixel = geometry::PixelSpace<C, F>;
			tensor::SymmetricSquare<Pixel, T> c{};
			c.at({0}) = seed.covariance.xx;
			c.at({1}) = seed.covariance.xy;
			c.at({2}) = seed.covariance.yy;
			const auto ga = covariance_vjp(a_, c);
			const auto gj = linalg::compose(ga, linalg::transpose(b_));
			Input out{};
			out.geometry.factor = linalg::compose(linalg::transpose(d_.jacobian), ga);
			// dJ=-(w·v)J-(Jv)w^T, where w holds the homogeneous weight ratios.
			const std::array pixel{seed.x, seed.y};
			for (std::size_t i = 0; i < 2; ++i)
			{
				T row{}, w{};
				for (std::size_t j = 0; j < 3; ++j)
				{
					row += gj(i, j) * d_.jacobian(i, j);
					w += gj(i, j) * d_.weight_ratio[j];
				}
				for (std::size_t j = 0; j < 3; ++j)
					out.geometry.center[j] += (pixel[i] - w) * d_.jacobian(i, j) - row * d_.weight_ratio[j];
				if (intrinsics_)
				{
					for (std::size_t j = 0; j < 4; ++j)
						out.calibration[j] += pixel[i] * (*intrinsics_)(i, j);
					out.calibration[i] += row / focal_[i];
				}
			}
			if (!projection_detail::finite(out.geometry) || !std::ranges::all_of(out.calibration,
			                                                                     [](T x)
			                                                                     {
																					 return std::isfinite(x);
																				 }))
				return std::unexpected(NumericError::out_of_range);
			return out;
		}

	private:
		EwaAD() = default;
		geometry::PixelDifferential<T, C, F> d_{};
		typename Geometry<T, F>::Factor b_{};
		typename geometry::PixelDifferential<T, C, F>::Jacobian a_{};
		std::optional<decltype(Observation::intrinsics)> intrinsics_;
		std::array<T, 2> focal_{};
	};

	template <typename T, typename F>
	struct SigmaProbe
	{
		ScreenSample<T> pixel;
		linalg::LinearMap<VectorSpace<3, F>, VectorSpace<2>, T> jacobian;
	};

	/// The supplied nonlinear camera returns a valid local differential at each probe.
	/// Weights, support decisions and the panorama chart are held fixed.
	template <typename T, typename F = void>
	class SigmaAD
	{
	public:
		using Input = GeometryVariation<T, F>;
		using Output = ScreenVariation<T>;
		template <typename Camera>
		[[nodiscard]] static auto prepare(const Geometry<T, F>& splat, Camera&& camera, SigmaParameters<T> params = {})
			-> std::expected<SigmaAD, NumericError>
		{
			SigmaAD out{};
			std::size_t index{};
			auto result = project_sigma(
				splat,
				[&](geometry::Point<T, F> point) -> std::expected<ScreenSample<T>, NumericError>
				{
					const auto probe = camera(point);
					if (!probe)
						return std::unexpected(probe.error());
					if (!detail::finite(probe->jacobian))
						return std::unexpected(NumericError::non_finite);
					out.points_[index++] = *probe;
					return probe->pixel;
				},
				params);
			if (!result)
				return std::unexpected(result.error());
			const T spread = params.alpha * params.alpha * (3 + params.kappa);
			out.offset_ = std::sqrt(spread);
			out.wm_.fill(T{.5} / spread);
			out.wm_[0] = 1 - 3 / spread;
			out.wc_ = out.wm_;
			out.wc_[0] += 1 - params.alpha * params.alpha + params.beta;
			const auto base = out.points_[0].pixel.x;
			for (auto& p : out.points_)
			{
				if (params.x_period > 0)
					p.pixel.x = base + std::remainder(p.pixel.x - base, params.x_period);
				p.pixel.x -= result->x;
				p.pixel.y -= result->y;
			}
			return out;
		}

		[[nodiscard]] auto jvp(const Input& delta) const -> std::expected<Output, NumericError>
		{
			std::array<linalg::Vec2<T>, 7> dp{};
			Output out{};
			for (std::size_t i = 0; i < 7; ++i)
			{
				auto d = delta.center;
				if (i)
					d = d + scale(linalg::column(delta.factor, (i - 1) / 2), i % 2 ? offset_ : -offset_);
				dp[i] = linalg::apply(points_[i].jacobian, d);
				out.x += wm_[i] * dp[i][0];
				out.y += wm_[i] * dp[i][1];
			}
			for (std::size_t i = 0; i < 7; ++i)
			{
				const auto [x, y] = points_[i].pixel;
				const T dx = dp[i][0] - out.x, dy = dp[i][1] - out.y;
				out.covariance.xx += 2 * wc_[i] * x * dx;
				out.covariance.xy += wc_[i] * (x * dy + y * dx);
				out.covariance.yy += 2 * wc_[i] * y * dy;
			}
			if (!projection_detail::finite(out))
				return std::unexpected(NumericError::out_of_range);
			return out;
		}
		[[nodiscard]] auto vjp(const Output& seed) const -> std::expected<Input, NumericError>
		{
			std::array<linalg::Vec2<T>, 7> gp{};
			auto mean = linalg::make_vec(seed.x, seed.y);
			const auto [xx, xy, yy] = seed.covariance;
			for (std::size_t i = 0; i < 7; ++i)
			{
				const auto [x, y] = points_[i].pixel;
				gp[i] = linalg::make_vec(wc_[i] * (2 * xx * x + xy * y), wc_[i] * (xy * x + 2 * yy * y));
				mean = mean - gp[i];
			}
			Input out{};
			for (std::size_t i = 0; i < 7; ++i)
			{
				const auto g = linalg::apply(linalg::transpose(points_[i].jacobian), gp[i] + scale(mean, wm_[i]));
				out.center = out.center + g;
				if (i)
					for (std::size_t j = 0; j < 3; ++j)
						out.factor(j, (i - 1) / 2) += (i % 2 ? offset_ : -offset_) * g[j];
			}
			if (!projection_detail::finite(out))
				return std::unexpected(NumericError::out_of_range);
			return out;
		}

	private:
		SigmaAD() = default;
		T offset_{};
		std::array<T, 7> wm_{}, wc_{};
		std::array<SigmaProbe<T, F>, 7> points_{};
	};
} // namespace almond::math::gs
