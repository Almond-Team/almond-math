#pragma once

#include "almond/math/geometry/camera.hpp"
#include "almond/math/linalg/covariance.hpp"

namespace almond::math::geometry
{
	template <ClipConvention C, typename Camera>
	using PixelSpace = VectorSpace<2, ScreenFrame<C, Camera>>;
	template <typename T, ClipConvention C, typename Camera>
	struct PixelDifferential
	{
		using Domain = VectorSpace<3, Camera>;
		using Range = PixelSpace<C, Camera>;
		using Jacobian = linalg::LinearMap<Domain, Range, T>;
		Jacobian jacobian;
		linalg::Covector<Domain, T> weight_ratio;
		[[nodiscard]] auto apply(Displacement<T, Camera> v) const
		{
			return linalg::apply(jacobian, v.coordinates());
		}
		[[nodiscard]] auto pullback(const linalg::Covector<Range, T>& seed) const
		{
			return linalg::pullback(jacobian, seed);
		}
	};
	template <typename T, ClipConvention C, typename Camera>
	struct ProjectionSample
	{
		ScreenPoint<T, C, Camera> screen;
		std::expected<PixelDifferential<T, C, Camera>, NumericError> differential;
	};
	template <typename T, ClipConvention C, typename Camera>
	[[nodiscard]] auto project_with_jacobian(const Projective<T, C, Camera>& projection, Point<T, Camera> point,
	                                         Viewport<T> viewport)
		-> std::expected<ProjectionSample<T, C, Camera>, NumericError>
	{
		auto value = project(projection, point, viewport);
		if (!value)
			return std::unexpected(value.error());
		auto clip = to_clip(projection, point);
		const T w = clip[3];
		const std::array scales{viewport.width / T{2},
		                        (viewport.vertical == ScreenY::up ? viewport.height : -viewport.height) / T{2}};
		PixelDifferential<T, C, Camera> d{};
		for (std::size_t j = 0; j < 3; ++j)
		{
			d.weight_ratio[j] = projection.matrix(3, j) / w;
			for (std::size_t i = 0; i < 2; ++i)
			{
				auto& entry = d.jacobian(i, j);
				entry = (projection.matrix(i, j) - (clip[i] / w) * projection.matrix(3, j)) / w * scales[i];
				if (!std::isfinite(entry) || !std::isfinite(d.weight_ratio[j]))
					return ProjectionSample<T, C, Camera>{*value, std::unexpected(NumericError::out_of_range)};
			}
		}
		return ProjectionSample<T, C, Camera>{*value, d};
	}
} // namespace almond::math::geometry

namespace almond::math::geometry
{
	template <typename Camera>
	struct IntrinsicsFrame {};
	/// Smooth interior. The caller validates the camera and homogeneous weight before tracing.
	template <ClipConvention C, typename T, typename X>
	auto calibrated_xy(const CameraIntrinsics<T>& camera, Viewport<T> viewport, const std::array<X, 3>& p,
	                   const std::array<X, 4>& k) -> std::array<X, 2>
	{
		const T half = camera.centers == PixelCenters::integer ? T{0.5} : T{};
		const T xscale = viewport.width / camera.width, yscale = viewport.height / camera.height;
		const auto w = C.handedness == Handedness::left ? p[2] : X{-p[2]};
		const auto center_y = camera.vertical == viewport.vertical ? X{k[3] + half} : X{-k[3] + (camera.height - half)};
		const auto y = viewport.vertical == ScreenY::up ? p[1] : X{-p[1]};
		return {(p[0] * k[0] / w + k[2] + half) * xscale + viewport.x, (y * k[1] / w + center_y) * yscale + viewport.y};
	}
	template <typename X, typename T>
	auto observation_loss(const std::array<X, 2>& pixel, const std::array<T, 2>& observation) -> X
	{
		X dx = pixel[0] - observation[0], dy = pixel[1] - observation[1];
		return (dx * dx + dy * dy) * T{0.5};
	}
	template <typename T, ClipConvention C, typename Camera>
	struct Observation
	{
		using D = PixelDifferential<T, C, Camera>;
		using Calibration = VectorSpace<4, IntrinsicsFrame<Camera>>;
		ScreenPoint<T, C, Camera> screen;
		D point;
		linalg::LinearMap<Calibration, typename D::Range, T> intrinsics;
		Element<typename D::Range, T> residual;
		T loss;
		auto point_gradient() const
		{
			return point.pullback(linalg::euclidean_covector(residual));
		}
		auto calibration_gradient() const
		{
			return linalg::pullback(intrinsics, linalg::euclidean_covector(residual));
		}
	};
	template <ClipConvention C, typename T, typename Camera>
	auto observe(CameraIntrinsics<T> camera, T near_plane, T far_plane, Point<T, Camera> p, Viewport<T> viewport,
	             const Element<PixelSpace<C, Camera>, T>& target)
		-> std::expected<Observation<T, C, Camera>, NumericError>
	{
		auto projection = perspective_intrinsics<C, Camera>(camera, near_plane, far_plane);
		if (!projection)
			return std::unexpected(projection.error());
		auto sample = project_with_jacobian(*projection, p, viewport);
		if (!sample)
			return std::unexpected(sample.error());
		if (!sample->differential)
			return std::unexpected(sample->differential.error());
		if (!std::isfinite(target[0]) || !std::isfinite(target[1]))
			return std::unexpected(NumericError::non_finite);
		Observation<T, C, Camera> r{sample->screen, *sample->differential, {}, {}, {}};
		auto w = to_clip(*projection, p)[3];
		auto sx = viewport.width / camera.width, sy = viewport.height / camera.height;
		r.intrinsics(0, 0) = sx * p.coordinates()[0] / w;
		r.intrinsics(1, 1) = (viewport.vertical == ScreenY::up ? sy : -sy) * p.coordinates()[1] / w;
		r.intrinsics(0, 2) = sx;
		r.intrinsics(1, 3) = camera.vertical == viewport.vertical ? sy : -sy;
		for (std::size_t i = 0; i < 2; ++i)
		{
			r.residual[i] = r.screen.coordinates()[i] - target[i];
			for (std::size_t j = 0; j < 4; ++j)
				if (!std::isfinite(r.intrinsics(i, j)))
					return std::unexpected(NumericError::out_of_range);
		}
		r.loss = linalg::dot(r.residual, r.residual) / T{2};
		if (!std::isfinite(r.loss))
			return std::unexpected(NumericError::out_of_range);
		return r;
	}
} // namespace almond::math::geometry
namespace almond::math::geometry
{
	template <typename T, ClipConvention C, typename Camera>
	auto jacobian_derivative(const PixelDifferential<T, C, Camera>& d, Displacement<T, Camera> v)
	{
		auto b = d.jacobian;
		auto alpha = linalg::pair(d.weight_ratio, v.coordinates());
		auto step = d.apply(v);
		for (std::size_t i = 0; i < 2; ++i)
			for (std::size_t j = 0; j < 3; ++j)
				b(i, j) = -alpha * b(i, j) - step[i] * d.weight_ratio[j];
		return b;
	}
	template <typename T, ClipConvention C, typename Camera>
	auto projection_second(const PixelDifferential<T, C, Camera>& d, Displacement<T, Camera> u,
	                       Displacement<T, Camera> v)
	{
		return linalg::apply(jacobian_derivative(d, u), v.coordinates());
	}
	template <typename T, ClipConvention C, typename Camera>
	auto loss_hvp(const Observation<T, C, Camera>& o, Displacement<T, Camera> v)
	{
		auto result = o.point.pullback(linalg::euclidean_covector(o.point.apply(v)));
		auto curvature = linalg::pullback(jacobian_derivative(o.point, v), linalg::euclidean_covector(o.residual));
		for (std::size_t i = 0; i < 3; ++i)
			result[i] += curvature[i];
		return result;
	}
	template <std::size_t K, typename T, ClipConvention C, typename Camera>
	auto projection_series(const ProjectionSample<T, C, Camera>& sample, Displacement<T, Camera> v)
	{
		std::array<Element<PixelSpace<C, Camera>, T>, K + 1> result{};
		result[0][0] = sample.screen.coordinates()[0];
		result[0][1] = sample.screen.coordinates()[1];
		if constexpr (K > 0)
		{
			auto& d = sample.differential.value();
			result[1] = d.apply(v);
			auto ratio = -linalg::pair(d.weight_ratio, v.coordinates());
			for (std::size_t i = 2; i <= K; ++i)
				result[i] = result[i - 1] * ratio;
		}
		return result;
	}
} // namespace almond::math::geometry

namespace almond::math::geometry
{
	/// Sigma is symmetric PSD. Its variation need only be symmetric.
	template <typename T, ClipConvention C, typename Camera>
	auto pixel_covariance(const PixelDifferential<T, C, Camera>& d,
	                      const linalg::LinearMap<VectorSpace<3, Camera>, VectorSpace<3, Camera>, T>& sigma,
	                      Displacement<T, Camera> v,
	                      const linalg::LinearMap<VectorSpace<3, Camera>, VectorSpace<3, Camera>, T>& delta = {})
	{
		auto b = jacobian_derivative(d, v);
		auto value = linalg::transport_covariance(d.jacobian, sigma);
		auto variation = linalg::transport_covariance(d.jacobian, delta);
		auto term = linalg::compose(linalg::compose(b, sigma), linalg::transpose(d.jacobian));
		for (std::size_t i = 0; i < 2; ++i)
			for (std::size_t j = 0; j <= i; ++j)
			{
				variation(i, j) += term(i, j) + term(j, i);
				variation(j, i) = variation(i, j);
			}
		return std::pair{value, variation};
	}
} // namespace almond::math::geometry
