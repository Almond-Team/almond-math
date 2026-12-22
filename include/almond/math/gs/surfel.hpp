#pragma once

#include "almond/math/gs/projection.hpp"
#include "almond/math/gs/ray.hpp"

namespace almond::math::gs
{
	template <typename T, typename Frame = void>
	struct Surfel
	{
		geometry::Point<T, Frame> center;
		geometry::Displacement<T, Frame> a, b;
		[[nodiscard]] auto at(T u, T v) const -> geometry::Point<T, Frame>
		{
			return center + geometry::Displacement<T, Frame>{scale(a.coordinates(), u) + scale(b.coordinates(), v)};
		}
	};

	template <typename T, typename Frame>
	struct TangentFrame
	{
		geometry::Normal<T, Frame> normal;
		linalg::Vec3<T, Frame> dual_a, dual_b;
	};

	template <typename T, typename Frame>
	[[nodiscard]] auto tangent_frame(const Surfel<T, Frame>& disk)
		-> std::expected<TangentFrame<T, Frame>, NumericError>
	{
		if (!almond::math::detail::finite(disk.center.coordinates()) ||
		    !almond::math::detail::finite(disk.a.coordinates()) || !almond::math::detail::finite(disk.b.coordinates()))
			return std::unexpected(NumericError::non_finite);
		const auto a = linalg::try_normalize(disk.a.coordinates()), b = linalg::try_normalize(disk.b.coordinates());
		if (!a || !b)
			return std::unexpected(NumericError::degenerate);
		const auto cross = linalg::cross(*a, *b);
		const T sine = linalg::length(cross);
		if (sine <= 8 * std::numeric_limits<T>::epsilon())
			return std::unexpected(NumericError::degenerate);
		const auto n = cross / sine;
		const auto u = (linalg::cross(*b, n) / sine) / linalg::length(disk.a.coordinates());
		const auto v = (linalg::cross(n, *a) / sine) / linalg::length(disk.b.coordinates());
		if (!almond::math::detail::finite(u) || !almond::math::detail::finite(v))
			return std::unexpected(NumericError::out_of_range);
		return TangentFrame<T, Frame>{geometry::Normal<T, Frame>{n}, u, v};
	}

	template <typename T, typename Frame, typename To>
	[[nodiscard]] auto transform_surfel(const geometry::Affine<T, Frame, To>& map, const Surfel<T, Frame>& disk)
		-> std::expected<Surfel<T, To>, NumericError>
	{
		Surfel<T, To> result{geometry::transform_point(map, disk.center),
		                     geometry::Displacement<T, To>{linalg::apply(map.linear, disk.a.coordinates())},
		                     geometry::Displacement<T, To>{linalg::apply(map.linear, disk.b.coordinates())}};
		auto frame = tangent_frame(result);
		if (!frame)
			return std::unexpected(frame.error());
		return result;
	}

	template <typename T>
	struct SurfelCoordinates
	{
		T u{}, v{}, weight{};
	};

	namespace surfel_detail
	{
		template <typename T, typename Frame>
		[[nodiscard]] auto coordinates(const TangentFrame<T, Frame>& basis, geometry::Displacement<T, Frame> delta)
			-> SurfelCoordinates<T>
		{
			const T u = linalg::dot(basis.dual_a, delta.coordinates());
			const T v = linalg::dot(basis.dual_b, delta.coordinates());
			return {u, v, std::exp(-(u * u + v * v) / 2)};
		}
	} // namespace surfel_detail

	template <typename T, typename Frame>
	[[nodiscard]] auto surfel_coordinates(const Surfel<T, Frame>& disk, geometry::Point<T, Frame> point)
		-> std::expected<SurfelCoordinates<T>, NumericError>
	{
		const auto frame = tangent_frame(disk);
		if (!frame)
			return std::unexpected(frame.error());
		if (!almond::math::detail::finite(point.coordinates()))
			return std::unexpected(NumericError::non_finite);
		const auto delta = point - disk.center;
		if (std::abs(geometry::pair(frame->normal, delta)) >
		    T{32} * std::numeric_limits<T>::epsilon() * linalg::length(delta.coordinates()))
			return std::unexpected(NumericError::out_of_range);
		const auto result = surfel_detail::coordinates(*frame, delta);
		if (!std::isfinite(result.u) || !std::isfinite(result.v))
			return std::unexpected(NumericError::out_of_range);
		return result;
	}

	enum class SurfaceSide
	{
		both,
		front,
		back
	};
	enum class SurfaceStatus
	{
		hit,
		parallel,
		coplanar,
		outside_interval,
		wrong_side
	};

	template <typename T, typename Frame>
	struct SurfelSample
	{
		SurfaceStatus status{};
		geometry::Normal<T, Frame> normal;
		T u{}, v{}, weight{};
		std::optional<T> parameter, depth;
	};

	/// The frame is a camera frame. The sign of its forward axis determines physical depth.
	template <typename T, typename Frame>
	[[nodiscard]] auto intersect_surfel(const Surfel<T, Frame>& disk, const ParametricRay<T, Frame>& ray,
	                                    SurfaceSide side = SurfaceSide::both,
	                                    geometry::Handedness hand = geometry::Handedness::left)
		-> std::expected<SurfelSample<T, Frame>, NumericError>
	{
		const auto valid = ray.validate();
		if (!valid)
			return std::unexpected(valid.error());
		const auto basis = tangent_frame(disk);
		if (!basis)
			return std::unexpected(basis.error());
		SurfelSample<T, Frame> result{};
		result.normal = basis->normal;
		const auto offset = disk.center - ray.origin;
		const T h = geometry::pair(basis->normal, offset);
		const T denom = linalg::dot(basis->normal.coordinates(), ray.direction.coordinates());
		constexpr T tol = 8 * std::numeric_limits<T>::epsilon();
		if (std::abs(denom) <= tol * linalg::length(ray.direction.coordinates()))
		{
			result.status = std::abs(h) <= tol * linalg::length(offset.coordinates()) ? SurfaceStatus::coplanar :
			                                                                            SurfaceStatus::parallel;
			return result;
		}
		const T t = h / denom;
		if (!std::isfinite(t))
			return std::unexpected(NumericError::out_of_range);
		if (t < ray.minimum || t > ray.maximum)
		{
			result.status = SurfaceStatus::outside_interval;
			return result;
		}
		if ((side == SurfaceSide::front && denom > 0) || (side == SurfaceSide::back && denom < 0))
		{
			result.status = SurfaceStatus::wrong_side;
			return result;
		}
		const auto hit = ray.at(t);
		const auto local = surfel_detail::coordinates(*basis, hit - disk.center);
		if (!std::isfinite(local.u) || !std::isfinite(local.v) || !almond::math::detail::finite(hit.coordinates()))
			return std::unexpected(NumericError::out_of_range);
		result.u = local.u;
		result.v = local.v;
		result.weight = local.weight;
		result.parameter = t;
		result.depth = hand == geometry::Handedness::left ? hit.coordinates()[2] : -hit.coordinates()[2];
		return result;
	}

	template <typename T>
	struct SurfelSupport
	{
		Rectangle<T> bounds;
		NearStatus near_status{};
		bool grazing{};
	};

	/// At a near crossing the clipped support is conservatively bounded by the viewport.
	/// Else each projected deviation is J delta times w(center)/w(center+delta).
	template <typename T, geometry::ClipConvention C, typename Frame>
	[[nodiscard]] auto project_surfel(const geometry::Projective<T, C, Frame>& projection, const Surfel<T, Frame>& disk,
	                                  geometry::Viewport<T> viewport, T near_distance, T radius, T minimum_sigma = T{})
		-> std::expected<SurfelSupport<T>, NumericError>
	{
		const auto basis = tangent_frame(disk);
		if (!basis)
			return std::unexpected(basis.error());
		if (!std::isfinite(near_distance) || near_distance <= 0 || !std::isfinite(radius) || radius <= 0 ||
		    minimum_sigma < 0 || !std::isfinite(minimum_sigma))
			return std::unexpected(NumericError::invalid_argument);
		const auto valid = geometry::camera_detail::validate(viewport);
		if (!valid)
			return std::unexpected(valid.error());
		constexpr T sign = C.handedness == geometry::Handedness::left ? T{1} : T{-1};
		const T z = sign * disk.center.coordinates()[2];
		const T extent = radius * std::hypot(disk.a.coordinates()[2], disk.b.coordinates()[2]);
		const auto status = near_status(z, extent, near_distance);
		const bool perspective = projection.matrix(3, 2) != 0;
		const T incidence = perspective ? linalg::dot(basis->normal.coordinates(), disk.center.coordinates()) :
		                                  basis->normal.coordinates()[2];
		const T scale = perspective ? linalg::length(disk.center.coordinates()) : T{1};
		const bool grazing = std::abs(incidence) <= std::sqrt(std::numeric_limits<T>::epsilon()) * scale;
		if (status == NearStatus::clipped)
			return SurfelSupport<T>{{}, status, grazing};
		if (status == NearStatus::crossing)
			return SurfelSupport<T>{
				{viewport.x, viewport.y, viewport.x + viewport.width, viewport.y + viewport.height}, status, grazing};
		const auto p = geometry::project_with_jacobian(projection, disk.center, viewport);
		if (!p)
			return std::unexpected(p.error());
		if (!p->differential)
			return std::unexpected(p->differential.error());
		const auto a = p->differential->apply(disk.a), b = p->differential->apply(disk.b);
		const T ratio = perspective ? z / (z - extent) : T{1};
		const T dx = radius * std::max(minimum_sigma, ratio * std::hypot(a[0], b[0]));
		const T dy = radius * std::max(minimum_sigma, ratio * std::hypot(a[1], b[1]));
		const auto& xy = p->screen.coordinates();
		if (!std::isfinite(dx + std::abs(xy[0])) || !std::isfinite(dy + std::abs(xy[1])))
			return std::unexpected(NumericError::out_of_range);
		return SurfelSupport<T>{{xy[0] - dx, xy[1] - dy, xy[0] + dx, xy[1] + dy}, status, grazing};
	}

	/// An optional screen-space footprint can supply coverage at grazing incidence.
	/// The original intersection status and geometric depth remain unmodified.
	template <typename T, typename Frame>
	[[nodiscard]] auto surfel_coverage(const SurfelSample<T, Frame>& sample, T dx, T dy, T minimum_sigma)
		-> std::expected<T, NumericError>
	{
		if (!std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(minimum_sigma) || minimum_sigma < 0)
			return std::unexpected(NumericError::invalid_argument);
		if (minimum_sigma == 0 || sample.status == SurfaceStatus::wrong_side ||
		    sample.status == SurfaceStatus::outside_interval)
			return sample.weight;
		const T r = std::hypot(dx, dy) / minimum_sigma;
		return std::max(sample.weight, std::exp(-r * r / 2));
	}
} // namespace almond::math::gs
