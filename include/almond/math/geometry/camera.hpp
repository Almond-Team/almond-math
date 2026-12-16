#pragma once

#include <cmath>
#include <expected>
#include <limits>
#include <numbers>
#include <span>

#include "almond/math/geometry/affine.hpp"

namespace almond::math::geometry
{
	enum class Handedness
	{
		right,
		left
	};
	enum class DepthRange
	{
		zero_to_one,
		negative_one_to_one
	};
	enum class DepthOrder
	{
		forward,
		reverse
	};
	enum class ScreenY
	{
		up,
		down
	};

	struct ClipConvention
	{
		Handedness handedness;
		DepthRange depth;
		DepthOrder order;
	};

	template <ClipConvention Convention, typename Camera>
	struct ClipFrame {};
	template <ClipConvention Convention, typename Camera>
	struct NdcFrame {};
	template <ClipConvention Convention, typename Camera>
	struct ScreenFrame {};

	template <detail::SupportedCoefficient T, ClipConvention Convention, typename Camera = frame::View>
	struct Projective
	{
		linalg::LinearMap<VectorSpace<4, Camera>, VectorSpace<4, ClipFrame<Convention, Camera>>, T> matrix;
	};

	template <detail::SupportedCoefficient T, ClipConvention Convention, typename Camera = frame::View>
	using NdcPosition = Point<T, NdcFrame<Convention, Camera>>;

	template <detail::SupportedCoefficient T, ClipConvention Convention, typename Camera = frame::View>
	using ScreenPoint = Point<T, ScreenFrame<Convention, Camera>>;

	template <detail::SupportedCoefficient T>
	struct Frustum
	{
		T left, right, bottom, top, near_distance, far_distance;
	};

	template <detail::SupportedCoefficient T>
	struct Viewport
	{
		T x, y, width, height;
		ScreenY vertical;
	};

	enum class PixelCenters
	{
		integer,
		half_integer,
	};

	template <detail::SupportedCoefficient T>
	struct CameraIntrinsics
	{
		T fx, fy, cx, cy, width, height;
		ScreenY vertical;
		PixelCenters centers;
	};

	template <Handedness Hand, typename Camera = frame::View, detail::SupportedCoefficient T, typename World>
	[[nodiscard]] auto look_at(Point<T, World> eye, Point<T, World> target, Direction<T, World> up) noexcept
		-> std::expected<Rigid<T, World, Camera>, NumericError>
	{
		const auto view = linalg::try_normalize((target - eye).coordinates());
		const auto vertical = linalg::try_normalize(up.coordinates());
		if (!view || !vertical)
		{
			return std::unexpected(!view ? view.error() : vertical.error());
		}
		const auto forward = scale(*view, Hand == Handedness::right ? T{-1} : T{1});
		const auto horizontal = linalg::cross(*vertical, forward);
		constexpr auto minimum_axis = T{8} * std::numeric_limits<T>::epsilon();
		if (linalg::length(horizontal) <= minimum_axis)
		{
			return std::unexpected(NumericError::degenerate);
		}
		const auto right = linalg::try_normalize(horizontal);
		if (!right)
		{
			return std::unexpected(NumericError::degenerate);
		}
		const auto orthogonal_up = linalg::cross(forward, *right);
		linalg::LinearMap<VectorSpace<3, World>, VectorSpace<3, Camera>, T> basis;
		constexpr auto dimension = linalg::Vec3<T>::shape_type::size;
		for (std::size_t column = 0; column < dimension; ++column)
		{
			// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			basis(0, column) = (*right)[column];
			basis(1, column) = orthogonal_up[column];
			basis(2, column) = forward[column];
			// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		}
		const auto rotation = linalg::try_rotation(basis);
		if (!rotation)
		{
			return std::unexpected(rotation.error());
		}
		const auto offset = scale(linalg::apply(basis, eye.coordinates()), T{-1});
		if (!detail::finite(offset))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return Rigid<T, World, Camera>{*rotation, Displacement<T, Camera>{offset}};
	}

	namespace camera_detail
	{
		template <bool Perspective, ClipConvention Convention, typename Camera, detail::SupportedCoefficient T>
		[[nodiscard]] auto projection(Frustum<T> bounds) noexcept
			-> std::expected<Projective<T, Convention, Camera>, NumericError>
		{
			const auto [left, right, bottom, top, near_distance, far_distance] = bounds;
			if (!std::isfinite(left) || !std::isfinite(right) || !std::isfinite(bottom) || !std::isfinite(top) ||
			    !std::isfinite(near_distance) || !std::isfinite(far_distance))
			{
				return std::unexpected(NumericError::non_finite);
			}
			if (left >= right || bottom >= top || near_distance <= T{} || far_distance <= near_distance)
			{
				return std::unexpected(NumericError::invalid_argument);
			}
			constexpr auto low = Convention.depth == DepthRange::zero_to_one ? T{} : T{-1};
			constexpr auto high = T{1};
			constexpr auto near_depth = Convention.order == DepthOrder::forward ? low : high;
			constexpr auto far_depth = Convention.order == DepthOrder::forward ? high : low;
			constexpr auto sign = Convention.handedness == Handedness::right ? T{-1} : T{1};

			linalg::Mat4<double> matrix;
			const auto width = static_cast<double>(right) - static_cast<double>(left);
			const auto height = static_cast<double>(top) - static_cast<double>(bottom);
			const auto depth = static_cast<double>(far_distance) - static_cast<double>(near_distance);
			const auto x_center = (static_cast<double>(left) / width) + (static_cast<double>(right) / width);
			const auto y_center = (static_cast<double>(bottom) / height) + (static_cast<double>(top) / height);
			const auto dz = static_cast<double>(far_depth - near_depth) / depth;
			if constexpr (Perspective)
			{
				const auto near_over_depth = static_cast<double>(near_distance) * dz;
				matrix(0, 0) = 2.0 * (static_cast<double>(near_distance) / width);
				matrix(1, 1) = 2.0 * (static_cast<double>(near_distance) / height);
				matrix(0, 2) = -x_center * static_cast<double>(sign);
				matrix(1, 2) = -y_center * static_cast<double>(sign);
				matrix(2, 2) = (static_cast<double>(far_depth) + near_over_depth) * static_cast<double>(sign);
				matrix(2, 3) = -static_cast<double>(far_distance) * near_over_depth;
				matrix(3, 2) = sign;
			}
			else
			{
				matrix(0, 0) = 2.0 / width;
				matrix(1, 1) = 2.0 / height;
				matrix(0, 3) = -x_center;
				matrix(1, 3) = -y_center;
				matrix(2, 2) = dz * static_cast<double>(sign);
				matrix(2, 3) = static_cast<double>(near_depth) - (dz * static_cast<double>(near_distance));
				matrix(3, 3) = T{1};
			}
			Projective<T, Convention, Camera> result;
			constexpr auto count = linalg::Mat4<double>::shape_type::size;
			auto* output = result.matrix.coefficients().data();
			for (auto value : std::span{matrix.coefficients().data(), count})
			{
				if (!std::isfinite(value) || std::abs(value) > static_cast<double>(std::numeric_limits<T>::max()))
				{
					return std::unexpected(NumericError::out_of_range);
				}
				// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
				*output++ = static_cast<T>(value);
			}
			const auto& checked = result.matrix;
			if (checked(0, 0) == T{} || checked(1, 1) == T{} ||
			    (Perspective ? checked(2, 3) == T{} : checked(2, 2) == T{}))
			{
				return std::unexpected(NumericError::out_of_range);
			}
			return result;
		}

		template <typename To, typename From, detail::SupportedCoefficient T>
		[[nodiscard]] auto divide(const linalg::Vec4<T, From>& value) noexcept
			-> std::expected<Point<T, To>, NumericError>
		{
			if (!detail::finite(value))
			{
				return std::unexpected(NumericError::non_finite);
			}
			// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			const auto weight = value[3];
			if (weight == T{})
			{
				return std::unexpected(NumericError::zero_weight);
			}
			const auto coordinates = linalg::make_vec<T, To>(value[0] / weight, value[1] / weight, value[2] / weight);
			// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			if (!detail::finite(coordinates))
			{
				return std::unexpected(NumericError::out_of_range);
			}
			return Point<T, To>{coordinates};
		}

		template <detail::SupportedCoefficient T>
		[[nodiscard]] auto validate(Viewport<T> viewport) noexcept -> std::expected<void, NumericError>
		{
			if (!std::isfinite(viewport.x) || !std::isfinite(viewport.y) || !std::isfinite(viewport.width) ||
			    !std::isfinite(viewport.height))
			{
				return std::unexpected(NumericError::non_finite);
			}
			if (viewport.width <= T{} || viewport.height <= T{})
			{
				return std::unexpected(NumericError::invalid_argument);
			}
			return {};
		}
	} // namespace camera_detail

	/// Frustum bounds are specified at the near plane.
	template <ClipConvention Convention, typename Camera = frame::View, detail::SupportedCoefficient T>
	[[nodiscard]] auto perspective(Frustum<T> bounds) noexcept
		-> std::expected<Projective<T, Convention, Camera>, NumericError>
	{
		return camera_detail::projection<true, Convention, Camera>(bounds);
	}

	template <ClipConvention Convention, typename Camera = frame::View, detail::SupportedCoefficient T>
	[[nodiscard]] auto perspective_fov(T vertical_radians, T aspect, T near_distance, T far_distance) noexcept
		-> std::expected<Projective<T, Convention, Camera>, NumericError>
	{
		if (!std::isfinite(vertical_radians) || !std::isfinite(aspect) || !std::isfinite(near_distance) ||
		    !std::isfinite(far_distance))
		{
			return std::unexpected(NumericError::non_finite);
		}
		if (vertical_radians <= T{} || vertical_radians >= std::numbers::pi_v<T> || aspect <= T{} ||
		    near_distance <= T{} || far_distance <= near_distance)
		{
			return std::unexpected(NumericError::invalid_argument);
		}
		const auto height = static_cast<double>(near_distance) * std::tan(static_cast<double>(vertical_radians) / 2.0);
		const auto width = height * static_cast<double>(aspect);
		const auto limit = static_cast<double>(std::numeric_limits<T>::max());
		if (!std::isfinite(width) || height > limit || width > limit || static_cast<T>(height) == T{} ||
		    static_cast<T>(width) == T{})
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return perspective<Convention, Camera>(Frustum<T>{static_cast<T>(-width), static_cast<T>(width),
		                                                  static_cast<T>(-height), static_cast<T>(height),
		                                                  near_distance, far_distance});
	}

	/// Intrinsics refer to local image coordinates. Projected viewport coordinates are measured from its edges.
	template <ClipConvention Convention, typename Camera = frame::View, detail::SupportedCoefficient T>
	[[nodiscard]] auto perspective_intrinsics(CameraIntrinsics<T> camera, T near_distance, T far_distance) noexcept
		-> std::expected<Projective<T, Convention, Camera>, NumericError>
	{
		const auto [fx, fy, cx, cy, width, height, vertical, centers] = camera;
		if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(cx) || !std::isfinite(cy) ||
		    !std::isfinite(width) || !std::isfinite(height) || !std::isfinite(near_distance) ||
		    !std::isfinite(far_distance))
		{
			return std::unexpected(NumericError::non_finite);
		}
		if (fx <= T{} || fy <= T{} || width <= T{} || height <= T{} || near_distance <= T{} ||
		    far_distance <= near_distance)
		{
			return std::unexpected(NumericError::invalid_argument);
		}
		const auto half = centers == PixelCenters::integer ? 0.5 : 0.0;
		const auto center_x = static_cast<double>(cx) + half;
		const auto center_y = static_cast<double>(cy) + half;
		const auto positive_y = vertical == ScreenY::down ? center_y : static_cast<double>(height) - center_y;
		const auto zn = static_cast<double>(near_distance);
		const auto left = (-center_x / static_cast<double>(fx)) * zn;
		const auto right = ((static_cast<double>(width) - center_x) / static_cast<double>(fx)) * zn;
		const auto bottom = ((positive_y - static_cast<double>(height)) / static_cast<double>(fy)) * zn;
		const auto top = (positive_y / static_cast<double>(fy)) * zn;
		const auto limit = static_cast<double>(std::numeric_limits<T>::max());
		for (const auto edge : {left, right, bottom, top})
		{
			if (!std::isfinite(edge) || std::abs(edge) > limit)
			{
				return std::unexpected(NumericError::out_of_range);
			}
		}
		if (static_cast<T>(left) >= static_cast<T>(right) || static_cast<T>(bottom) >= static_cast<T>(top))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return perspective<Convention, Camera>(Frustum<T>{static_cast<T>(left), static_cast<T>(right),
		                                                  static_cast<T>(bottom), static_cast<T>(top), near_distance,
		                                                  far_distance});
	}

	template <ClipConvention Convention, typename Camera = frame::View, detail::SupportedCoefficient T>
	[[nodiscard]] auto orthographic(Frustum<T> bounds) noexcept
		-> std::expected<Projective<T, Convention, Camera>, NumericError>
	{
		return camera_detail::projection<false, Convention, Camera>(bounds);
	}

	template <detail::SupportedCoefficient T, ClipConvention Convention, typename Camera>
	[[nodiscard]] auto to_clip(const Projective<T, Convention, Camera>& projection, Point<T, Camera> point) noexcept
		-> linalg::Vec4<T, ClipFrame<Convention, Camera>>
	{
		const auto& coords = point.coordinates();
		// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		return linalg::apply(projection.matrix, linalg::make_vec<T, Camera>(coords[0], coords[1], coords[2], T{1}));
	}

	template <detail::SupportedCoefficient T, ClipConvention Convention, typename Camera>
	[[nodiscard]] auto to_ndc(const linalg::Vec4<T, ClipFrame<Convention, Camera>>& clip) noexcept
		-> std::expected<NdcPosition<T, Convention, Camera>, NumericError>
	{
		return camera_detail::divide<NdcFrame<Convention, Camera>>(clip);
	}

	/// Screen depth is in the viewport's normalized [0, 1] convention. Values outside are not clipped.
	template <detail::SupportedCoefficient T, ClipConvention Convention, typename Camera>
	[[nodiscard]] auto to_screen(const NdcPosition<T, Convention, Camera>& point, Viewport<T> viewport) noexcept
		-> std::expected<ScreenPoint<T, Convention, Camera>, NumericError>
	{
		const auto status = camera_detail::validate(viewport);
		if (!status)
		{
			return std::unexpected(status.error());
		}
		const auto& coords = point.coordinates();
		if (!detail::finite(coords))
		{
			return std::unexpected(NumericError::non_finite);
		}
		const auto sign = viewport.vertical == ScreenY::up ? T{1} : T{-1};
		// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		const auto z = Convention.depth == DepthRange::zero_to_one ? coords[2] : (coords[2] + T{1}) / T{2};
		const auto result = linalg::make_vec<T, ScreenFrame<Convention, Camera>>(
			viewport.x + (((coords[0] + T{1}) / T{2}) * viewport.width),
			viewport.y + ((((sign * coords[1]) + T{1}) / T{2}) * viewport.height), z);
		// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		if (!detail::finite(result))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return ScreenPoint<T, Convention, Camera>{result};
	}

	template <detail::SupportedCoefficient T, ClipConvention Convention, typename Camera>
	[[nodiscard]] auto project(const Projective<T, Convention, Camera>& projection, Point<T, Camera> point,
	                           Viewport<T> viewport) noexcept
		-> std::expected<ScreenPoint<T, Convention, Camera>, NumericError>
	{
		const auto ndc = to_ndc(to_clip(projection, point));
		if (!ndc)
		{
			return std::unexpected(ndc.error());
		}
		return to_screen(*ndc, viewport);
	}

	template <detail::SupportedCoefficient T, ClipConvention Convention, typename Camera>
	struct Reconstruction
	{
		linalg::LinearMap<VectorSpace<4, ClipFrame<Convention, Camera>>, VectorSpace<4, Camera>, T> inverse;
	};

	template <detail::SupportedCoefficient T, ClipConvention Convention, typename Camera>
	[[nodiscard]] auto prepare_reconstruction(const Projective<T, Convention, Camera>& projection) noexcept
		-> std::expected<Reconstruction<T, Convention, Camera>, NumericError>
	{
		const auto inverse = linalg::try_inverse(projection.matrix);
		if (!inverse)
			return std::unexpected(inverse.error());
		return Reconstruction<T, Convention, Camera>{*inverse};
	}

	template <detail::SupportedCoefficient T, ClipConvention Convention, typename Camera>
	[[nodiscard]] auto view_z(const Projective<T, Convention, Camera>& projection,
	                          std::type_identity_t<T> depth) noexcept -> std::expected<T, NumericError>
	{
		if (!std::isfinite(depth) || !detail::finite(projection.matrix))
			return std::unexpected(NumericError::non_finite);
		const auto& p = projection.matrix;
		if (p(2, 0) != T{} || p(2, 1) != T{} || p(3, 0) != T{} || p(3, 1) != T{})
			return std::unexpected(NumericError::invalid_argument);
		const auto z = Convention.depth == DepthRange::zero_to_one ? depth : T{2} * depth - T{1};
		const auto denominator = z * p(3, 2) - p(2, 2);
		if (denominator == T{})
			return std::unexpected(NumericError::zero_divisor);
		const auto value = (p(2, 3) - z * p(3, 3)) / denominator;
		if (!std::isfinite(value))
			return std::unexpected(NumericError::out_of_range);
		return value;
	}

	template <detail::SupportedCoefficient T, ClipConvention Convention, typename Camera>
	[[nodiscard]] auto linear_depth(const Projective<T, Convention, Camera>& projection,
	                                std::type_identity_t<T> depth) noexcept -> std::expected<T, NumericError>
	{
		const auto z = view_z(projection, depth);
		if (!z)
			return std::unexpected(z.error());
		return Convention.handedness == Handedness::left ? *z : -*z;
	}

	template <detail::SupportedCoefficient T, ClipConvention Convention, typename Camera>
	[[nodiscard]] auto unproject(const Reconstruction<T, Convention, Camera>& reconstruction,
	                             const ScreenPoint<T, Convention, Camera>& screen, Viewport<T> viewport) noexcept
		-> std::expected<Point<T, Camera>, NumericError>
	{
		const auto status = camera_detail::validate(viewport);
		if (!status)
		{
			return std::unexpected(status.error());
		}
		const auto& coords = screen.coordinates();
		const auto sign = viewport.vertical == ScreenY::up ? T{1} : T{-1};
		// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		const auto z = Convention.depth == DepthRange::zero_to_one ? coords[2] : (T{2} * coords[2]) - T{1};
		const auto clip = linalg::make_vec<T, ClipFrame<Convention, Camera>>(
			(T{2} * ((coords[0] - viewport.x) / viewport.width)) - T{1},
			sign * ((T{2} * ((coords[1] - viewport.y) / viewport.height)) - T{1}), z, T{1});
		// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		return camera_detail::divide<Camera>(linalg::apply(reconstruction.inverse, clip));
	}

	template <detail::SupportedCoefficient T, ClipConvention Convention, typename Camera>
	[[nodiscard]] auto unproject(const Projective<T, Convention, Camera>& projection,
	                             const ScreenPoint<T, Convention, Camera>& screen, Viewport<T> viewport) noexcept
		-> std::expected<Point<T, Camera>, NumericError>
	{
		const auto status = camera_detail::validate(viewport);
		if (!status)
			return std::unexpected(status.error());
		const auto prepared = prepare_reconstruction(projection);
		if (!prepared)
			return std::unexpected(prepared.error());
		return unproject(*prepared, screen, viewport);
	}
} // namespace almond::math::geometry
