#pragma once

#include <cmath>
#include <expected>
#include <variant>

#include "almond/math/ga/cga3/rounds.hpp"
#include "almond/math/geometry/affine.hpp"

namespace almond::math::ga::cga3
{
	namespace conformal_detail
	{
		template <typename Frame>
		struct NullFrame {};
		template <typename Frame>
		using NullVector = linalg::Vec<double, 5, NullFrame<Frame>>;
		template <typename From, typename To>
		using NullMap = linalg::LinearMap<VectorSpace<5, NullFrame<From>>, VectorSpace<5, NullFrame<To>>, double>;

		inline constexpr std::size_t weight_slot = 3;
		inline constexpr std::size_t infinity_slot = 4;

		template <typename Frame>
		[[nodiscard]] auto encode(const linalg::Vec3<double, Frame>& xyz, double weight, double infinity) noexcept
			-> NullVector<Frame>
		{
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			return linalg::make_vec<double, NullFrame<Frame>>(xyz[0], xyz[1], xyz[2], weight, infinity);
		}

		template <typename Frame>
		[[nodiscard]] auto xyz(const NullVector<Frame>& value) noexcept -> linalg::Vec3<double, Frame>
		{
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			return linalg::make_vec<double, Frame>(value[0], value[1], value[2]);
		}

		template <typename Frame>
		[[nodiscard]] auto weight(const NullVector<Frame>& value) noexcept -> double
		{
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			return value[weight_slot];
		}

		template <typename Frame>
		[[nodiscard]] auto infinity(const NullVector<Frame>& value) noexcept -> double
		{
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			return value[infinity_slot];
		}

		template <typename Frame>
		[[nodiscard]] auto half_norm_squared(const linalg::Vec3<double, Frame>& value) noexcept -> double
		{
			return linalg::dot(scale(value, 0.5), value);
		}

		template <typename Frame>
		[[nodiscard]] auto translation_matrix(const linalg::Vec3<double, Frame>& translation) noexcept
			-> NullMap<Frame, Frame>
		{
			NullMap<Frame, Frame> result;
			for (std::size_t axis = 0; axis < weight_slot; ++axis)
			{
				result(axis, axis) = 1.0;
				// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
				result(axis, weight_slot) = translation[axis];
				result(infinity_slot, axis) = translation[axis];
				// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			}
			result(weight_slot, weight_slot) = 1.0;
			result(infinity_slot, weight_slot) = half_norm_squared(translation);
			result(infinity_slot, infinity_slot) = 1.0;
			return result;
		}

		template <typename T, typename From, typename To>
		[[nodiscard]] auto similarity_matrix(const geometry::Rigid<T, From, To>& rigid, double factor) noexcept
			-> NullMap<From, To>
		{
			const auto rotation = linalg::to_matrix(rigid.rotation);
			NullMap<From, To> oriented;
			for (std::size_t column = 0; column < weight_slot; ++column)
			{
				for (std::size_t row = 0; row < weight_slot; ++row)
				{
					oriented(row, column) = factor * static_cast<double>(rotation(row, column));
				}
			}
			oriented(weight_slot, weight_slot) = 1.0;
			oriented(infinity_slot, infinity_slot) = factor * factor;
			return linalg::compose(translation_matrix(wide(rigid.translation.coordinates())), oriented);
		}

		template <typename T, typename Frame>
		[[nodiscard]] auto encode_plane(const geometry::Plane<T, Frame>& plane) noexcept -> NullVector<Frame>
		{
			return encode(wide(plane.normal().coordinates()), 0.0, -static_cast<double>(plane.offset()));
		}

		template <typename Frame>
		[[nodiscard]] auto plane_from(const NullVector<Frame>& raw) noexcept
			-> std::expected<geometry::Plane<double, Frame>, NumericError>
		{
			if (!almond::math::detail::finite(raw))
			{
				return std::unexpected(NumericError::out_of_range);
			}
			const auto normal = xyz(raw);
			const auto length = linalg::length(normal);
			if (length == 0.0 || !std::isfinite(length))
			{
				return std::unexpected(NumericError::degenerate);
			}
			using WidePlane = geometry::Plane<double, Frame>;
			return WidePlane::make(geometry::Normal<double, Frame>{divide(normal, length)}, -infinity(raw) / length);
		}
	} // namespace conformal_detail

	/// A conformal action represented on the null coordinates (x,y,z,w,q).
	/// The associated vector is x e1 + y e2 + z e3 + w n0 + q n_infinity.
	template <almond::math::detail::SupportedCoefficient T = float, typename From = void, typename To = From>
	class ConformalMap
	{
		template <almond::math::detail::SupportedCoefficient, typename, typename>
		friend class ConformalMap;

	public:
		using Matrix = conformal_detail::NullMap<From, To>;

		/// Accept a projective multiple of a null-basis isometry. Retain the representative for composition.
		[[nodiscard]] static auto from_matrix(Matrix matrix,
		                                      double tolerance = 512 * std::numeric_limits<double>::epsilon()) noexcept
			-> std::expected<ConformalMap, NumericError>
		{
			if (!almond::math::detail::finite(matrix))
				return std::unexpected(NumericError::non_finite);
			if (!std::isfinite(tolerance) || tolerance < 0 || tolerance >= 0.2)
				return std::unexpected(NumericError::invalid_argument);
			auto gram = [&](std::size_t i, std::size_t j)
			{
				double value = -matrix(3, i) * matrix(4, j) - matrix(4, i) * matrix(3, j);
				for (std::size_t k = 0; k < 3; ++k)
					value += matrix(k, i) * matrix(k, j);
				return value;
			};
			double maximum{};
			for (std::size_t i = 0; i < 5; ++i)
				for (std::size_t j = 0; j < 5; ++j)
					maximum = std::max(maximum, std::abs(matrix(i, j)));
			if (maximum == 0)
				return std::unexpected(NumericError::singular);
			const auto raw = matrix;
			matrix = matrix / maximum;
			const double lambda = gram(0, 0);
			if (!(lambda > 0))
				return std::unexpected(NumericError::degenerate);
			const auto factor = std::sqrt(lambda);
			matrix = matrix / factor;
			for (std::size_t i = 0; i < 5; ++i)
				for (std::size_t j = i; j < 5; ++j)
				{
					const double target = (i == j && i < 3) ? 1.0 : ((i == 3 && j == 4) ? -1.0 : 0.);
					const auto value = gram(i, j);
					if (!std::isfinite(value) || std::abs(value - target) > tolerance)
						return std::unexpected(NumericError::invalid_argument);
				}
			return checked(raw, maximum * factor);
		}
		[[nodiscard]] static auto reflection(const geometry::Plane<T, From>& plane) noexcept
			-> std::expected<ConformalMap, NumericError>
		requires std::same_as<From, To>
		{
			using namespace conformal_detail;
			const auto p = plane_from(encode_plane(plane));
			if (!p)
				return std::unexpected(p.error());
			const auto v = encode_plane(*p);
			Matrix h;
			for (std::size_t i = 0; i < 5; ++i)
				for (std::size_t j = 0; j < 5; ++j)
				{
					const auto dual = j < 3 ? v.at({j}) : -v.at({7 - j});
					h(i, j) = (i == j ? 1. : 0.) - 2 * v.at({i}) * dual;
				}
			return checked(h, 1.);
		}
		[[nodiscard]] auto orthogonal_matrix() const noexcept
		{
			using A = VectorSpace<5, From>;
			using B = VectorSpace<5, To>;
			linalg::LinearMap<A, VectorSpace<5, conformal_detail::NullFrame<From>>, double> to_null;
			linalg::LinearMap<VectorSpace<5, conformal_detail::NullFrame<To>>, B, double> from_null;
			for (std::size_t i = 0; i < 3; ++i)
				to_null(i, i) = from_null(i, i) = 1;
			to_null(3, 3) = -1;
			to_null(3, 4) = 1;
			to_null(4, 3) = to_null(4, 4) = 0.5;
			from_null(3, 3) = -0.5;
			from_null(4, 3) = 0.5;
			from_null(3, 4) = from_null(4, 4) = 1;
			return linalg::compose(from_null, linalg::compose(matrix_ / norm_factor_, to_null));
		}

		[[nodiscard]] static auto from_rigid(const geometry::Rigid<T, From, To>& rigid) noexcept
			-> std::expected<ConformalMap, NumericError>
		{
			if (!almond::math::detail::finite(rigid.translation.coordinates()))
			{
				return std::unexpected(NumericError::non_finite);
			}
			return checked(conformal_detail::similarity_matrix(rigid, 1.0), 1.0);
		}

		[[nodiscard]] static auto from_similarity(const geometry::Similarity<T, From, To>& similarity) noexcept
			-> std::expected<ConformalMap, NumericError>
		{
			const auto factor = static_cast<double>(similarity.factor());
			if ((factor * factor) == 0.0)
			{
				return std::unexpected(NumericError::out_of_range);
			}
			return checked(conformal_detail::similarity_matrix(similarity.rigid(), factor), factor);
		}

		[[nodiscard]] static auto inversion(Point<T, From> center, T radius) noexcept
			-> std::expected<ConformalMap, NumericError>
		requires std::same_as<From, To>
		{
			if (!std::isfinite(radius))
			{
				return std::unexpected(NumericError::non_finite);
			}
			if (radius <= T{})
			{
				return std::unexpected(NumericError::invalid_argument);
			}
			using namespace conformal_detail;
			const auto radius_squared = static_cast<double>(radius) * static_cast<double>(radius);
			if (!std::isfinite(radius_squared) || radius_squared == 0.0)
			{
				return std::unexpected(NumericError::out_of_range);
			}
			Matrix swap;
			for (std::size_t axis = 0; axis < weight_slot; ++axis)
			{
				swap(axis, axis) = 1.0;
			}
			// Twisted action of the sphere versor on vectors. It swaps the null directions reciprocally.
			swap(weight_slot, infinity_slot) = 2.0 / radius_squared;
			swap(infinity_slot, weight_slot) = 0.5 * radius_squared;
			const auto offset = wide(center.cartesian().coordinates());
			return checked(linalg::compose(translation_matrix(offset),
			                               linalg::compose(swap, translation_matrix(scale(offset, -1.0)))),
			               1.0);
		}

		template <typename Source>
		[[nodiscard]] auto after(const ConformalMap<T, Source, From>& before) const noexcept
			-> std::expected<ConformalMap<T, Source, To>, NumericError>
		{
			return ConformalMap<T, Source, To>::checked(linalg::compose(matrix_, before.matrix()),
			                                            norm_factor_ * before.norm_factor());
		}

		[[nodiscard]] constexpr auto matrix() const& noexcept -> const Matrix&
		{
			return matrix_;
		}
		[[nodiscard]] constexpr auto norm_factor() const noexcept -> double
		{
			return norm_factor_;
		}

	private:
		[[nodiscard]] static auto checked(Matrix matrix, double factor) noexcept
			-> std::expected<ConformalMap, NumericError>
		{
			if (!almond::math::detail::finite(matrix) || !std::isfinite(factor) || factor == 0.0)
			{
				return std::unexpected(NumericError::out_of_range);
			}
			return ConformalMap{matrix, factor};
		}

		constexpr ConformalMap(Matrix matrix, double norm_factor) noexcept : matrix_{matrix}, norm_factor_{norm_factor}
		{}
		Matrix matrix_;
		double norm_factor_;
	};

	template <almond::math::detail::SupportedCoefficient T, typename From, typename Middle, typename To>
	[[nodiscard]] auto compose(const ConformalMap<T, Middle, To>& after,
	                           const ConformalMap<T, From, Middle>& before) noexcept
		-> std::expected<ConformalMap<T, From, To>, NumericError>
	{
		return after.after(before);
	}

	template <typename Frame>
	struct PointAtInfinity {};
	template <typename T, typename Frame>
	using PointImage = std::variant<Point<T, Frame>, PointAtInfinity<Frame>>;
	template <typename T, typename Frame>
	using SurfaceImage = std::variant<Sphere<T, Frame>, geometry::Plane<T, Frame>>;
	template <typename T, typename Frame>
	using CircleImage = std::variant<Circle<T, Frame>, geometry::Line<T, Frame>>;

	namespace conformal_detail
	{
		template <typename T, typename Frame>
		[[nodiscard]] auto lift(Point<T, Frame> point) noexcept -> NullVector<Frame>
		{
			const auto coordinates = wide(point.cartesian().coordinates());
			return encode(coordinates, 1.0, half_norm_squared(coordinates));
		}

		template <typename T, typename Frame>
		[[nodiscard]] auto point_from(const linalg::Vec3<double, Frame>& point) noexcept
			-> std::expected<Point<T, Frame>, NumericError>
		{
			return narrow<T>(point).and_then(
				[](auto coords)
				{
					return Point<T, Frame>::make(geometry::Point<T, Frame>{coords});
				});
		}

		template <typename T, typename Frame>
		[[nodiscard]] auto classify_point(const NullVector<Frame>& vector) noexcept
			-> std::expected<PointImage<T, Frame>, NumericError>
		{
			if (!almond::math::detail::finite(vector))
			{
				return std::unexpected(NumericError::out_of_range);
			}
			const auto w = weight(vector);
			if (w == 0.0)
			{
				if (linalg::length(xyz(vector)) == 0.0 && infinity(vector) != 0.0)
				{
					return PointImage<T, Frame>{PointAtInfinity<Frame>{}};
				}
				return std::unexpected(NumericError::degenerate);
			}
			return point_from<T>(divide(xyz(vector), w))
			    .transform(
					[](auto point)
					{
						return PointImage<T, Frame>{point};
					});
		}


		template <typename T, typename Frame>
		[[nodiscard]] auto encode_sphere(const Sphere<T, Frame>& sphere) noexcept -> NullVector<Frame>
		{
			const auto center = wide(sphere.center().cartesian().coordinates());
			const auto radius = static_cast<double>(sphere.radius());
			return encode(center, 1.0, half_norm_squared(center) - (0.5 * radius * radius));
		}


		template <typename T, typename Frame>
		[[nodiscard]] auto classify_surface(const NullVector<Frame>& raw, double size) noexcept
			-> std::expected<SurfaceImage<T, Frame>, NumericError>
		{
			if (!almond::math::detail::finite(raw))
			{
				return std::unexpected(NumericError::out_of_range);
			}
			const auto w = weight(raw);
			if (w == 0.0)
			{
				return plane_from(raw).and_then(
					[](const auto& plane) -> std::expected<SurfaceImage<T, Frame>, NumericError>
					{
						const auto normal = narrow<T>(plane.normal().coordinates());
						if (!normal || !representable<T>(plane.offset()))
						{
							return std::unexpected(NumericError::out_of_range);
						}
						return geometry::Plane<T, Frame>::make(geometry::Normal<T, Frame>{*normal},
						                                       static_cast<T>(plane.offset()))
						    .transform(
								[](const auto& value)
								{
									return SurfaceImage<T, Frame>{value};
								});
					});
			}
			const auto radius = size / std::abs(w);
			if (!representable<T>(radius))
			{
				return std::unexpected(NumericError::out_of_range);
			}
			return point_from<T>(divide(xyz(raw), w))
			    .and_then(
					[radius](auto point)
					{
						return Sphere<T, Frame>::make(point, static_cast<T>(radius))
						    .transform(
								[](auto sphere)
								{
									return SurfaceImage<T, Frame>{sphere};
								});
					});
		}
	} // namespace conformal_detail

	template <almond::math::detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto apply(const ConformalMap<T, From, To>& map, Point<T, From> point) noexcept
		-> std::expected<PointImage<T, To>, NumericError>
	{
		return conformal_detail::classify_point<T>(linalg::apply(map.matrix(), conformal_detail::lift(point)));
	}

	template <almond::math::detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto apply(const ConformalMap<T, From, To>& map, PointAtInfinity<From>) noexcept
		-> std::expected<PointImage<T, To>, NumericError>
	{
		return conformal_detail::classify_point<T>(
			linalg::apply(map.matrix(), conformal_detail::encode(linalg::Vec3<double, From>{}, 0.0, 1.0)));
	}

	template <almond::math::detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto apply(const ConformalMap<T, From, To>& map, const Sphere<T, From>& sphere) noexcept
		-> std::expected<SurfaceImage<T, To>, NumericError>
	{
		using namespace conformal_detail;
		return classify_surface<T>(linalg::apply(map.matrix(), encode_sphere(sphere)),
		                           map.norm_factor() * static_cast<double>(sphere.radius()));
	}

	template <almond::math::detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto apply(const ConformalMap<T, From, To>& map, const geometry::Plane<T, From>& plane) noexcept
		-> std::expected<SurfaceImage<T, To>, NumericError>
	{
		using namespace conformal_detail;
		return classify_surface<T>(linalg::apply(map.matrix(), encode_plane(plane)),
		                           map.norm_factor() * linalg::length(wide(plane.normal().coordinates())));
	}

	template <almond::math::detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto apply(const ConformalMap<T, From, To>& map, const Circle<T, From>& circle) noexcept
		-> std::expected<CircleImage<T, To>, NumericError>
	{
		using namespace conformal_detail;
		const auto center = wide(circle.center().cartesian().coordinates());
		const auto normal = wide(circle.normal().coordinates());
		const auto radius = static_cast<double>(circle.radius());
		const auto surface_a = linalg::apply(map.matrix(), encode(normal, 0.0, linalg::dot(center, normal)));
		const auto surface_b =
			linalg::apply(map.matrix(), encode(center, 1.0, half_norm_squared(center) - (0.5 * radius * radius)));
		const auto wa = weight(surface_a);
		const auto wb = weight(surface_b);
		if (!almond::math::detail::finite(surface_a) || !almond::math::detail::finite(surface_b))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		if (wa == 0.0 && wb == 0.0)
		{
			const auto first = plane_from(surface_a);
			const auto second = plane_from(surface_b);
			if (!first || !second)
			{
				return std::unexpected(NumericError::degenerate);
			}
			const auto a = first->normal().coordinates();
			const auto b = second->normal().coordinates();
			const auto axis = linalg::cross(a, b);
			const auto length_squared = linalg::dot(axis, axis);
			if (length_squared == 0.0)
			{
				return std::unexpected(NumericError::degenerate);
			}
			const auto center_line =
				divide(linalg::cross(scale(a, second->offset()) - scale(b, first->offset()), axis), length_squared);
			const auto start = narrow<T>(center_line);
			const auto direction = narrow<T>(axis);
			if (!start || !direction)
			{
				return std::unexpected(NumericError::out_of_range);
			}
			const auto unit = geometry::UnitDirection<T, To>::make(geometry::Direction<T, To>{*direction});
			if (!unit)
			{
				return std::unexpected(unit.error());
			}
			return geometry::Line<T, To>::make(geometry::Point<T, To>{*start}, *unit)
			    .transform(
					[](auto line)
					{
						return CircleImage<T, To>{line};
					});
		}
		const auto use_b = std::abs(wa) <= std::abs(wb);
		const auto& sphere = use_b ? surface_b : surface_a;
		const auto& other = use_b ? surface_a : surface_b;
		const auto w = weight(sphere);
		const auto plane = plane_from(other - scale(sphere, weight(other) / w));
		if (!plane)
		{
			return std::unexpected(plane.error());
		}
		const auto new_normal = plane->normal().coordinates();
		const auto sphere_center = divide(xyz(sphere), w);
		const auto sphere_radius = (use_b ? radius : 1.0) * map.norm_factor() / std::abs(w);
		const auto distance = linalg::dot(new_normal, sphere_center) + plane->offset();
		const auto radial = (sphere_radius - std::abs(distance)) * (sphere_radius + std::abs(distance));
		if (radial <= 0.0)
		{
			return std::unexpected(NumericError::degenerate);
		}
		const auto new_radius = std::sqrt(radial);
		const auto new_center = point_from<T>(sphere_center - scale(new_normal, distance));
		const auto new_unit_normal = narrow<T>(new_normal);
		if (!new_center || !new_unit_normal || !representable<T>(new_radius))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return Circle<T, To>::make(*new_center, geometry::Normal<T, To>{*new_unit_normal}, static_cast<T>(new_radius))
		    .transform(
				[](auto value)
				{
					return CircleImage<T, To>{value};
				});
	}

	template <almond::math::detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto apply(const ConformalMap<T, From, To>& map, const TangentAt<T, From>& tangent) noexcept
		-> std::expected<TangentAt<T, To>, NumericError>
	{
		using namespace conformal_detail;
		const auto raw = linalg::apply(map.matrix(), lift(tangent.contact()));
		const auto w = weight(raw);
		if (w == 0.0)
		{
			return std::unexpected(NumericError::at_infinity);
		}
		const auto contact = divide(xyz(raw), w);
		const auto point = point_from<T>(contact);
		if (!point)
		{
			return std::unexpected(point.error());
		}
		const auto direction = wide(tangent.tangent().coordinates());
		const auto x = wide(tangent.contact().cartesian().coordinates());
		const auto derivative = linalg::apply(map.matrix(), encode(direction, 0.0, linalg::dot(x, direction)));
		const auto output = narrow<T>(divide(xyz(derivative) - scale(contact, weight(derivative)), w));
		return output.and_then(
			[&](auto value)
			{
				return TangentAt<T, To>::make(*point, geometry::Displacement<T, To>{value});
			});
	}
} // namespace almond::math::ga::cga3
