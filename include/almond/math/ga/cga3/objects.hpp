#pragma once
#include "almond/math/exterior/blade.hpp"
#include "almond/math/ga/cga3/coordinates.hpp"
#include "almond/math/ga/homogeneous.hpp"
namespace almond::math::ga::cga3
{
	template <typename T, typename F = void>
	struct PointPair
	{
		Point<T, F> first, second;
	};

	/// In Cl(4,1), I squared is -1. Dualization is right multiplication by -I.
	template <typename T, typename F, std::size_t... M>
	[[nodiscard]] constexpr auto to_ipns(const SparseMV<Cga3<F>, T, M...>& opns) noexcept
	{
		return geometric_product(opns, SparseMV<Cga3<F>, T, 31>{{-1}});
	}
	template <typename T, typename F, std::size_t... M>
	[[nodiscard]] constexpr auto to_opns(const SparseMV<Cga3<F>, T, M...>& ipns) noexcept
	{
		return geometric_product(ipns, SparseMV<Cga3<F>, T, 31>{{1}});
	}
	template <typename T, typename F>
	[[nodiscard]] auto encode_ipns(const geometry::Plane<T, F>& plane) noexcept
	{
		const auto v = plane.normal().coordinates();
		return orthogonal_coordinates(
			linalg::make_vec<T, conformal_detail::NullFrame<F>>(v[0], v[1], v[2], T{}, -plane.offset()));
	}
	template <typename T, typename F>
	[[nodiscard]] auto encode_ipns(const Sphere<T, F>& sphere) noexcept
		-> std::expected<ConformalVector<T, F>, NumericError>
	{
		const auto v = conformal_detail::encode_sphere(sphere);
		if (!conformal_detail::representable<T>(v[4]))
			return std::unexpected(NumericError::out_of_range);
		return orthogonal_coordinates(linalg::make_vec<T, conformal_detail::NullFrame<F>>(
			static_cast<T>(v[0]), static_cast<T>(v[1]), static_cast<T>(v[2]), T{1}, static_cast<T>(v[4])));
	}
	template <typename T, typename F>
	[[nodiscard]] auto encode_ipns(const Circle<T, F>& circle) noexcept
		-> std::expected<Homogeneous<Cga3<F>, 2, T>, NumericError>
	{
		auto sphere = Sphere<T, F>::make(circle.center(), circle.radius());
		auto plane = geometry::Plane<T, F>::make(
			circle.normal(), -linalg::dot(circle.normal().coordinates(), circle.center().cartesian().coordinates()));
		if (!plane)
			return std::unexpected(plane.error());
		auto a = encode_ipns(*sphere), b = encode_ipns(*plane);
		if (!a || !b)
			return std::unexpected(!a ? a.error() : b.error());
		return wedge(*a, *b);
	}
	template <typename T, typename F>
	[[nodiscard]] auto encode_ipns(const geometry::Line<T, F>& line) noexcept
		-> std::expected<Homogeneous<Cga3<F>, 2, T>, NumericError>
	{
		const auto d = line.axis().direction().coordinates();
		const auto m = linalg::cross(line.origin().coordinates(), d);
		if (!almond::math::detail::finite(m))
			return std::unexpected(NumericError::out_of_range);
		// P(x) wedge (d,0,0) wedge infinity, with spatial part x wedge d.
		const ConformalVector<T, F> p{{line.origin().coordinates()[0], line.origin().coordinates()[1],
		                               line.origin().coordinates()[2], T{-0.5}, T{0.5}}};
		return to_ipns(wedge(wedge(p, ConformalVector<T, F>{{d[0], d[1], d[2], 0, 0}}), n_infinity<T, F>()));
	}
	template <typename T, typename F>
	[[nodiscard]] auto encode_ipns(const PointPair<T, F>& pair) noexcept
		-> std::expected<Homogeneous<Cga3<F>, 3, T>, NumericError>
	{
		auto a = up(pair.first), b = up(pair.second);
		if (!a || !b)
			return std::unexpected(!a ? a.error() : b.error());
		auto points = wedge(*a, *b);
		if (!std::ranges::all_of(points.coefficients(),
		                         [](T x)
		                         {
									 return std::isfinite(x);
								 }))
			return std::unexpected(NumericError::out_of_range);
		if (std::ranges::all_of(points.coefficients(),
		                        [](T x)
		                        {
									return x == 0;
								}))
			return std::unexpected(NumericError::degenerate);
		return to_ipns(points);
	}
	template <typename Object>
	[[nodiscard]] auto encode_opns(const Object& x) noexcept
	{
		return encode_ipns(x).transform(
			[](const auto& value)
			{
				return to_opns(value);
			});
	}
	template <typename T, typename F>
	using Object =
		std::variant<PointPair<T, F>, Circle<T, F>, geometry::Line<T, F>, Sphere<T, F>, geometry::Plane<T, F>>;

	template <typename T, typename F, std::size_t First, std::size_t... M>
	requires(((std::popcount(First) == std::popcount(M)) && ...) && std::popcount(First) >= 1 &&
	         std::popcount(First) <= 3)
	[[nodiscard]] auto decode_ipns(const SparseMV<Cga3<F>, T, First, M...>& ipns) noexcept
		-> std::expected<Object<T, F>, NumericError>
	{
		constexpr std::size_t k = std::popcount(First);
		constexpr auto eps = 128 * std::numeric_limits<T>::epsilon();
		using Vec = linalg::Vec3<T, F>;
		auto blade = exterior::Blade<VectorSpace<5, F>, k, T>::make(exterior_part<k>(ipns), {0, eps});
		if (!blade)
			return std::unexpected(blade.error());
		// Each IPNS factor describes n.x - q - w |x|²/2 = 0.
		// Eliminate the quadratic term, then orthogonalize the remaining plane equations.
		std::array<Vec, k> normals{};
		std::array<T, k> w{}, q{};
		std::size_t pivot{};
		for (std::size_t i = 0; i < k; ++i)
		{
			const auto& f = blade->factors().at(i);
			normals.at(i) = linalg::make_vec<T, F>(f[0], f[1], f[2]);
			w.at(i) = f[4] - f[3];
			q.at(i) = std::midpoint(f[3], f[4]);
			if (std::abs(w.at(i)) > std::abs(w.at(pivot)))
				pivot = i;
		}
		const bool round = std::abs(w.at(pivot)) > eps;
		Vec center;
		T r2{}, scale{};
		if (round)
		{
			center = normals.at(pivot) / w.at(pivot);
			scale = linalg::dot(center, center);
			r2 = scale - 2 * q.at(pivot) / w.at(pivot);
		}
		std::array<Vec, 3> axes{};
		std::array<T, 3> offsets{};
		std::size_t count{};
		for (std::size_t i = 0; i < k; ++i)
		{
			if (round && i == pivot)
				continue;
			const T ratio = round ? w.at(i) / w.at(pivot) : T{};
			auto normal = normals.at(i) - normals.at(pivot) * ratio;
			T offset = q.at(i) - q.at(pivot) * ratio;
			for (std::size_t j = 0; j < count; ++j)
			{
				const T dot = linalg::dot(normal, axes.at(j));
				normal = normal - axes.at(j) * dot;
				offset -= offsets.at(j) * dot;
			}
			const auto length = linalg::length(normal);
			if (!(length > eps))
				return std::unexpected(NumericError::at_infinity);
			normal = normal / length;
			offset /= length;
			axes.at(count) = normal;
			offsets.at(count++) = offset;
			const auto distance = offset - linalg::dot(center, normal);
			center = center + normal * distance;
			r2 -= distance * distance;
		}
		if (!round)
		{
			if constexpr (k == 1)
				return geometry::Plane<T, F>::make(geometry::Normal<T, F>{axes[0]}, -offsets[0]);
			if constexpr (k == 2)
			{
				auto direction =
					geometry::UnitDirection<T, F>::make(geometry::Direction<T, F>{linalg::cross(axes[0], axes[1])});
				if (!direction)
					return std::unexpected(direction.error());
				return geometry::Line<T, F>::make(geometry::Point<T, F>{center}, *direction);
			}
			return std::unexpected(NumericError::at_infinity);
		}
		if (r2 < -eps * std::max(T{1}, scale))
			return std::unexpected(NumericError::imaginary);
		if (r2 <= 0)
			return std::unexpected(NumericError::degenerate);
		const auto radius = std::sqrt(r2);
		const auto origin = Point<T, F>::make(geometry::Point<T, F>{center});
		if (!origin)
			return std::unexpected(origin.error());
		if constexpr (k == 1)
			return Sphere<T, F>::make(*origin, radius);
		if constexpr (k == 2)
			return Circle<T, F>::make(*origin, geometry::Normal<T, F>{axes[0]}, radius);
		const auto delta = linalg::cross(axes[0], axes[1]) * radius;
		auto a = Point<T, F>::make(geometry::Point<T, F>{center - delta}),
			 b = Point<T, F>::make(geometry::Point<T, F>{center + delta});
		if (!a || !b)
			return std::unexpected(NumericError::out_of_range);
		return PointPair<T, F>{*a, *b};
	}
	template <typename Blade>
	[[nodiscard]] auto decode_opns(const Blade& x) noexcept
	{
		return decode_ipns(to_ipns(x));
	}
} // namespace almond::math::ga::cga3
