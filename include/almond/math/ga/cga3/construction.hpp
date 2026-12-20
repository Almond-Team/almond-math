#pragma once
#include "almond/math/ga/cga3/objects.hpp"

namespace almond::math::ga::cga3
{
	template <typename T, typename F>
	[[nodiscard]] auto line_through(Point<T, F> a, Point<T, F> b) noexcept
	{
		return geometry::Line<T, F>::through(a.cartesian(), b.cartesian());
	}
	template <typename T, typename F>
	[[nodiscard]] auto plane_through(Point<T, F> a, Point<T, F> b, Point<T, F> c) noexcept
		-> std::expected<geometry::Plane<T, F>, NumericError>
	{
		const auto u = linalg::try_normalize((b.cartesian() - a.cartesian()).coordinates()),
				   v = linalg::try_normalize((c.cartesian() - a.cartesian()).coordinates());
		if (!u || !v)
			return std::unexpected(NumericError::degenerate);
		const auto normal = linalg::cross(*u, *v);
		if (linalg::length(normal) <= 32 * std::numeric_limits<T>::epsilon())
			return std::unexpected(NumericError::degenerate);
		return geometry::Plane<T, F>::make(geometry::Normal<T, F>{normal},
		                                   -linalg::dot(normal, a.cartesian().coordinates()));
	}
	template <typename T, typename F>
	[[nodiscard]] auto sphere_through(Point<T, F> a, Point<T, F> b, Point<T, F> c, Point<T, F> d) noexcept
		-> std::expected<Sphere<T, F>, NumericError>
	{
		// In coordinates relative to a, equal squared distances give D center = diag(D D^T)/2.
		using V = VectorSpace<3, F>;
		linalg::LinearMap<V, V, T> edges;
		Element<V, T> rhs;
		const std::array points{b, c, d};
		T scale{};
		for (std::size_t j = 0; j < 3; ++j)
		{
			const auto delta = (points.at(j).cartesian() - a.cartesian()).coordinates();
			scale = std::max(scale, linalg::length(delta));
			linalg::set_column(edges, j, delta);
		}
		if (!std::isfinite(scale) || scale == 0)
			return std::unexpected(NumericError::degenerate);
		const auto scaled = edges / scale;
		for (std::size_t j = 0; j < 3; ++j)
		{
			auto v = linalg::column(scaled, j);
			rhs.at({j}) = linalg::dot(v, v) / 2;
		}
		auto f = linalg::qr(linalg::transpose(scaled));
		if (!f)
			return std::unexpected(f.error());
		auto solution = linalg::least_squares(*f, rhs);
		if (!solution)
			return std::unexpected(solution.error() == NumericError::singular ? NumericError::degenerate :
			                                                                    solution.error());
		auto center = Point<T, F>::make(a.cartesian() + geometry::Displacement<T, F>{*solution * scale});
		if (!center)
			return std::unexpected(center.error());
		return Sphere<T, F>::make(*center, linalg::length(*solution) * scale);
	}
	template <typename T, typename F>
	[[nodiscard]] auto tangent_at(const Sphere<T, F>& sphere, Point<T, F> p) noexcept
		-> std::expected<geometry::Plane<T, F>, NumericError>
	{
		const auto n = (p.cartesian() - sphere.center().cartesian()).coordinates() / sphere.radius();
		if (std::abs(linalg::length(n) - 1) > 64 * std::numeric_limits<T>::epsilon())
			return std::unexpected(NumericError::invalid_argument);
		return geometry::Plane<T, F>::make(geometry::Normal<T, F>{n}, -linalg::dot(n, p.cartesian().coordinates()));
	}
	template <typename T, typename F, std::size_t... M>
	[[nodiscard]] auto incident_opns(const SparseMV<Cga3<F>, T, M...>& blade, Point<T, F> p,
	                                 T tol = 64 * std::numeric_limits<T>::epsilon()) noexcept
		-> std::expected<bool, NumericError>
	{
		auto x = up(p);
		if (!x)
			return std::unexpected(x.error());
		auto normalized = blade;
		T size{};
		for (auto value : blade.coefficients())
		{
			if (!std::isfinite(value))
				return std::unexpected(NumericError::non_finite);
			size = std::max(size, std::abs(value));
		}
		if (!size)
			return std::unexpected(NumericError::degenerate);
		for (auto& value : normalized.coefficients())
			value /= size;
		auto residual = wedge(*x, normalized);
		T scale = 1;
		for (auto value : x->coefficients())
			scale = std::max(scale, std::abs(value));
		return std::ranges::all_of(residual.coefficients(),
		                           [&](T v)
		                           {
									   return std::abs(v) <= tol * scale;
								   });
	}
} // namespace almond::math::ga::cga3
