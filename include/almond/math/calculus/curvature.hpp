#pragma once
#include "almond/math/calculus/connection.hpp"

namespace almond::math::calculus
{
	template <class V, class T>
	struct Curvature
	{
		static constexpr auto n = space_traits<V>::dimension;
		using Matrix = linalg::LinearMap<V, V, T>;
		using Vector = Element<V, T>;
		std::array<std::array<Matrix, n>, n> riemann{};
		linalg::LinearMap<V, dual_t<V>, T> ricci{}, metric{};
		T scalar{};
		auto apply(const Vector& x, const Vector& y, const Vector& z) const
		{
			Vector out;
			for (std::size_t i = 0; i < n; ++i)
				for (std::size_t j = 0; j < n; ++j)
					out += linalg::apply(riemann[i][j], z) * (x[i] * y[j]);
			return out;
		}
		auto sectional(const Vector& x, const Vector& y) const -> std::expected<T, NumericError>
		{
			auto inner = [&](auto& a, auto& b)
			{
				auto f = linalg::apply(metric, a);
				T r{};
				for (std::size_t i = 0; i < n; ++i)
					r += f[i] * b[i];
				return r;
			};
			auto scale = inner(x, x) * inner(y, y), cross = inner(x, y), area2 = scale - cross * cross;
			if (!std::isfinite(area2))
				return std::unexpected(NumericError::non_finite);
			if (area2 <= T(64) * std::numeric_limits<T>::epsilon() * scale)
				return std::unexpected(NumericError::degenerate);
			const auto z = apply(x, y, y);
			return inner(z, x) / area2;
		}
	};
	template <class Op>
	auto curvature(const Op& op, const typename Op::Point& p)
		-> std::expected<Curvature<typename Op::V, typename Op::T>, NumericError>
	{
		constexpr auto n = Op::n;
		return op.evaluate(
			[&](const auto& x)
			{
				Curvature<typename Op::V, typename Op::T> r;
				auto geom = op.geometry(x);
				r.metric = geom.flat;
				auto gamma = christoffel(op, x);
				auto derivative = [&](std::size_t i, std::size_t j)
				{
					return op.partial(
						[&](const auto& y)
						{
							return christoffel(op, y)[j];
						},
						x, i);
				};
				for (std::size_t i = 0; i < n; ++i)
					for (std::size_t j = i + 1; j < n; ++j)
					{
						auto& a = r.riemann[i][j];
						a = derivative(i, j) - derivative(j, i) + linalg::compose(gamma[i], gamma[j]) -
						    linalg::compose(gamma[j], gamma[i]);
						if (!fd::finite(a))
							throw local::Failure{NumericError::non_finite};
						r.riemann[j][i] = a * typename Op::T(-1);
						for (std::size_t k = 0; k < n; ++k)
						{
							r.ricci(j, k) += a(i, k);
							r.ricci(i, k) -= a(j, k);
						}
					}
				r.scalar = linalg::trace(linalg::compose(geom.sharp, r.ricci));
				if (!std::isfinite(r.scalar))
					throw local::Failure{NumericError::non_finite};
				return r;
			},
			p);
	}
	template <class C>
	struct ImmersionCurvature
	{
		using T = typename C::Scalar;
		using V = typename C::Local;
		using M = linalg::LinearMap<V, V, T>;
		M first, second, shape;
		Element<typename C::World, T> normal;
		T gaussian, mean;
		std::array<T, 2> principal;
		/// One rank-two projector at an umbilic, two rank-one projectors otherwise.
		std::array<M, 2> eigenspaces;
		std::size_t distinct;
	};
	template <class C>
	requires(C::DomainType::dimension == 2 && space_traits<typename C::World>::dimension == 3)
	auto immersion_curvature(const C& map, const typename C::Arguments& p, Orientation o = Orientation::positive)
		-> std::expected<ImmersionCurvature<C>, NumericError>
	{
		using T = typename C::Scalar;
		using V = typename C::Local;
		auto jet = coordinates::prepare_jet(map, p, o);
		if (!jet)
			return std::unexpected(jet.error());
		const auto& f = jet->frame;
		ImmersionCurvature<C> r{};
		r.first = f.gram;
		r.normal = linalg::cross(linalg::column(f.jacobian, 0), linalg::column(f.jacobian, 1)) *
		           ((o == Orientation::positive ? T(1) : T(-1)) / f.density);
		for (std::size_t i = 0; i < 2; ++i)
			for (std::size_t j = 0; j < 2; ++j)
				r.second(i, j) = linalg::dot(r.normal, linalg::column(jet->second[i], j));
		// B maps orthonormal coefficients back to parameter coordinates, B^T G B = I.
		typename ImmersionCurvature<C>::M b;
		b(0, 0) = 1 / std::sqrt(r.first(0, 0));
		b(1, 1) = 1 / (b(0, 0) * f.density);
		b(0, 1) = -b(1, 1) * r.first(0, 1) / r.first(0, 0);
		auto dual = linalg::transpose(b);
		auto s = linalg::compose(dual, linalg::compose(r.second, b));
		r.shape = linalg::compose(b, linalg::compose(dual, r.second));
		r.mean = linalg::trace(s) / 2;
		auto gap = std::hypot((s(0, 0) - s(1, 1)) / 2, s(0, 1));
		r.principal = {r.mean - gap, r.mean + gap};
		r.gaussian = r.principal[0] * r.principal[1];
		if (!std::isfinite(r.gaussian) || !fd::finite(r.shape))
			return std::unexpected(NumericError::non_finite);
		auto id = linalg::identity<V, T>();
		r.distinct = 1;
		r.eigenspaces[0] = id;
		if (gap > 128 * std::numeric_limits<T>::epsilon() * std::abs(r.mean))
		{
			r.distinct = 2;
			r.eigenspaces[1] = (r.shape - id * r.principal[0]) * (T(0.5) / gap);
			r.eigenspaces[0] = id - r.eigenspaces[1];
		}
		return r;
	}
} // namespace almond::math::calculus
