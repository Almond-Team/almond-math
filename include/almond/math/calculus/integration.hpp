#pragma once
#include <map>
#include <numeric>
#include <span>
#include <vector>

#include "almond/math/calculus/quadrature/legacy.hpp"

namespace almond::math::calculus
{
	namespace quadrature
	{
		template <class C, class T, std::size_t N>
		auto point(const C& chart, const std::array<T, N>& u)
		{
			Element<typename C::Local, T> x;
			for (std::size_t i = 0; i < N; ++i)
				x[i] = u[i];
			auto p = C::Arguments::from_components(x);
			if (!p || !chart.contains(p->components()))
				throw local::Failure{NumericError::out_of_range};
			return *p;
		}
	} // namespace quadrature
	template <class C, class F>
	auto integrate_density(const C& chart, Box<C::DomainType::dimension, typename C::Scalar> box, F f,
	                       Quadrature<typename C::Scalar> opt = {})
	{
		for (std::size_t i = 0; i < box.to.size(); ++i)
			if (box.to[i] < box.from[i])
				std::swap(box.from[i], box.to[i]);
		return quadrature::integrate(box, opt,
		                             [&](const auto& u)
		                             {
										 auto p = quadrature::point(chart, u);
										 auto frame = coordinates::prepare_frame(chart, p);
										 if (!frame)
											 throw local::Failure{frame.error()};
										 return f(chart.formula(p.components())) * frame->density;
									 });
	}
	template <class C, class F>
	auto integrate_form(const C& chart, Box<C::DomainType::dimension, typename C::Scalar> box, F f,
	                    Quadrature<typename C::Scalar> opt = {})
	{
		return quadrature::integrate(box, opt,
		                             [&](const auto& u)
		                             {
										 auto p = quadrature::point(chart, u);
										 auto j = chart.differential(p);
										 if (!j)
											 throw local::Failure{j.error()};
										 return exterior::pullback(*j, f(chart.formula(p.components())))[0];
									 });
	}
	/// Shared cell identifiers are supplied by the atlas partition or oriented chain.
	template <class T>
	class IntegralSum
	{
		std::map<std::size_t, Integral<T>> cells_;

	public:
		bool insert(std::size_t cell, Integral<T> piece)
		{
			return cells_.try_emplace(cell, piece).second;
		}
		auto total() const
		{
			Integral<T> r;
			for (auto& [id, p] : cells_)
			{
				r.value += p.value;
				r.error += p.error;
				r.tolerance += p.tolerance;
				r.evaluations += p.evaluations;
				if (!p)
					r.status = p.status;
			}
			return r;
		}
	};
	template <class V, class T, class F>
	auto integrate_boundary(std::span<const Element<V, T>> points,
	                        std::span<const std::array<std::size_t, 3>> triangles, F form, Quadrature<T> opt = {})
	{
		std::map<std::pair<std::size_t, std::size_t>, std::ptrdiff_t> edges;
		for (auto face : triangles)
			for (std::size_t i = 0; i < 3; ++i)
			{
				auto a = face[i], b = face[(i + 1) % 3];
				if (a >= points.size() || b >= points.size() || a == b)
					return Integral<T>{0, 0, 0, 0, IntegrationStatus::invalid};
				edges[std::minmax(a, b)] += a < b ? 1 : -1;
			}
		Integral<T> total{0, 0, opt.tolerance};
		for (auto [edge, count] : edges)
			if (count)
			{
				auto a = points[edge.first], v = points[edge.second] - a;
				auto r = quadrature::integrate(
					Box<1, T>{{0}, {1}},
					Quadrature<T>{opt.tolerance / static_cast<T>(edges.size()), opt.budget - total.evaluations},
					[&](auto& t)
					{
						auto alpha = form(a + v * t[0]);
						T s{};
						for (std::size_t i = 0; i < space_traits<V>::dimension; ++i)
							s += v[i] * alpha[i];
						return static_cast<T>(count) * s;
					});
				total.value += r.value;
				total.error += r.error;
				total.evaluations += r.evaluations;
				if (!r)
				{
					total.status = r.status;
					break;
				}
			}
		return total;
	}
	/// Pull a k-form back to the ordered simplex via a collapsed unit cube.
	template <std::size_t K, class V, class T, class F>
	requires(K > 0 && K <= space_traits<V>::dimension)
	auto integrate_simplex(const std::array<Element<V, T>, K + 1>& vertices, F form, Quadrature<T> opt = {})
	{
		Box<K, T> cube{};
		cube.to.fill(1);
		linalg::LinearMap<VectorSpace<K>, V, T> edges;
		for (std::size_t j = 0; j < K; ++j)
			linalg::set_column(edges, j, vertices[j + 1] - vertices[0]);
		return quadrature::integrate(cube, opt,
		                             [&](const auto& t)
		                             {
										 auto point = vertices[0];
										 T remaining = 1, jacobian = 1;
										 for (std::size_t j = 0; j < K; ++j)
										 {
											 point += linalg::column(edges, j) * (remaining * t[j]);
											 jacobian *= remaining;
											 remaining *= 1 - t[j];
										 }
										 return exterior::pullback(edges, form(point))[0] * jacobian;
									 });
	}
} // namespace almond::math::calculus
