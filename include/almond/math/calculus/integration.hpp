#pragma once
#include <map>
#include <numeric>
#include <span>
#include <vector>

#include "almond/math/calculus/chart_nabla.hpp"

namespace almond::math::calculus
{
	enum class IntegrationStatus
	{
		converged,
		budget,
		domain,
		invalid,
		roundoff
	};
	template <std::floating_point T>
	struct Quadrature
	{
		T tolerance = std::sqrt(std::numeric_limits<T>::epsilon());
		std::size_t budget = 100000;
	};
	template <class T>
	struct Integral
	{
		T value{}, error{}, tolerance{};
		std::size_t evaluations{};
		IntegrationStatus status = IntegrationStatus::converged;
		explicit operator bool() const
		{
			return status == IntegrationStatus::converged;
		}
	};
	template <std::size_t N, class T = double>
	struct Box
	{
		std::array<T, N> from, to;
	};
	namespace quadrature
	{
		/// Interior Gauss-Legendre pairs avoid evaluating singular coordinate endpoints.
		template <class T>
		constexpr auto rule3 = std::array<std::pair<T, T>, 3>{
			{{T(-.774596669241483377), T(5) / 9}, {0, T(8) / 9}, {T(.774596669241483377), T(5) / 9}}};
		template <class T>
		constexpr auto rule5 = std::array<std::pair<T, T>, 5>{{{T(-.906179845938663993), T(.236926885056189088)},
		                                                       {T(-.538469310105683091), T(.478628670499366468)},
		                                                       {0, T(128) / 225},
		                                                       {T(.538469310105683091), T(.478628670499366468)},
		                                                       {T(.906179845938663993), T(.236926885056189088)}}};
		template <std::size_t N, class T, class F>
		auto integrate(Box<N, T> box, Quadrature<T> opt, const F& f)
		{
			Integral<T> r{0, 0, opt.tolerance};
			if (!(opt.tolerance > 0) || !std::isfinite(opt.tolerance))
			{
				r.status = IntegrationStatus::invalid;
				return r;
			}
			auto visit = [&](auto& recurse, Box<N, T> b, T tol, std::size_t depth) -> void
			{
				auto rule = [&](auto& nodes)
				{
					std::array<T, N> p{};
					auto axis = [&](auto& self, std::size_t i) -> T
					{
						if (!r)
							return 0;
						if (i == N)
						{
							if (r.evaluations >= opt.budget)
							{
								r.status = IntegrationStatus::budget;
								return 0;
							}
							++r.evaluations;
							auto v = f(p);
							if (!std::isfinite(v))
								r.status = IntegrationStatus::domain;
							return v;
						}
						T sum{}, half = (b.to[i] - b.from[i]) / 2;
						for (auto [x, w] : nodes)
						{
							p[i] = b.from[i] + half * (1 + x);
							sum += w * self(self, i + 1);
						}
						return sum * half;
					};
					return axis(axis, 0);
				};
				auto low = rule(rule3<T>), high = rule(rule5<T>);
				if (!r)
					return;
				auto err = std::abs(high - low);
				if (!std::isfinite(err))
				{
					r.status = IntegrationStatus::domain;
					return;
				}
				if (err <= tol)
				{
					r.value += high;
					r.error += err;
					return;
				}
				auto i = depth % N;
				auto mid = std::midpoint(b.from[i], b.to[i]);
				if (depth >= 64 || mid == b.from[i] || mid == b.to[i])
				{
					r.status = IntegrationStatus::roundoff;
					return;
				}
				auto left = b;
				left.to[i] = mid;
				b.from[i] = mid;
				recurse(recurse, left, tol / 2, depth + 1);
				if (r)
					recurse(recurse, b, tol / 2, depth + 1);
			};
			try
			{
				visit(visit, box, opt.tolerance, 0);
			}
			catch (const local::Failure&)
			{
				r.status = IntegrationStatus::domain;
			}
			if (!r)
				r.error = std::numeric_limits<T>::infinity();
			return r;
		}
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
