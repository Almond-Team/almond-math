


#include "almond/math/calculus.hpp"
#include "almond/math/linalg.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace calculus;
		using S = VectorSpace<3>;
		auto fields() -> bool
		{
			Nabla<S, double> ad;
			Nabla<S, double, Method::central_difference> fd;
			auto f = [](const auto& p)
			{
				return p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
			};
			auto g = ad.gradient(f);
			auto numeric = fd.gradient(f);
			auto delta = nabla_squared(ad)(f);
			for (auto x : {1., 2., -3.})
			{
				auto p = linalg::make_vec(x, 2., -1.);
				if (delta(p) != 6 || fd.laplacian(f, p) != 6 || numeric(p)[0] != 2 * x || g(p)[0] != 2 * x ||
				    ad.gradient(f, p)[2] != -2)
					return false;
			}
			return true;
		}
		template <typename Operator, typename Field, typename V>
		concept Divisible = requires(Operator op, Field f, V v) { op.divergence(f, v); };
		template <typename Operator, typename Field>
		concept Metric = requires(Field f) { Operator::with_metric(f); };
		auto oblique() -> bool
		{
			using N = Nabla<VectorSpace<2>, double>;
			using Other = VectorSpace<2, struct OtherFrame>;
			auto foreign = [](auto)
			{
				return Element<Other, double>{};
			};
			static_assert(!Divisible<N, decltype(foreign), linalg::Vec2<double>>);
			static_assert(!Metric<N,decltype([](auto){return N::Matrix{};})>);
			N::Matrix metric{{{1, 1}, {1, 2}}};
			auto op = N::with_metric(metric).value();
			auto p = linalg::make_vec(2., 3.);
			auto f = [](const auto& x)
			{
				auto u = x[0], v = x[1];
				return u * u + u * v + u * v + v * v + v * v;
			};
			auto df = op.df(f, p);
			auto g = op.gradient(f, p);
			auto v = linalg::make_vec(3., -4.);
			return df[0] == 10 && df[1] == 16 && g[0] == 4 && g[1] == 6 &&
			       linalg::pair(df, v) == (g[0] + g[1]) * v[0] + (g[0] + 2 * g[1]) * v[1] &&
			       op.divergence(op.gradient(f), p) == 4 && !N::with_metric({{{1, 1}, {1, 1}}}) &&
			       !N::with_metric({{{1, 0}, {0, -1}}}) && !N::with_metric({{{1, 1}, {0, 1}}});
		}
		constexpr auto field = [](const auto& x)
		{
			return linalg::make_vec(x[0] * x[0] - x[1], x[0], x[1] * x[2]);
		};
		template <typename N, typename F>
		concept HasCurl = requires(N op, F f) { op.curl(f); };
		auto orientation() -> bool
		{
			using N = Nabla<S, double>;
			N right, left{0.01, Orientation::negative};
			auto p = linalg::make_vec(2., 3., 5.);
			auto c = right.curl(field, p), d = left.curl(field, p);
			auto u = [](const auto& x)
			{
				return linalg::make_vec(-x[1], x[0]);
			};
			auto a = linalg::make_vec(1., -2.);
			using Plane = Nabla<VectorSpace<2>, double>;
			using Four = Nabla<VectorSpace<4>, double>;
			auto f = [](const auto& x)
			{
				return linalg::make_vec(-x[1], x[0], x[2], x[3]);
			};
			static_assert(!HasCurl<Four, decltype(f)>);
			auto form = Four{}.exterior(f, linalg::make_vec(1., 2., 3., 4.));
			return form[0][1] == 2 && form[1][0] == -2 && right.divergence(field, p) == 7 &&
			       left.divergence(field, p) == 7 && c[0] == 5 && c[1] == 0 && c[2] == 2 && d[0] == -5 && d[2] == -2 &&
			       Plane{}.curl(u, a) == 2 && Plane{0.1, Orientation::negative}.curl(u, a) == -2;
		}
		auto identities() -> bool
		{
			using N = Nabla<VectorSpace<2>, double>;
			auto op = N::with_metric({{{1, 1}, {1, 2}}}).value();
			auto g = [](const auto& x)
			{
				auto u = x[0], v = x[1];
				return u * u + u * v + u * v + v * v + v * v;
			};
			auto a = linalg::make_vec(2., 3.);
			auto h = hessian(g, at(a)).value();
			if (op.laplacian(g, a) != 4 || h[0][0] + h[1][1] != 6)
				return false;
			auto p = linalg::make_vec(2., 3., 5.);
			Nabla<S, double> n;
			auto f = [](const auto& q)
			{
				return q[0] * q[1] * q[2];
			};
			auto delta = n.laplacian(field, p);
			auto difference = n.gradient(n.divergence(field), p) - n.curl(n.curl(field), p);
			auto c = n.curl(n.gradient(f), p);
			for (std::size_t i = 0; i < 3; ++i)
				if (delta[i] != (i == 0 ? 2 : 0) || difference[i] != delta[i] || c[i] != 0)
					return false;
			auto norm = [](const auto& q)
			{
				return q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
			};
			return n.divergence(n.curl(field), p) == 0 && n.divergence(n.gradient(norm), p) == 6;
		}
		auto grid() -> bool
		{
			std::array<double, 7> samples{1, -1, 1, -1, 1, -1, 1}, first{};
			auto data = StridedSpan<const double>::make(std::span<const double>{samples}, 7).value();
			for (std::size_t i = 1; i < 6; ++i)
				first[i] = sample_difference(data, {i}, 0, 0.5).value();
			auto gradient = StridedSpan<const double>::make(std::span<const double>{first}, 7).value();
			for (std::size_t i = 2; i <= 4; ++i)
				if (grid_laplacian(data, {i}, {0.5}) != -16 * samples[i] ||
				    sample_difference(gradient, {i}, 0, 0.5) != 0)
					return false;
			return !grid_laplacian(data, {0}, {0.5}) && grid_laplacian(data, {0}, {0.5}, Boundary::periodic) == -8;
		}
	} // namespace
	auto vector_calculus() -> bool
	{
		return grid() && identities() && orientation() && oblique() && fields();
	}
} // namespace almond::math::tests
