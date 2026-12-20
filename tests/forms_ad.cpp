#include "almond/math/calculus/exterior.hpp"
#include "almond/math/calculus/nabla.hpp"
#include "almond/math/exterior/duality.hpp"
#include "almond/math/linalg/metric.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		template <typename T, std::size_t K>
		auto minors() -> bool
		{
			using V = VectorSpace<2>;
			using W = VectorSpace<3>;
			linalg::LinearMap<V, W, T> a;
			a(0, 0) = 1;
			a(1, 0) = 2;
			a(2, 0) = -3;
			a(0, 1) = 2;
			a(1, 1) = 4;
			a(2, 1) = -6;
			linalg::LinearMap<exterior::PowerSpace<W, K>, exterior::PowerSpace<V, K>, T> seed;
			seed(0, 0) = 2;
			for (T z : {T{-6}, T{1}})
			{
				a(2, 1) = z;
				auto pull = calculus::induced_vjp<K>(a, seed);
				for (std::size_t i = 0; i < 6; ++i)
				{
					linalg::LinearMap<V, W, T> delta;
					delta(i % 3, i / 3) = 1;
					auto d = calculus::induced_jvp<K>(a, delta);
					auto plus = exterior::induced<K>(a + delta * T{0.125});
					auto minus = exterior::induced<K>(a - delta * T{0.125});
					if (linalg::frobenius_norm(d - (plus - minus) * T{4}) != 0 || pull(i / 3, i % 3) != 2 * d(0, 0))
						return false;
				}
			}
			return true;
		}
		template <typename T>
		auto induced_ad() -> bool
		{
			return minors<T, 0>() && minors<T, 1>() && minors<T, 2>();
		}
		template <typename T>
		auto forms() -> bool
		{
			using V = VectorSpace<3>;
			using Op = calculus::Nabla<V, T>;
			auto p = linalg::make_vec(T{2}, T{3}, T{4});
			auto f = [](const auto& x)
			{
				return x[0] * x[1] * x[2];
			};
			auto field = [](const auto& x)
			{
				return linalg::make_vec(-x[1], x[0], x[2] - x[2]);
			};
			for (auto sign : {calculus::Orientation::positive, calculus::Orientation::negative})
			{
				Op op{T{0.125}, sign};
				auto df = op.template d<0>(f, p);
				auto dd = op.template d<1>(
					[&](const auto& x)
					{
						return op.df(f, x);
					},
					p);
				auto w = op.template d<1>(
					[&](const auto& x)
					{
						return op.flat(field(x));
					},
					p);
				auto curl = op.curl(field, p);
				auto metric = linalg::Metric<V, T>::make(linalg::identity<V, T>());
				auto star = exterior::hodge_star(*metric, w, sign);
				if (!star || df[0] != 12 || w[0] != 2 || w[1] != 0 || w[2] != 0 ||
				    curl[2] != (sign == calculus::Orientation::positive ? 2 : -2))
					return false;
				linalg::Covector<V, T> alpha;
				for (size_t i = 0; i < 3; ++i)
					alpha[i] = (*star)[i];
				auto raised = metric->raise(alpha);
				for (size_t i = 0; i < 3; ++i)
					if (dd[i] != 0 || !raised || (*raised)[i] != curl[i])
						return false;
			}
			return true;
		}
		template <typename T>
		auto metric_ad() -> bool
		{
			using V = VectorSpace<2>;
			using Op = calculus::Nabla<V, T>;
			linalg::LinearMap<V, V, T> g;
			g(0, 0) = g(0, 1) = g(1, 0) = 1;
			g(1, 1) = 2;
			auto m = linalg::Metric<V, T>::make(g);
			if (!m)
				return false;
			auto op = Op::with_metric(*m);
			if (!op)
				return false;
			auto p = linalg::make_vec(T{2}, T{3});
			auto f = [](const auto& x)
			{
				auto u = x[0], v = x[1];
				return u * u + u * v + u * v + v * v + v * v;
			};
			auto gradient = op->gradient(f, p);
			auto inv = m->inverse();
			if (!inv)
				return false;
			T contraction{};
			for (size_t i = 0; i < 2; ++i)
				for (size_t j = 0; j < 2; ++j)
					contraction += (*inv)(i, j) * 2 * g(i, j);
			g(1, 1) = -1;
			auto bad = linalg::Metric<V, T>::make(g);
			return gradient[0] == 4 && gradient[1] == 6 && op->divergence(op->gradient(f), p) == 4 &&
			       op->laplacian(f, p) == 4 && Op{}.laplacian(f, p) == 6 &&
			       std::abs(contraction - 4) < 32 * std::numeric_limits<T>::epsilon() && bad && !Op::with_metric(*bad);
		}
	} // namespace
	auto forms_ad() -> bool
	{
		return metric_ad<float>() && metric_ad<double>() && forms<float>() && forms<double>() && induced_ad<float>() &&
		       induced_ad<double>();
	}
} // namespace almond::math::tests
