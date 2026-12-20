#include <concepts>

#include "almond/math/linalg/covariance.hpp"
#include "almond/math/linalg/quaternion.hpp"
#include "almond/math/numbers/extension.hpp"
#include "almond/math/tensor/map.hpp"
#include "almond/math/tensor/symmetry.hpp"

namespace
{
	using namespace almond::math;
	using U = VectorSpace<2>;
	using V = VectorSpace<3>;
	using W = VectorSpace<4>;
	using Domain = TensorProduct<U, V>;
	constexpr auto maps() -> bool
	{
		linalg::LinearMap<Domain, W, double> a;
		Element<Domain, double> x;
		linalg::Covector<W, double> w;
		static_assert(std::same_as<decltype(a)::shape_type, Shape<4, 6>>);
		for (std::size_t i = 0; i < 2; ++i)
			for (std::size_t j = 0; j < 3; ++j)
			{
				x(i, j) = static_cast<double>(10 * i + j);
				for (std::size_t k = 0; k < 4; ++k)
					a(k, 3 * i + j) = static_cast<double>(100 * k + 10 * i + j);
			}
		w[1] = 2;
		w[3] = -1;
		const auto t = tensor::as_tensor(a);
		static_assert(std::same_as<decltype(t)::shape_type, Shape<4, 2, 3>>);
		const auto b = tensor::as_map<Domain, W>(t);
		const auto y = linalg::apply(a, x);
		const auto covector = linalg::pullback(b, w);
		const auto after = linalg::compose(b, linalg::identity<Domain, double>());
		static_assert(std::same_as<decltype(covector), const tensor::Value<double, dual_t<U>, dual_t<V>>>);
		for (std::size_t k = 0; k < 4; ++k)
		{
			double expected = 0;
			for (std::size_t i = 0; i < 2; ++i)
				for (std::size_t j = 0; j < 3; ++j)
				{
					if (t.at({k, i, j}) != a(k, 3 * i + j))
						return false;
					expected += a(k, 3 * i + j) * x(i, j);
				}
			if (y[k] != expected || linalg::apply(after, x)[k] != expected)
				return false;
		}
		return linalg::pair(w, y) == linalg::pair(covector, x) && linalg::row(a, 1)(1, 2) == 112;
	}
	static_assert(maps());

	template <typename T>
	concept HasKronecker = requires(linalg::LinearMap<U, V, T> a) { tensor::kronecker(a, a); };
	static_assert(!HasKronecker<linalg::Quat<double>> && HasKronecker<double>);
	constexpr auto tensor_maps() -> bool
	{
		linalg::LinearMap<U, V, double> a;
		linalg::LinearMap<V, U, double> b;
		Element<U, double> u;
		Element<V, double> v;
		u[0] = 1;
		u[1] = 2;
		v[0] = 2;
		v[1] = 3;
		v[2] = -1;
		for (std::size_t i = 0; i < 3; ++i)
			for (std::size_t j = 0; j < 2; ++j)
			{
				a(i, j) = static_cast<double>(i + 2 * j + 1);
				b(j, i) = static_cast<double>(i * 2 + j);
			}
		const auto x = tensor::outer_product(u, v);
		const auto expected = tensor::outer_product(linalg::apply(a, u), linalg::apply(b, v));
		const auto k = tensor::kronecker(a, b);
		const auto result = linalg::apply(k, x);
		const auto pushed = tensor::pushforward(a, b, x);
		for (std::size_t i = 0; i < 3; ++i)
			for (std::size_t j = 0; j < 2; ++j)
				if (expected(i, j) != result(i, j) || expected(i, j) != pushed(i, j))
					return false;
		linalg::Covector<TensorProduct<V, U>, double> c;
		c(2, 1) = 2;
		c(0, 0) = 1;
		return linalg::pair(c, pushed) == linalg::pair(linalg::apply(linalg::dual_map(k), c), x);
	}
	static_assert(tensor_maps());

	constexpr auto conjugation() -> bool
	{
		using C = numbers::Complex<double>;
		using Line = VectorSpace<1>;
		linalg::LinearMap<Line, Line, C> a;
		a(0, 0) = C{0, 1};
		Element<Line, C> x, y;
		x[0] = C{0, 1};
		y[0] = C{1};
		return linalg::dual_map(a)(0, 0) == C{0, 1} && linalg::hermitian_adjoint(a)(0, 0) == C{0, -1} &&
		       linalg::hermitian_pair(x, y) == C{0, -1} &&
		       linalg::hermitian_pair(linalg::apply(a, x), y) ==
		           linalg::hermitian_pair(x, linalg::apply(linalg::hermitian_adjoint(a), y));
	}
	static_assert(conjugation());

	constexpr auto projections() -> bool
	{
		tensor::Value<double, V, V> x;
		x(0, 1) = 1;
		const auto s = tensor::symmetrize(x);
		const auto t = tensor::alternate(x);
		const auto packed = tensor::compact(s);
		if (!packed || tensor::compact(x) || sizeof(*packed) != 6 * sizeof(double))
			return false;
		const auto rebuilt = tensor::expand(*packed);
		if (rebuilt(0, 1) != 0.5 || rebuilt(1, 0) != 0.5 || t(0, 1) != 0.5 || t(1, 0) != -0.5)
			return false;
		const auto ss = tensor::symmetrize(s);
		const auto tt = tensor::alternate(t);
		for (std::size_t i = 0; i < 3; ++i)
			for (std::size_t j = 0; j < 3; ++j)
				if (ss(i, j) != s(i, j) || tt(i, j) != t(i, j))
					return false;
		tensor::Value<double, V, V, V> volume;
		volume.at({0, 1, 2}) = 6;
		return tensor::alternate(volume).at({1, 0, 2}) == -1 && tensor::symmetrize(volume).at({2, 1, 0}) == 1;
	}
	static_assert(projections());

	constexpr auto covariances() -> bool
	{
		tensor::Value<double, U, U> covariance;
		covariance(0, 0) = covariance(1, 1) = 1;
		auto a = linalg::identity<U, double>();
		a(0, 0) = 2;
		a(1, 1) = 3;
		const auto id = linalg::identity<U, double>();
		auto inverse = id;
		inverse(0, 0) = 0.5;
		inverse(1, 1) = 1. / 3.;
		const auto map = linalg::compose(a, linalg::compose(id, inverse));
		const auto legacy = linalg::transport_covariance(a, id);
		const auto sigma = tensor::expand(tensor::transport_covariance(a, *tensor::compact(covariance)));
		return map(0, 0) == 1 && map(1, 1) == 1 && sigma(0, 0) == 4 && sigma(1, 1) == 9 &&
		       legacy(0, 0) == sigma(0, 0) && legacy(1, 1) == sigma(1, 1);
	}
	static_assert(covariances());
} // namespace
