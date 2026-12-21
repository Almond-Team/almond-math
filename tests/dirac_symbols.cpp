#include "almond/math/calculus/dirac_symbol.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace linalg;
		using namespace calculus;
		using V = VectorSpace<2>;
		bool on_forms()
		{
			auto g = identity<V, double>();
			g(1, 1) = 4;
			auto m = Metric<V, double>::make(g).value();
			auto symbol = dirac_symbol(m, euclidean_covector(make_vec(0., 3.))).value();
			FormSum<V, double> x;
			std::get<0>(x).at({}) = 2;
			std::get<1>(x)[0] = 4;
			std::get<2>(x)[0] = 8;
			auto y = symbol.clifford(symbol.clifford(x));
			FormSum<V, numbers::Complex<double>> z;
			std::get<1>(z)[1] = {4, 2};
			auto q = symbol.principal(symbol.principal(z));
			g(0, 1) = g(1, 0) = 1;
			g(1, 1) = 2;
			m = Metric<V, double>::make(g).value();
			auto a = dirac_symbol(m, euclidean_covector(make_vec(1., 0.))).value();
			auto b = dirac_symbol(m, euclidean_covector(make_vec(0., 1.))).value();
			auto ab = a.clifford(b.clifford(x)), ba = b.clifford(a.clifford(x));
			return std::abs(std::get<1>(ab)[0] + std::get<1>(ba)[0] - 8) < 1e-12 && std::get<0>(y).at({}) == -4.5 &&
			       std::get<1>(y)[0] == -9 && std::get<2>(y)[0] == -18 && std::get<1>(q)[1].real == 9 &&
			       std::get<1>(q)[1].imaginary == 4.5;
		}
	} // namespace
	bool dirac_symbols()
	{
		using S = VectorSpace<3>;
		auto g = identity<S, double>();
		auto m = Metric<S, double>::make(g).value();
		auto symbol = [&](auto v)
		{
			return spin::dirac_symbol(m, euclidean_covector(v)).value().principal;
		};
		auto a = symbol(make_vec(2., 0., 0.));
		auto q = spin::Spin3<double>{*UnitQuat<double>::from_quat({std::sqrt(0.5), 0, 0, std::sqrt(0.5)})};
		auto d = spin::su2(q);
		auto r = compose(compose(d, a), hermitian_adjoint(d));
		auto b = symbol(spin::apply(q, make_vec(2., 0., 0.)));
		for (std::size_t i = 0; i < 2; ++i)
			for (std::size_t j = 0; j < 2; ++j)
			{
				auto e = r(i, j) - b(i, j);
				if (std::hypot(e.real, e.imaginary) > 1e-12)
					return false;
			}
		g(1, 1) = 4;
		m = Metric<S, double>::make(g).value();
		auto c = symbol(make_vec(0., 2., 0.));
		return on_forms() && a(0, 0).real == -2 && a(1, 1).real == 2 && compose(c, c)(0, 0).real == 1 &&
		       hermitian_adjoint(c)(0, 1) == c(0, 1) && symbol(Vec3<double>{})(1, 1).real == 0;
	}
} // namespace almond::math::tests
