

#include "almond/math/calculus.hpp"
#include "almond/math/calculus/reverse/hessian.hpp"
#include "almond/math/linalg.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace calculus;
		constexpr auto polynomial = [](auto x, auto y)
		{
			auto s = x * y;
			return s * s + s;
		};
		template <typename T>
		auto orders() -> bool
		{
			auto p = at(T{2}, T{-1});
			auto u = along(T{3}, T{2});
			auto a = along(T{1}, T{0}), b = along(T{0}, T{1});
			auto fn = [](auto x, auto y)
			{
				return linalg::make_vec(x * y, x * x);
			};
			auto ab = bilinear(fn, p, a, b), ba = bilinear(fn, p, b, a);
			return partial<0, 1, 0>(polynomial, p) == -4 && partial<0, 1, 0, 1>(polynomial, p) == 4 &&
			       partial<0, 0, 0, 0>(polynomial, p) == 0 && bilinear(polynomial, p, u, u) == -34 &&
			       mixed(polynomial, p, u, u, along(T{2}, T{0})) == -28 && ab[0] == 1 && ab[1] == 0 && ba[0] == 1 &&
			       ba[1] == 0;
		}
		auto actions() -> bool
		{
			using Active = reverse::Directional<double>;
			static_assert(!noexcept(std::declval<Active>() * std::declval<Active>()));
			auto p = at(2., -1.);
			auto h = hessian(polynomial, p).value();
			auto selection = hessian(polynomial, p, wrt(argument(1))).value();
			auto hv = reverse::hvp(polynomial, p, along(3., 2.)).value();
			auto residual = [](auto x)
			{
				auto r = x * x - 1.;
				return r * r * 0.5;
			};
			auto second = reverse::hvp(residual, at(2.), along(1.)).value();
			auto first = jvp(
							 [](auto x)
							 {
								 return x * x;
							 },
							 at(2.), along(1.))
			                 .derivative;
			auto vector = at(linalg::make_vec(2., -1.));
			auto blocks = hessian(
				[](auto x)
				{
					return polynomial(x[0], x[1]);
				},
				vector, wrt(block(0, 0, 2)));
			auto exponential = reverse::hvp(
								   [](auto x)
								   {
									   return exp(x);
								   },
								   at(0.), along(3.))
			                       .value();
			return h == std::vector<std::vector<double>>{{2, -7}, {-7, 8}} && blocks.value() == h &&
			       selection[0][0] == 8 && hv.components == std::vector<double>{-8, -5} && second.components[0] == 22 &&
			       first * first == 16 && exponential.components[0] == 3;
		}
		auto series() -> bool
		{
			Taylor<double, 4> t{0, 1}, u{1, 1};
			using A = std::array<double, 5>;
			return exp(t).coefficients == A{1, 1, 0.5, 1. / 6, 1. / 24} &&
			       log(u).coefficients == A{0, 1, -0.5, 1. / 3, -0.25} &&
			       sqrt(u).coefficients == A{1, 0.5, -0.125, 1. / 16, -5. / 128} &&
			       sin(t).coefficients == A{0, 1, 0, -1. / 6, 0} && cos(t).coefficients == A{1, 0, -0.5, 0, 1. / 24} &&
			       (Taylor<double, 4>{1} / u).coefficients == A{1, -1, 1, -1, 1} &&
			       exp(Taylor<double, 0>{0, 1})[0] == 1;
		}
		auto expansion() -> bool
		{
			auto s = taylor<4>(polynomial, at(2., -1.), along(3., 2.));
			auto pair = [](auto t)
			{
				return linalg::make_vec(exp(t), sin(t));
			};
			auto v = maclaurin<3>(pair, along(1.));
			auto zero = maclaurin<0>(pair, along(1.));
			auto big = taylor<2>(
				[](auto t)
				{
					return t * t * std::numeric_limits<double>::max();
				},
				at(0.), along(1.));
			return s.coefficients == std::array<double, 5>{2, -3, -17, 12, 36} && s.derivative(4) == 864 &&
			       s.evaluate(1) == 30 && v.coefficients[0][0] == 1 && v.coefficients[0][1] == 0 &&
			       v.coefficients[1][0] == 1 && v.coefficients[1][1] == 1 && v.coefficients[2][0] == 0.5 &&
			       v.coefficients[2][1] == 0 && v.coefficients[3][0] == 1. / 6 && v.coefficients[3][1] == -1. / 6 &&
			       zero.coefficients.size() == 1 && zero.evaluate(2.)[0] == 1 &&
			       big.derivative(2) == std::unexpected(NumericError::non_finite);
		}
	} // namespace
	auto higher_ad() -> bool
	{
		return expansion() && series() && actions() && orders<float>() && orders<double>();
	}
} // namespace almond::math::tests
