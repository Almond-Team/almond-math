#include "almond/math/calculus/taylor.hpp"
#include "almond/math/linalg/quaternion.hpp"
#include "almond/math/numbers/arithmetic.hpp"
#include "almond/math/polynomial.hpp"
namespace
{
	namespace poly = almond::math::polynomial;
	using namespace poly;
	template <class P>
	concept TemporaryView = requires { P{}.view(); };
	static_assert(!TemporaryView<Polynomial<double, 1>> && !TemporaryView<DynamicPolynomial<double>>);
	static_assert(Polynomial<double, 2>::max_degree == 2);
	static_assert(!Power<Polynomial<double, 2, Basis::bernstein>>);
	auto storage_cases() -> bool
	{
		constexpr Polynomial<double, 0> c{{4.}};
		static_assert(degree(c) == 0);
		Polynomial<double, 3> zero;
		DynamicPolynomial<double> owned{{1, 2, 0}};
		auto borrowed = owned.view();
		owned[1] = 0;
		if (degree(zero.view()) || degree(borrowed) != 0 || degree(DynamicPolynomial<double>{}))
			return false;
		constexpr double nan = std::numeric_limits<double>::quiet_NaN();
		std::array values{2., nan, -1., nan, 0x1p-40, nan, 0.};
		using V = PolynomialView<double>;
		const auto gapped = V::make(values, 4, 2);
		if (!gapped || degree(*gapped) != 2 || gapped->stride() != 2 || V::make(values, 4, 0) || V::make(values, 5, 2))
			return false;
		const auto reduced = reduced_degree(*gapped, 0x1p-39);
		return reduced && reduced->before == 2 && reduced->after == 1 && reduced->dropped_max == 0x1p-40 &&
		       !reduced_degree(*gapped, -1);
	}
	auto arithmetic_cases() -> bool
	{

		using T = almond::math::linalg::Quat<double>;
		const T i{0, 1, 0, 0}, j{0, 0, 1, 0}, k{0, 0, 0, 1};
		const Polynomial<T, 1> left{{i, j}}, right{{j, i}};
		auto a = multiply(left, right), b = multiply(right, left);
		if (!a || !b || (*a)[0] != k || (*a)[2] != -k || (*b)[0] != -k || (*b)[2] != k)
			return false;
		const Polynomial<double, 1> p{{1, 1}}, q{{1, -1}};
		auto cube = power(p, 3), zero = power(q, 0), sum = add(p, q), diff = subtract(p, q), scaled = scale(q, -2.);
		auto other = q;
		other.domain.upper = 4;
		return cube && cube->coefficients == std::vector{1., 3., 3., 1.} && zero &&
		       zero->coefficients == std::vector{1.} && sum && degree(*sum) == 0 && diff && (*diff)[1] == 2 && scaled &&
		       (*scaled)[1] == 2 && !power(p, -1) && !power(p, std::numeric_limits<std::size_t>::max()) &&
		       !multiply(p, other) && !add(other, q);
	}
	auto division_cases() -> bool
	{

		const Polynomial<double, 1> d{{1, 1}}, q{{1, -1}};
		auto p = multiply(d, q);
		if (!p)
			return false;
		auto division = divmod(*p, d);
		auto moved = shift(*p, 1.);
		if (!division || degree(division->remainder) || division->quotient.coefficients != std::vector{1., -1.} ||
		    !moved || moved->coefficients != std::vector{0., -2., -1.} || divmod(q, Polynomial<double, 0>{}))
			return false;
		const Polynomial<double, 2> outer{{2, 3, 4}}, inner{{3, 1, -1}};
		auto composed = compose(outer, inner);
		if (!composed)
			return false;
		for (double x : {-2., 0., 1., 3.})
		{
			double f = 0, monomial = 1;
			for (const auto a : composed->coefficients)
			{
				f += a * monomial;
				monomial *= x;
			}
			const double t = 3 + x - x * x;
			if (f != 2 + 3 * t + 4 * t * t)
				return false;
		}
		using S = almond::math::numbers::SplitComplex<double>;
		const Polynomial<S, 0> annihilator{{S{1, 1}}};
		if (divmod(annihilator, annihilator))
			return false;
		auto parts = divmod(*composed, inner);
		if (!parts || degree(parts->remainder) != 0 || parts->remainder[0] != 2)
			return false;
		auto product = multiply(parts->quotient, inner);
		if (!product)
			return false;
		auto reconstructed = add(*product, parts->remainder);
		return reconstructed && reconstructed->coefficients == composed->coefficients;
	}
	template <typename T>
	concept HasPrimitive = requires(Polynomial<T, 1> p) { primitive(p, T{}); };
	static_assert(!HasPrimitive<int> && HasPrimitive<double>);
	auto calculus_cases() -> bool
	{

		const Polynomial<double, 2> p{{1, -2, 3}};
		auto u = primitive(p, 7.);
		auto d2 = derivative(p, 2);
		auto d3 = derivative(p, std::numeric_limits<std::size_t>::max());
		if (!u || (*u)[0] != 7 || !d2 || d2->coefficients != std::vector{6.} || !d3 || degree(*d3))
			return false;
		auto restored = derivative(*u);
		return restored && restored->coefficients == std::vector{1., -2., 3.} && integral(p, 0., 1.) == 1. &&
		       integral(p, 1., 0.) == -1.;
	}
	auto evaluation_cases() -> bool
	{

		const Polynomial<double, 2> p{{1, -2, 3}};
		if (horner(p, 2.) != 9 || estrin(p, 2.) != 9 || derivatives<3>(p, 2.) != std::array{9., 10., 6., 0.} ||
		    value_derivative(p, 2.) != std::array{9., 10.} || estrin(p.view(), 2., {}))
			return false;
		const Polynomial<double, 6> r{{1, 2, -3, 4, 0, -1, 2}};
		for (double x : {-2., -.5, 0., .25, 1., 2.})
		{
			double direct = 0, monomial = 1;
			for (std::size_t i = 0; i < r.size(); ++i)
			{
				direct += r[i] * monomial;
				monomial *= x;
			}
			if (horner(r, x) != direct || estrin(r, x) != direct || horner<Fusion::fused>(r, x) != direct ||
			    estrin<Fusion::fused>(r, x) != direct)
				return false;
			auto ds = derivatives<7>(r, x);
			for (unsigned k = 0; k <= 7; ++k)
			{
				auto d = derivative(r, k);
				if (!d || horner(*d, x) != ds[k])
					return false;
			}
		}
		return true;
	}
	auto series_cases() -> bool
	{

		using namespace almond::math::calculus;
		auto square = [](auto x)
		{
			return x * x;
		};
		auto s = taylor<2>(square, at(3.), along(2.));
		auto p = s.local_polynomial();
		auto origin = maclaurin<2>(square, along(2.));
		if (p[0] != 9 || p[1] != 12 || p[2] != 4 || s.derivative(2) != 8 || s.evaluate(1.) != 25 ||
		    horner(p, 1.) != 25 || origin.evaluate(1.) != 4)
			return false;
		auto first = truncate<1>(s);
		auto truncated = Taylor<double, 1>{1, 1} * Taylor<double, 1>{1, -1};
		auto full = multiply(Polynomial<double, 1>{{1, 1}}, Polynomial<double, 1>{{1, -1}});
		if (!full || full->coefficients != std::vector{1., 0., -1.} || first.derivative(2) ||
		    truncate<1>(*full).coefficients != truncated.coefficients)
			return false;
		return truncated[0] == 1 && truncated[1] == 0;
	}
	template <class P, class X>
	concept CanEvaluate = requires(P p, X x) { horner(p, x); };
	template <class S>
	auto preserves() -> bool
	{
		using E = almond::math::Element<S, double>;
		constexpr Polynomial<double, 2> square{{0, 0, 1}};
		static_assert(!CanEvaluate<decltype(square), E>);
		E x;
		auto a = x.coefficients().data();
		for (std::size_t i = 0; i < E::shape_type::size; ++i)
			a[i] = double(i + 2);
		auto y = componentwise(square, x);
		static_assert(std::same_as<decltype(y), E>);
		for (std::size_t i = 0; i < E::shape_type::size; ++i)
			if (y.coefficients().data()[i] != a[i] * a[i])
				return false;
		return true;
	}
	auto typed_cases() -> bool
	{

		using namespace almond::math;
		using V = linalg::Vec2<double>;
		const Polynomial<V, 2> p{{linalg::make_vec(1., 0.), V{}, linalg::make_vec(0., 1.)}};
		auto r = horner(p.view(), 2.), e = estrin(p, 2.);
		const auto v = componentwise(Polynomial<double, 2>{{0, 0, 1}}, linalg::make_vec(2., 3.));
		return r[0] == 1 && r[1] == 4 && e[0] == 1 && e[1] == 4 && v[0] == 4 && v[1] == 9 &&
		       preserves<ScalarSpace<>>() && preserves<VectorSpace<3>>() && preserves<TensorSpace<Shape<2, 3>>>() &&
		       preserves<TensorSpace<Shape<2, 3, 4>>>();
	}
	auto multivariate_cases() -> bool
	{

		Multivariate<double, 2, 1> p;
		p.coefficients.at({0, 0}) = 1;
		p.coefficients.at({2, 1}) = 1;
		p.domains = {Domain{0, 2}, Domain{0, 4}};
		const auto q = p.permute<1, 0>();
		return p.evaluate({2, 3}) == 13 && p.partial<0>().evaluate({2, 3}) == 12 &&
		       p.partial<1>().evaluate({2, 3}) == 4 && p.partial<0>(2).partial<1>().evaluate({2, 3}) == 2 &&
		       p.partial<1>(2).evaluate({2, 3}) == 0 && q.evaluate({3, 2}) == 13 && q.domains[0] == p.domains[1] &&
		       q.partial<1>().evaluate({3, 2}) == 12;
	}
	auto basis_cases() -> bool
	{

		const Polynomial<double, 2> square{{0, 0, 1}, {0, 2}};
		const auto c = convert<Basis::chebyshev>(square);
		const auto b = convert<Basis::bernstein>(square);
		if (!c || !b || c->coefficients != std::vector{1.5, 2., .5} || b->coefficients != std::vector{0., 0., 4.})
			return false;
		const auto cp = convert<Basis::power>(*c), bp = convert<Basis::power>(*b);
		const auto cb = convert<Basis::bernstein>(*c);
		const auto bc = convert<Basis::chebyshev>(*b);
		return cp && bp && cb && bc && cp->coefficients == std::vector{0., 0., 1.} &&
		       bp->coefficients == cp->coefficients && cb->coefficients == b->coefficients &&
		       bc->coefficients == c->coefficients && bc->domain == square.domain;
	}
	auto chebyshev_cases() -> bool
	{

		const Polynomial<double, 0, Basis::chebyshev> t0{{1}, {1, 5}};
		const Polynomial<double, 1, Basis::chebyshev> t1{{0, 1}, {1, 5}};
		Polynomial<double, 3, Basis::chebyshev> t3{{0, 0, 0, 1}, {1, 5}};
		auto d = derivative(t3), d1 = derivative(t1), d0 = derivative(t0);
		auto u = primitive(t3, 3.);
		if (!d || !d1 || !d0 || !u || clenshaw(*d, 1.) != 4.5 || clenshaw(*d, 5.) != 4.5 || clenshaw(t3, 1.) != -1 ||
		    clenshaw(t3, 5.) != 1 || clenshaw(*d0, 4.) != 0 || clenshaw(*d1, 3.) != .5 || integral(t1, 1., 5.) != 0 ||
		    integral(t0, 1., 5.) != 4 || clenshaw(*u, 1.) != 3)
			return false;
		auto restored = derivative(*u);
		if (!restored || restored->coefficients != std::vector{0., 0., 0., 1.})
			return false;
		t3.domain.upper = 1;
		return !clenshaw(t3, 1.) && !derivative(t3) && !primitive(t3, 1.);
	}
	auto fit_cases() -> bool
	{

		const auto f = [](double t)
		{
			return 2 * t * t - 1;
		};
		for (auto nodes : {Nodes::roots, Nodes::lobatto})
		{
			auto fit = fit_chebyshev(f, {-1, 1}, {nodes, 2, 5, {}});
			if (!fit || fit->stop != FitStop::fixed_degree || !fit->series || !fit->estimated_error ||
			    *fit->estimated_error > 1e-14 || fit->evaluations != 5 || fit->controls != 2)
				return false;
			const auto& c = *fit->series;
			if (std::abs(c[0]) + std::abs(c[1]) + std::abs(c[2] - 1) > 1.e-14)
				return false;
			auto adaptive = fit_chebyshev(f, {-1, 1}, {nodes, 8, 32, 1.e-13});
			if (!adaptive || adaptive->stop != FitStop::tolerance || adaptive->series->size() != 3 ||
			    adaptive->evaluations != 8)
				return false;
			auto shortfall = fit_chebyshev(f, {-1, 1}, {nodes, 8, 6, 1.e-13});
			if (!shortfall || shortfall->stop != FitStop::budget || shortfall->estimated_error ||
			    shortfall->evaluations != 6)
				return false;
		}
		return !fit_chebyshev(f, {1, 1});
	}
	auto bernstein_cases() -> bool
	{

		const Polynomial<double, 2, Basis::bernstein> quadratic{{1, 0, 0}}, constant{{1, 1, 1}};
		auto fixed = reduce_exact(quadratic), reduced = reduce_exact(constant), raised = elevate(quadratic);
		std::array<double, 4> work{};
		if (!fixed || fixed->size() != 3 || !reduced || reduced->size() != 1 || (*reduced)[0] != 1 || !raised ||
		    de_casteljau(*fixed, .5, work) != .25)
			return false;
		auto halves = split(quadratic, .25);
		if (!halves || split(quadratic, 1.) || de_casteljau(quadratic, -.25, work))
			return false;
		for (int i = 0; i <= 128; ++i)
		{
			double x = i / 128.;
			const auto& segment = x < .25 ? halves->first : halves->second;
			auto a = de_casteljau(segment, x, work), b = de_casteljau(*raised, x, work);
			if (!a || !b || *a < 0 || *a > 1 || std::abs(*a - (1 - x) * (1 - x)) > 1.e-14 || std::abs(*a - *b) > 1.e-14)
				return false;
		}
		return true;
	}
	auto rational_cases() -> bool
	{

		using I = almond::math::numbers::Interval<double>;
		RationalFunction<double> f{{{1}}, {{-1, 1}}};
		auto bound = evaluate(f, *I::make(.5, 1.));
		if (bound || bound.error() != RationalError::uncertain || evaluate(f, 1.) || evaluate(f, 2.) ||
		    evaluate(f, .5) != -2)
			return false;
		f.denominator.coefficients.clear();
		auto invalid = evaluate(f, .5);
		if (invalid || invalid.error() != RationalError::zero_denominator)
			return false;
		f.denominator.coefficients = {1};
		f.numerator[0] = std::numeric_limits<double>::quiet_NaN();
		return !evaluate(f, .5);
	}
	auto pade_cases() -> bool
	{

		const std::array<double, 3> f{1, 1, .5};
		auto exponential = pade<1, 1>(std::span<const double>{f}, 0., {-1, 1});
		if (!exponential || exponential->local.numerator.coefficients != std::vector{1., .5} ||
		    exponential->local.denominator.coefficients != std::vector{1., -.5} || exponential->residual != 0 ||
		    exponential->evaluate(1.) != 3)
			return false;
		auto insufficient = pade<2, 2>(std::span<const double>{f}, 0., {-1, 1});
		if (insufficient || insufficient.error().reason != PadeError::insufficient_order ||
		    insufficient.error().missing != 2)
			return false;
		const std::array<double, 3> shifted{9, 6, 1};
		auto exact = pade<2, 0>(std::span<const double>{shifted}, 3., {2, 4});
		if (!exact || exact->evaluate(4.) != 16 || exact->local.denominator[0] != 1 || exact->residual != 0)
			return false;
		const std::array<double, 5> affine{1, 1, 0, 0, 0};
		auto reduced = pade<2, 2>(std::span<const double>{affine}, 0., {-1, 1});
		if (!reduced || !reduced->reduced || reduced->denominator_degree != 0 || reduced->numerator_degree != 1 ||
		    reduced->evaluate(.5) != 1.5)
			return false;
		const std::array<double, 2> no{0, 1};
		auto inconsistent = pade<0, 1>(std::span<const double>{no}, 0., {-1, 1});
		if (inconsistent || inconsistent.error().reason != PadeError::inconsistent)
			return false;
		const std::array<double, 4> singular{1., 1., 1. + 1.e-9, 1.};
		PadeOptions<double> options;
		options.minimum_pivot_ratio = 1e-6;
		auto bad = pade<1, 2>(std::span<const double>{singular}, 0., {-1, 1}, options);
		if (bad || bad.error().reason != PadeError::ill_conditioned)
			return false;
		const std::array<double, 7> series{1., 1., .5, 1. / 6, 1. / 24, 1. / 120, 1. / 720};
		auto high = pade<3, 3>(std::span<const double>{series}, 0., {-1, 1});
		if (!high)
			return false;
		constexpr std::array expected{1., .5, .1, 1. / 120};
		for (unsigned k = 0; k < 4; ++k)
		{
			if (std::abs(high->local.numerator[k] - expected[k]) > 1.e-12 ||
			    std::abs(high->local.denominator[k] - (k % 2 ? -1 : 1) * expected[k]) > 1.e-12)
				return false;
		}
		for (unsigned k = 0; k < 7; ++k)
		{
			double residual = k <= 3 ? -high->local.numerator[k] : 0;
			for (unsigned j = 0; j <= std::min(3u, k); ++j)
				residual += high->local.denominator[j] * series[k - j];
			if (std::abs(residual) > 1.e-14)
				return false;
		}
		return true;
	}
} // namespace
auto polynomial() -> bool
{
	return pade_cases() && rational_cases() && bernstein_cases() && fit_cases() && chebyshev_cases() && basis_cases() &&
	       multivariate_cases() && typed_cases() && series_cases() && evaluation_cases() && calculus_cases() &&
	       division_cases() && arithmetic_cases() && storage_cases();
}
