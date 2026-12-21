#include "almond/math/calculus/quadrature.hpp"
namespace
{
	namespace q = almond::math::calculus::quadrature;
	using namespace q;
	auto fixed_cases() -> bool
	{
		auto cube = [](double x)
		{
			return x * x * x;
		};
		auto fifth = [](double x)
		{
			return x * x * x * x * x;
		};
		auto y = fixed(0., 2., cube, {Rule::simpson});
		if (!y || y.error || std::abs(y.value - 4) > 1.e-14 || y.evaluations != 3 ||
		    fixed(2., 2., cube, {Rule::gauss3}).evaluations)
			return false;
		if (fixed(0., 2., cube, {.rule = Rule::simpson, .panels = 3}) ||
		    std::abs(fixed(0., 1., fifth, {Rule::gauss3}).value - 1. / 6) > 1e-14 ||
		    std::abs(fixed(0., 1., fifth, {Rule::gauss2}).value - 1. / 6) < 1e-6)
			return false;
		for (auto rule : {Rule::midpoint, Rule::trapezoid, Rule::simpson, Rule::gauss2, Rule::gauss3, Rule::gauss5})
		{
			auto linear = fixed(2., 0.,
			                    [](double x)
			                    {
									return x;
								},
			                    {rule});
			if (!linear || std::abs(linear.value + 2) > 1e-14)
				return false;
		}
		std::array x{2., 1., 0.}, u{0., 1., 3.}, v{8., 1., 0.};
		return table<double>(x, v, Rule::simpson).value == -4 && table<double>(u, v, Rule::trapezoid).value == 5.5 &&
		       !table<double>(u, v, Rule::simpson) && !table<double>(v, std::span{x}.first(2), Rule::trapezoid);
	}
	auto adaptive_cases() -> bool
	{

		std::size_t count = 0;
		auto vector = [&](double x)
		{
			++count;
			return almond::math::linalg::make_vec(x, x * x);
		};
		auto r = q::integrate(-1., 1., vector, Options<double>{Rule::kronrod15, 1.e-12, 1.e-12},
		                      [](const auto& y)
		                      {
								  return almond::math::linalg::length(y);
							  });
		if (!r || !r.error || count != r.evaluations || count != 15 ||
		    std::abs(r.value[0]) + std::abs(r.value[1] - 2. / 3) > 1e-14)
			return false;
		auto limited = q::integrate(-1., 1., vector, Options<double>{.budget = 7});
		if (limited || limited.evaluations != 7 || limited.status != Status::budget)
			return false;
		auto f = [](double x)
		{
			return x > .99 ? 1. : 0.;
		};
		const std::array breaks{.99};
		auto missed = q::integrate(0., 1., f, Options<double>{Rule::gauss35});
		if (!missed || missed.error != 0 || missed.value != 0 || missed.evaluations != 8)
			return false;
		for (auto rule : {Rule::gauss35, Rule::kronrod15, Rule::tanh_sinh})
		{
			auto hit = q::integrate(0., 1., f, Options<double>{.rule = rule, .atol = 1.e-10, .breaks = breaks});
			if (!hit || std::abs(hit.value - .01) > 1.e-10)
				return false;
		}
		auto cc = q::integrate(
			0., 1.,
			[](double x)
			{
				return x * x;
			},
			Options<double>{Rule::clenshaw_curtis, 1e-12});
		if (!cc || cc.evaluations != 17 || std::abs(cc.value - 1. / 3) > 1.e-13)
			return false;
		auto peak = [](double x)
		{
			return 1 / (1 + 100 * x * x);
		};
		for (auto rule : {Rule::kronrod15, Rule::clenshaw_curtis})
		{
			auto loose = q::integrate(-1., 1., peak, Options<double>{rule, 1e-3});
			auto tight = q::integrate(-1., 1., peak, Options<double>{rule, 1e-10});
			if (!loose || !tight || tight.evaluations <= loose.evaluations || !tight.splits ||
			    std::abs(tight.value - .2 * std::atan(10.)) > 1.e-10)
				return false;
		}
		auto impossible = q::integrate(1., std::nextafter(1., 2.), peak);
		return impossible.status == Status::roundoff && !impossible.evaluations;
	}
	auto singular_cases() -> bool
	{

		bool endpoint = false;
		auto f = [&](double x)
		{
			endpoint |= x == 0 || x == 1;
			return 1. / std::sqrt(x);
		};
		Options<double> o{Rule::tanh_sinh, 1e-10};
		auto finite = q::integrate(0., 1., f, o);
		if (!finite || endpoint || std::abs(finite.value - 2.) > 1.e-10)
			return false;
		auto broken = q::integrate(
			0., 1.,
			[](double x)
			{
				return 1 / (x - .5);
			},
			o);
		return broken.status == Status::non_finite &&
		       q::integrate(1., std::nextafter(1., 2.), f, o).status == Status::roundoff;
	}
} // namespace
auto quadrature() -> bool
{
	return singular_cases() && adaptive_cases() && fixed_cases();
}
