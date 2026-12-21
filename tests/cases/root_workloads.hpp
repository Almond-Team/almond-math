#pragma once
#include <numbers>

#include "almond/math/interop/exact.hpp"
#include "almond/math/roots/bracket.hpp"
namespace almond::math::tests::distortion
{
	using namespace exact;
	inline auto camera() -> Polynomial
	{
		constexpr std::array coefficients{0.f, 1.f, 0.f, -2.f / 3.f, 0.f, 1.f / 5.f};
		return import_binary(std::span{coefficients}).value();
	}
	inline auto request() -> Request
	{
		return {Range{0, 2}, Rational{1, BigInt{1} << 60}};
	}
	inline auto invert(double limit, double target)
	{
		constexpr double k1 = -2.f / 3.f, k2 = 1.f / 5.f;
		return roots::brent(
			[=](double theta)
			{
				const double s = theta * theta;
				return theta * (1 + s * (k1 + s * k2)) - target;
			},
			0., limit);
	}
	struct Branch
	{
		double limit, target, pixel_error;
		std::size_t calls;
	};
	inline auto branch() -> std::optional<Branch>
	{
		const auto p = camera();
		const auto d = polynomial::derivative(p).value();
		const auto r = request();
		const auto roots = isolate(d, r);
		if (!verify(d, r, roots) || roots.roots.size() != 2)
			return {};
		const auto &a = roots.roots[0], &b = roots.roots[1];
		if (a.multiplicity != 1 || b.multiplicity != 1 || a.bounds.lower <= Rational{99989, 100000} ||
		    a.bounds.upper >= Rational{99990, 100000} || b.bounds.lower <= Rational{100010, 100000} ||
		    b.bounds.upper >= Rational{100011, 100000})
			return {};
		constexpr double spacing = std::numbers::pi / 4096;
		if (a.bounds.lower <= 1303 * spacing || b.bounds.upper >= 1304 * spacing)
			return {};
		if (evaluate(d.coefficients, 0) <= 0 || evaluate(d.coefficients, 1) * 67108864 != -3 ||
		    evaluate(d.coefficients, 2) <= 0)
			return {};
		constexpr std::array rounded{1.f, 0.f, 3.f * (-2.f / 3.f), 0.f, 5.f * (1.f / 5.f)};
		const auto earlier = import_binary(std::span{rounded}).value();
		const auto other = isolate(earlier, r);
		if (!verify(earlier, r, other) || other.roots != std::vector<Root>{{{1, 1}, 2}} || verify(d, r, other))
			return {};
		const double limit = std::nextafter(a.bounds.lower.convert_to<double>(), 0.);
		const auto sample = evaluate(p.coefficients, Rational{9, 10});
		const double target = sample.convert_to<double>();
		const auto answer = invert(limit, target);
		if (!answer.converged() || !answer.estimate || std::abs(*answer.estimate - .9) > 1.e-12)
			return {};
		const auto theta = multiprecision::from_binary(*answer.estimate).value();
		const Rational pixels = 1000 * abs(evaluate(p.coefficients, theta) - sample);
		return Branch{limit, target, pixels.convert_to<double>(), answer.evaluations};
	}
} // namespace almond::math::tests::distortion
