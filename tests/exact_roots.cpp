#include "almond/math/interop/exact.hpp"
#include "cases/root_workloads.hpp"
namespace
{
	namespace poly = almond::math::polynomial;
	using namespace almond::math::exact;
	auto normalization() -> bool
	{
		const Polynomial p{{Rational{2, 3}, Rational{-4, 5}, 0, 0}};
		const auto normal = normalize(p);
		if (normal.content != Rational{-2, 15} || normal.primitive.coefficients != std::vector<Rational>{-5, 6})
			return false;
		const std::array<BigInt, 2> integers{-37, 1};
		const auto outside = import_integers(integers);
		if (cauchy_bound(outside).value() <= 37 || cauchy_bound(Polynomial{{0, 0}}) || !cauchy_bound(Polynomial{{2}}))
			return false;
		const std::array input{0.f, 1.f, 0.f, -2.f / 3.f, 0.f, 1.f / 5.f};
		auto camera = import_binary(std::span{input});
		if (!camera)
			return false;
		auto d = poly::derivative(*camera);
		if (!d || (*d)[2] * 67108864 != -134217732 || (*d)[4] * 67108864 != 67108865)
			return false;
		const std::array infinity{std::numeric_limits<float>::infinity()};
		return !import_binary(std::span{infinity});
	}
	auto factor_cases() -> bool
	{

		const Polynomial a{{-2, 0, 1}}, b{{-1, 1}}, c{{3, 1}};
		const auto squared = poly::power(a, 2).value(), cube = poly::power(b, 3).value();
		auto p = poly::multiply(poly::multiply(squared, cube).value(), c).value();
		p = poly::scale(p, Rational{-2, 7}).value();
		const auto factors = square_free(p);
		if (factors.content != Rational{-2, 7} || factors.factors.size() != 3)
			return false;
		Polynomial rebuilt{{factors.content}};
		for (const auto& factor : factors.factors)
		{
			if (polynomial_gcd(factor.polynomial, poly::derivative(factor.polynomial).value()).size() != 1)
				return false;
			for (const auto& other : factors.factors)
				if (&factor != &other && polynomial_gcd(factor.polynomial, other.polynomial).size() != 1)
					return false;
			rebuilt = poly::multiply(rebuilt, poly::power(factor.polynomial, factor.multiplicity).value()).value();
		}
		auto only = square_free(squared);
		return rebuilt.coefficients == p.coefficients && only.factors.size() == 1 &&
		       only.factors.front().multiplicity == 2 && only.radical.coefficients == a.coefficients;
	}
	auto sturm_cases() -> bool
	{

		const auto chain = sturm(Polynomial{{0, -1, 0, 1}});
		if (chain.terms.size() != 4 || chain.terms[2][1] <= 0 || chain.terms.back()[0] <= 0 ||
		    chain.open_count(-1, 1) != 1 || chain.open_count(-1, 0) || chain.open_count(0, 1) ||
		    chain.open_count(-2, 2) != 3)
			return false;
		for (int x : {-1, 0, 1})
			if (!chain.root_at(x) || chain.variations(x, Side::left) != 1 + chain.variations(x, Side::right))
				return false;
		auto none = sturm(Polynomial{{1, 0, 1}});
		return none.terms.back()[0] < 0 && none.open_count(-10, 10) == 0 &&
		       none.variations(0, Side::left) == none.variations(1, Side::right);
	}
	auto endpoint_cases() -> bool
	{

		auto p = poly::multiply(poly::power(Polynomial{{0, 1}}, 2).value(), poly::power(Polynomial{{-1, 1}}, 4).value())
		             .value();
		p = poly::multiply(p, poly::power(Polynomial{{-2, 1}}, 3).value()).value();
		Request request{Range{0, 2}};
		const auto result = isolate(p, request);
		if (!verify(p, request, result) || result.roots != std::vector<Root>{{{0, 0}, 2}, {{1, 1}, 4}, {{2, 2}, 3}})
			return false;
		request.domain = Range{1, 1};
		const auto point = isolate(p, request);
		if (!verify(p, request, point) || point.roots != std::vector<Root>{{{1, 1}, 4}})
			return false;
		request.domain = Range{1, 0};
		if (isolate(p, request).status != Status::invalid_domain)
			return false;
		request.domain.reset();
		request.width = 0;
		return isolate(p, request).status == Status::invalid_width;
	}
	auto isolation_cases() -> bool
	{

		const Polynomial p = poly::multiply(poly::multiply(poly::power(Polynomial{{-2, 0, 1}}, 2).value(),
		                                                   poly::power(Polynomial{{-1, 1}}, 3).value())
		                                        .value(),
		                                    Polynomial{{3, 1}})
		                         .value();
		auto result = isolate(p);
		if (result.roots.size() != 4 || !verify(p, {}, result))
			return false;
		constexpr std::array expected{1u, 2u, 3u, 2u};
		for (std::size_t k = 0; k < 4; ++k)
		{
			const auto& [r, m] = result.roots[k];
			if (m != expected[k] || (k && result.roots[k - 1].bounds.upper >= r.lower))
				return false;
			if (k == 0 && (r.lower > -3 || r.upper < -3))
				return false;
			if (k == 2 && (r.lower > 1 || r.upper < 1))
				return false;
			if (k == 1 && (r.lower * r.lower < 2 || r.upper * r.upper > 2))
				return false;
			if (k == 3 && (r.lower * r.lower > 2 || r.upper * r.upper < 2))
				return false;
		}
		const Polynomial outside{{-37, 1}};
		auto far = isolate(outside);
		return verify(outside, {}, far) && far.roots.size() == 1 && far.roots[0].bounds.lower <= 37 &&
		       far.roots[0].bounds.upper >= 37 &&
		       isolate(poly::scale(p, Rational{-3, 19}).value()).roots == result.roots;
	}
	auto certificate_cases() -> bool
	{

		const Rational separation{1, BigInt{1} << 100}, width{1, BigInt{1} << 110};
		const Polynomial p = poly::multiply(Polynomial{{1, -2, 1}}, Polynomial{{-1 - separation, 1}}).value();
		Request request{Range{0, 2}};
		auto pair = isolate(p, request);
		if (pair.roots.size() != 2 || !verify(p, request, pair))
			return false;
		auto refined = refine(p, request, pair, width);
		request.width = width;
		if (!verify(p, request, refined) || refined.roots.size() != 2 || refined.roots[0].multiplicity != 2 ||
		    refined.roots[1].multiplicity != 1)
			return false;
		for (std::size_t i = 0; i < 2; ++i)
		{
			auto& r = refined.roots[i].bounds;
			if (r.lower < pair.roots[i].bounds.lower || r.upper > pair.roots[i].bounds.upper ||
			    r.upper - r.lower > width || r.lower > 1 + i * separation || r.upper < 1 + i * separation ||
			    r.lower.convert_to<double>() != 1 || r.upper.convert_to<double>() != 1)
				return false;
		}
		auto fake = refined;
		fake.roots[0].multiplicity = 1;
		if (verify(p, request, fake))
			return false;
		fake = refined;
		fake.roots[0].bounds = {0, 0};
		if (verify(p, request, fake))
			return false;
		fake = refined;
		fake.roots.pop_back();
		return !verify(p, request, fake) && refine(p, request, fake, width).status == Status::invalid_certificate;
	}
	auto limit_cases() -> bool
	{

		for (const auto& p : {Polynomial{{7}}, Polynomial{{1, 0, 1}}})
		{
			auto empty = isolate(p);
			if (empty.status != Status::complete || !empty.roots.empty() || !verify(p, {}, empty))
				return false;
		}
		if (isolate(Polynomial{{0, 0}}).status != Status::identically_zero)
			return false;
		const Rational tiny{1, BigInt{1} << 100};
		auto p = poly::multiply(Polynomial{{-1, 1}}, Polynomial{{-1 - tiny, 1}}).value();
		Request request{Range{0, 3}};
		request.limits.subdivisions = 5;
		auto halted = isolate(p, request);
		if (halted.status != Status::step_limit || halted.statistics.subdivisions != 5 || halted.unresolved.empty() ||
		    verify(p, request, halted))
			return false;
		request.limits = {};
		request.limits.bits = 32;
		auto cap = isolate(p, request);
		if (cap.status != Status::storage_limit || !cap.unprocessed_domain)
			return false;
		request.limits = {};
		request.limits.pending = 1;
		request.domain = Range{-2, 2};
		auto stack = isolate(Polynomial{{-1, 0, 1}}, request);
		return stack.status == Status::storage_limit && stack.unresolved.size() == 1 &&
		       stack.statistics.max_pending == 1;
	}
	auto distortion_cases() -> bool
	{
		const auto branch = almond::math::tests::distortion::branch();
		return branch && branch->pixel_error < 1.e-9;
	}
	auto reference_cases() -> bool
	{

		// CGAL Algebraic_kernel_d/Solve_1.cpp, positive roots of (x²-2)(x²-3).
		const Polynomial cgal{{6, 0, -5, 0, 1}};
		Request positive{Range{0, 10}};
		auto answers = isolate(cgal, positive);
		if (!verify(cgal, positive, answers) || answers.roots.size() != 2)
			return false;
		for (std::size_t i = 0; i < 2; ++i)
		{
			const auto& [r, m] = answers.roots[i];
			if (m != 1 || r.lower * r.lower > i + 2 || r.upper * r.upper < i + 2)
				return false;
		}
		// Sage real_roots.pyx: endpoints and close neighbours of the double roots at ±1.
		const Polynomial endpoints{{0, 2, -3, 1}};
		Request interval{Range{0, 2}};
		if (isolate(endpoints, interval).roots != std::vector<Root>{{{0, 0}, 1}, {{1, 1}, 1}, {{2, 2}, 1}})
			return false;
		const BigInt v = BigInt{1} << 40;
		const Rational u{v + 1, v};
		const Polynomial p = poly::multiply(Polynomial{{1, 0, -2, 0, 1}}, Polynomial{{-u, 0, 1}}).value();
		auto close = isolate(p);
		if (!verify(p, {}, close) || close.roots.size() != 4)
			return false;
		constexpr std::array multiplicities{1u, 2u, 2u, 1u};
		for (std::size_t i = 0; i < 4; ++i)
		{
			const auto& [r, m] = close.roots[i];
			if (m != multiplicities[i])
				return false;
			const Rational squared = m == 1 ? u : Rational{1};
			if (std::min(Rational(r.lower * r.lower), Rational(r.upper * r.upper)) > squared ||
			    std::max(Rational(r.lower * r.lower), Rational(r.upper * r.upper)) < squared)
				return false;
		}
		return true;
	}
} // namespace
auto exact_roots() -> bool
{
	return reference_cases() && distortion_cases() && limit_cases() && certificate_cases() && isolation_cases() &&
	       endpoint_cases() && sturm_cases() && factor_cases() && normalization();
}
