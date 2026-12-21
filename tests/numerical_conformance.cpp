#include <cstdio>

#include "almond/math/geometry/triangle_query.hpp"
#include "almond/math/interpolation/grid.hpp"
#include "almond/math/numbers/compact.hpp"
#include "cases/comparison.hpp"
#include "cases/root_workloads.hpp"
namespace
{
	using namespace almond::math;
	using namespace almond::math::tests::cases;
	auto signs() -> bool
	{
		const Case sign{"orientation", "nearly collinear", Rule::category};
		for (double s : {0x1p-600, 1., 0x1p500})
		{
			for (double y : {std::nextafter(s, 0.), s, std::nextafter(s, 2 * s)})
			{
				auto a = linalg::make_vec(0., 0.), b = linalg::make_vec(s, s), c = linalg::make_vec(s, y);
				auto actual = geometry::orientation(a, b, c);
				int value = actual == geometry::Orientation::positive ? 1 :
				            actual == geometry::Orientation::negative ? -1 :
				                                                        0;
				const multiprecision::Rational det =
					*multiprecision::from_binary(s) *
					(*multiprecision::from_binary(y) - *multiprecision::from_binary(s));
				int exact = det > 0 ? 1 : det < 0 ? -1 : 0;
				if (!sign.accepts(value, exact) || sign.passes(value + 1, value + 1, exact))
					return false;
			}
		}
		return true;
	}
	auto grid_stride() -> bool
	{
		using namespace interpolation;
		const std::array knots{0.f, 1.f};
		const Axis<float> a{knots};
		const std::array data{0.f, 1.f, 2.f, 3.f, -1.f, 0.f, 1.f, 2.f};
		const auto w = GridWeights<float, 3>::prepare({a, a, a}, {.25f, .5f, .75f}).value();
		auto test = [&](Index<3> stride)
		{
			auto view = TensorView<const float, 3>::make(std::span{data}, {2, 2, 2}, stride).value();
			return w.apply(view).value().value;
		};
		const Case probe{"x+2y-z", "x fastest", Rule::numeric, 1e-7, 0};
		return probe.accepts(test({1, 2, 4}), .5) && !probe.accepts(test({2, 1, 4}), .5);
	}
	auto multiplicity() -> bool
	{
		using namespace almond::math::tests::distortion;
		const auto d = polynomial::derivative(camera()).value();
		const auto r = request();
		auto both = exact::isolate(d, r);
		if (!exact::verify(d, r, both) || both.roots.size() != 2)
			return false;
		auto forged = both;
		++forged.roots[0].multiplicity;
		both.roots.erase(both.roots.begin());
		return !exact::verify(d, r, forged) && !exact::verify(d, r, both);
	}
} // namespace
auto numerical_conformance() -> bool
{
	using namespace almond::math;
	const Case bits{"BF16", "smallest subnormal", Rule::bits};
	auto code = std::bit_cast<unsigned>(numbers::widen(numbers::BF16::from_bits(1)));
	if (!bits.accepts(code, 65536) || bits.passes(code ^ 1u, code ^ 1u, 65536) || !signs() || !grid_stride() ||
	    !multiplicity())
		return false;
	auto branch = tests::distortion::branch();
	if (!branch || !(branch->pixel_error < 1.e-9))
		return false;
	std::printf("distortion-pixels %.17g\n", branch->pixel_error);
	std::puts("rejected bit sign multiplicity stride missing-root");
	return true;
}
