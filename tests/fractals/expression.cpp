#include <complex>

#include "../../examples/fractals/expression.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_expression() -> bool
	{
		using namespace fractals;
		using namespace demo::formula;
		Editor e;
		auto p = e.replace("sin(z)-cos(c)+exp(i*pi)+conj(prev)+(a/b)*z^-2");
		State s{Complex{.5, .25}, Complex{.125, -.5}};
		Arguments args;
		if (!p)
			return false;
		auto step = e.program.step(s, args);
		using Z = std::complex<double>;
		Z z{.5, .25};
		auto expected = std::sin(z) - std::cos(Z{-.745, .113}) - 1. + Z{.125, .5} + 3.5 / (z * z);
		if (!step || std::abs(expected - Z{step->z.real, step->z.imaginary}) > 1e-12 || step->previous != s.z)
			return false;
		std::string many = "z";
		for (int i = 0; i < 34; ++i)
			many += "+z";
		for (auto bad : {std::string("(z+c"), std::string("z^c"), std::string("z^1.5"), std::string("name"),
		                 std::string(21, '-') + "z", std::string(257, 'z'), many})
		{
			auto failure = e.replace(bad);
			if (failure || failure.error().at > bad.size() || failure.error().reason.empty() || e.revision != 2 ||
			    e.program.step(s, args)->z != step->z)
				return false;
		}
		return Parser::compile("z/(1-1)")->step(s, args).error().at == 1 && e.replace("z^2+c+0.35*prev") &&
		       e.program.step(s, args)->z == s.z * s.z + args.c + s.previous * .35;
	}
} // namespace almond::math::tests
