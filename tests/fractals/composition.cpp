#include "almond/math/fractals/complex_maps.hpp"
#include "almond/math/fractals/composition.hpp"
#include "almond/math/graph.hpp"
#include "almond/math/numbers/octonion.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_composition() -> bool
	{
		using namespace fractals;
		using enum CompositionMode;
		Clause a{leaf}, b{leaf, {}, {}, 1}, c{leaf, {}, {}, 2};
		auto make = [&](Clause end)
		{
			return compose_steps<double, int>(
				{a, b, c, end},
				[](size_t i, double x, int, std::uint64_t)
				{
					return i == 0 ? x + 1 : i == 1 ? 2 * x : x - 1;
				},
				3);
		};
		if (make({sequence, {0, 1}})->apply(2, 0, 0) != 6 || make({sequence, {1, 0}})->apply(2, 0, 0) != 5 ||
		    make({sum, {0, 1}, {.5, .5}})->apply(2, 0, 0) != 3.5 || make({sequence, {0, 3}}) ||
		    make({sequence, {0, 1}, {}, 0, typeid(linalg::Vec3<float>)}))
			return false;
		auto cycle = make({periodic, {0, 0, 1, 2}}).value();
		auto random = make({choose, {0, 1}, {.1, .9}}).value();
		if (cycle.apply(3, 0, 5) != 4 || cycle.apply(3, 0, 6) != 6 || cycle.apply(3, 0, 7) != 2 ||
		    random.apply(2, 0, 28, {1, 2}, 9) != random.apply(2, 0, 28, {1, 2}, 9))
			return false;
		using O = numbers::Octonion<double>;
		using Q = linalg::Quat<double>;
		auto basis = [](size_t i, O, int, auto)
		{
			return i == 0 ? O{Q{0, 1, 0, 0}} : i == 1 ? O{Q{0, 0, 1, 0}} : O{Q{}, Q{1, 0, 0, 0}};
		};
		auto left = compose_steps<O, int>({a, b, c, {product, {0, 1}}, {product, {3, 2}}}, basis, 3).value();
		auto right = compose_steps<O, int>({a, b, c, {product, {1, 2}}, {product, {0, 3}}}, basis, 3).value();
		if (left.apply({}, 0, 0) == right.apply({}, 0, 0))
			return false;
		using M = Memory<double>;
		using C = numbers::Complex<double>;
		auto custom = [](size_t, M s, C p, auto)
		{
			return M{s.z * s.z + p + s.previous * .35, s.z};
		};
		auto fn = compose_steps<M, C>({a}, custom, 1).value();
		auto built = graph::record(
						 [&](graph::Recorder& rec)
						 {
							 auto x = rec.input<M>("input");
							 return std::pair{x, rec.apply<M>(
													 "custom",
													 [fn](M v)
													 {
														 return fn.apply(v, C{.1}, 0).value();
													 },
													 x)};
						 })
		                 .value();
		graph::Execution run(built.plan);
		M state{C{.25}, C{-.5}};
		return run.set(built.ports.first, state) && run.evaluate(built.ports.second) == custom(0, state, C{.1}, 0) &&
		       compose_steps<M, C>({a}, custom, 1, {true, false}).error() == BuildError::missing_gpu &&
		       compose_steps<M, C>({a}, custom, 1, {false, true}).error() == BuildError::missing_derivative;
	}
} // namespace almond::math::tests
