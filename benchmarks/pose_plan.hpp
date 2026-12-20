#pragma once
#include "../examples/pose_fit.hpp"
#include "almond/math/calculus/reverse.hpp"
namespace almond::math::benchmarks
{
	/// First-order left chart at zero. The six input derivatives equal those through Exp at zero.
	inline auto pose_program()
	{
		calculus::reverse::Tape<double> tape;
		auto x = tape.input(), y = tape.input(), z = tape.input();
		auto u = tape.input(), v = tape.input(), w = tape.input();
		auto a = 4. * y + z + u + 2., b = 2. * z - 4. * x + v - 1., c = w - x - 2. * y + 4.;
		auto rx = 2. * a / c + 1., ry = -4. * b / c - 2.;
		return tape.freeze({0.5 * (rx * rx + ry * ry)}, calculus::reverse::Optimization::arithmetic);
	}
	struct PosePlan
	{
		calculus::reverse::Program<double> program = pose_program();
		calculus::reverse::Workspace<double> workspace;
		std::array<double, 6> gradient{};
		auto run()
		{
			auto before = program.statistics().evaluations;
			auto s = program.linearize(std::array<double, 6>{}).value();
			auto backward = s.gradient_into(gradient, workspace).value();
			return std::pair{program.statistics().evaluations - before, backward};
		}
	};
} // namespace almond::math::benchmarks
