#include <numbers>

#include "suite.hpp"

namespace gpu_tests
{
	namespace
	{
		using Args = std::array<double, 4>;
		// Direct formulas use FP64 central differences and no shader derivative.
		auto oracle(unsigned op, Args x, double frozen) -> double
		{
			auto [a, b, c, d] = x;
			if (op == 0)
			{
				double cs = (1 - c * c) / (1 + c * c), sn = 2 * c / (1 + c * c), scale = std::exp(2 * b), z = 3 + d;
				double u = 16 * (cs * cs * scale + sn * sn + .0625 / (z * z)) / (z * z);
				double v = 20 * (cs * sn * (scale - 1) + .125 / (z * z)) / (z * z);
				double w = 25 * (sn * sn * scale + cs * cs + .25 / (z * z)) / (z * z);
				return std::exp(-.5 * (w * .5625 - v * .75 + u * .25) / (u * w - v * v)) / (1 + std::exp(-a));
			}
			if (op == 1 || op == 2)
			{
				double det = 1 - d * d, it = (a - d * b) / det, id = (b - d * a) / det;
				return c * it + .25 * id + 2 - (c * c - .5 * d * c + .0625) / det +
				       std::exp(-.5 * (a * it + b * id + .3125));
			}
			if (op == 3)
			{
				auto color = .2820947917738781 * (b + .5 * std::cos(std::numbers::pi * a)) +
				             .4886025119029199 * .5 / std::sqrt(5 + c * c);
				return .375 + (color - .375) / (1 + std::exp(-d));
			}
			if (op == 4 || op == 5)
			{
				auto dt = a * std::exp(-b);
				auto tau = op == 4 ? .5 + .25 * dt : frozen;
				return (std::sin(a * d) + 2 + a * (c + 2 * tau * (1 - tau))) * std::exp(-.5 * dt * dt);
			}
			if (op == 6)
			{
				double depth = (3 + c * (d * b - a)) / (1 - .125 * c), u = .125 * depth - a + d * b;
				return depth * std::exp(-.5 * (u * u + b * b));
			}
			if (op == 7)
				return std::exp(c) + a * d;
			double px = .5 * std::cos(b) + 2 * std::sin(b), z = 2 * std::cos(b) - .5 * std::sin(b);
			return ((3 + c) * (3 + c) * (2 + px * px / (z * z)) + 2 * (3 + c) * (4 + d) * (a + .5 * px / (z * z)) -
			        (4 + d) * (4 + d) * (1 + .25 / (z * z))) /
			       (z * z);
		}
	} // namespace

	void splat_diff(Suite& suite, const std::string& kind)
	{
		namespace gpu = almond::math::gpu;
		constexpr Args x{.125, -.25, .25, .375}, seed{.125, .5, -.25, .375};
		constexpr unsigned count = 9;
		Words input;
		for (unsigned op = 0; op < count; ++op)
			for (auto v : x)
				input.push_back(std::bit_cast<unsigned>(float(v)));
		const auto v = gpu::Format{gpu::Layout::std430, 4}.field();
		auto output =
			suite.run({suite.root / "precise-column" / kind / "splat_diff.spv", 64, v, v}, input, count * 8, count);
		constexpr double h = 1e-5;
		auto frozen = .5 + .25 * x[0] * std::exp(-x[1]);
		for (unsigned op = 0; op < count; ++op)
		{
			std::array<double, 8> expected{oracle(op, x, frozen)};
			Args plus = x, minus = x;
			for (unsigned j = 0; j < 4; ++j)
			{
				plus[j] += h * seed[j];
				minus[j] -= h * seed[j];
				Args xp = x, xm = x;
				xp[j] += h;
				xm[j] -= h;
				expected[4 + j] = (oracle(op, xp, frozen) - oracle(op, xm, frozen)) / (2 * h);
				expected[2] += expected[4 + j] * seed[j];
			}
			expected[1] = (oracle(op, plus, frozen) - oracle(op, minus, frozen)) / (2 * h);
			for (unsigned k = 0; k < 8; ++k)
				suite.check({"splat-diff-" + std::to_string(k), kind, Rule::numeric, 5e-6, 3e-5}, op,
				            float(expected[k]), std::bit_cast<float>(output[8 * op + k]), expected[k]);
		}
	}
} // namespace gpu_tests
