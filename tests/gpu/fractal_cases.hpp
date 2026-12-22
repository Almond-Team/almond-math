#pragma once
#include <bit>
#include <cmath>
#include <numeric>
#include <string>

#include "almond/math/sampling.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	void measure_fractals(Suite& suite);
	void fractal_orbit(Suite& suite, const std::string& kind);
	void fractal_local(Suite& suite, const std::string& kind);
	void fractal_sparse(Suite& suite, const std::string& kind);
	void fractal_zoom(Suite& suite, const std::string& kind);
	void fractal_flame(Suite& suite, const std::string& kind);
	void fractal_spatial(Suite& suite, const std::string& kind);
	void fractal_algebra(Suite& suite, const std::string& kind);
	void fractal_projection(Suite& suite, const std::string& kind);
	inline void fractal_variation(Suite& suite, const std::string& kind, unsigned count)
	{
		const auto path = "precise-column/" + kind + "/variation.spv";
		Words ids(count);
		std::iota(ids.begin(), ids.end(), 0u);
		std::cout << "fractal\t" << path << '\t' << count << '\n';
		auto output = suite.run({suite.root / path}, ids, 3uz * count, count);
		const auto key = kind + "/" + std::to_string(count);
		for (unsigned i = 0; i < count; ++i)
		{
			const auto word = almond::math::sampling::sample_word({17, i, 1, 2}) & 1u;
			suite.check({"fractal-choice", key, Rule::category}, i, word, output[3uz * i], word);
			for (unsigned k = 0; k < 2; ++k)
			{
				const auto x = k ? -.625 : 1.25;
				const auto ref = word ? x / (1.25 * 1.25 + .625 * .625) : std::sin(x);
				const auto f = static_cast<float>(x);
				const auto cpu = word ? f / (1.25f * 1.25f + .625f * .625f) : std::sin(f);
				suite.check({k ? "fractal-y" : "fractal-x", key}, i, cpu, std::bit_cast<float>(output[3uz * i + k + 1]),
				            ref);
			}
		}
	}
} // namespace gpu_tests
