#pragma once

#include "almond/math/probability/pushforward.hpp"
#include "suite.hpp"

namespace gpu_tests
{
	inline void area_cases(Suite& s, const Path& dir)
	{
		using namespace almond::math::probability;
		using enum WeightStatus;
		using D = Density<Measure::area, float>;
		constexpr Support mesh{1, 1}, sphere{2, 1};
		struct Example
		{
			float density, distance, cosine;
			WeightStatus status;
			double expected;
			bool outside_support = false;
		};
		constexpr std::array examples{Example{.1f, 1, 1, inside, .1},
		                              Example{.1f, 2, -1, inside, .4},
		                              Example{.1f, 2, .25f, inside, 1.6},
		                              Example{.1f, 0, 1, singular, 0},
		                              Example{.1f, 1, 0, singular, 0},
		                              Example{0, 0, 0, outside, 0, true},
		                              Example{0, 1, 1, inside, 0},
		                              Example{-.1f, 1, 1, invalid, 0},
		                              Example{1, -2, 1, invalid, 0},
		                              Example{1, 1, std::numeric_limits<float>::quiet_NaN(), invalid, 0},
		                              Example{1, std::numeric_limits<float>::infinity(), 1, invalid, 0},
		                              Example{1, 1, 1.25f, invalid, 0},
		                              Example{1, 1e-25f, 1, invalid, 0},
		                              Example{1e30f, 1e10f, 1, overflow, 0}};
		Words in;
		for (auto e : examples)
		{
			in.push_back(std::bit_cast<unsigned>(e.density));
			in.push_back(std::bit_cast<unsigned>(e.distance));
			in.push_back(std::bit_cast<unsigned>(e.cosine));
			in.push_back(static_cast<unsigned>(e.outside_support ? outside : inside));
		}
		const auto out = s.run({dir / "area.spv"}, in, 2 * examples.size(), static_cast<unsigned>(examples.size()));
		for (std::size_t i = 0; i < examples.size(); ++i)
		{
			const auto e = examples[i];
			const auto a = e.outside_support ? D::outside(mesh) : D::make(mesh, e.density);
			const auto cpu = area_to_solid_angle(AreaHit{a, e.distance, e.cosine}, sphere);
			s.check({"area-status", "dA/dOmega", Rule::category}, i, static_cast<unsigned>(cpu.status()),
			        out[2 * i + 1], static_cast<unsigned>(e.status));
			s.check({"area-density", "dA/dOmega"}, i, cpu.value(), std::bit_cast<float>(out[2 * i]), e.expected);
		}
		s.check({"area-density-sum", "two hits"}, 0, .5, std::bit_cast<float>(out[0]) + std::bit_cast<float>(out[2]),
		        .5);
	}
} // namespace gpu_tests
