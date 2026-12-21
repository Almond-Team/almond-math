#pragma once
#include "../cases/sh_diff.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	inline void sh_diff_cases(Suite& s, const Path& dir)
	{
		using namespace harmonics;
		using namespace almond::math;
		Derivatives<3> data;
		Words in;
		const auto put = [&](double value)
		{
			in.push_back(std::bit_cast<unsigned>(static_cast<float>(value)));
		};
		for (const auto& d : directions)
		{
			for (unsigned k = 0; k < 3; ++k)
				put(d.coordinates()[k]);
			for (unsigned k = 0; k < 3; ++k)
				put(data.tangent[k]);
			put(data.seed);
			for (auto x : data.c)
				put(x);
			for (auto x : data.dc)
				put(x);
		}
		auto out = s.run({dir / "sh_diff.spv"}, in, directions.size() * 21, static_cast<unsigned>(directions.size()));
		std::size_t offset = 0;
		for (auto d : directions)
		{
			auto diff = sh::Differential<>::make(3, d, data.c).value();
			std::array<double, 16> gradient;
			const auto pull = diff.vjp(data.seed, gradient).value();
			auto read = [&](unsigned j) -> double
			{
				return std::bit_cast<float>(out[offset + j]);
			};
			s.check({"sh-primal", "sphere"}, offset, diff.value(), read(0), diff.value());
			const double jvp = diff.jvp(data.tangent, data.dc).value();
			s.check({"sh-jvp", "sphere"}, offset, jvp, read(1), data.difference(d));
			double rhs = 0;
			for (unsigned k = 0; k < 3; ++k)
			{
				s.check({"sh-vjp-direction", "sphere"}, offset + k, pull[k], read(2 + k), pull[k]);
				rhs += data.tangent[k] * read(2 + k);
			}
			for (unsigned k = 0; k < 16; ++k)
			{
				s.check({"sh-vjp-coefficients", "sphere"}, offset + k, gradient[k], read(5 + k), gradient[k]);
				rhs += data.dc[k] * read(5 + k);
			}
			s.check({"sh-adjoint", "sphere"}, offset, jvp * data.seed, rhs, read(1) * data.seed);
			offset += 21;
		}
	}
} // namespace gpu_tests
