#pragma once
#include "../cases/polarized.hpp"
#include "almond/math/gpu/psh.hpp"
#include "almond/math/linalg/quaternion.hpp"
#include "almond/math/spectral/psh/filter.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	inline void psh_cases(Suite& s, const Path& dir)
	{
		using namespace almond::math;
		using namespace almond::math::tests::cases::polarized;
		const auto q = linalg::UnitQuat<double>::from_axis_angle(linalg::make_vec(-1., 1., 3.), .76).value();
		auto r = lie::SO<3, double>::from_matrix(linalg::to_matrix(q)).value();
		auto plan = sh::Rotation::make(3, r).value();
		Words in;
		std::vector<std::array<double, 116>> expected;
		auto append = [&]<std::size_t L>()
		{
			auto rotation = sh::Rotation::make(L, r).value();
			using C = psh::Coefficients<L>;
			for (double z : {1., .625, -.125, -1.})
			{
				auto f = frame(z, .54);
				C c{};
				for (std::size_t k = 0; k < c.size; k++)
					c.data[k] = .4 * std::sin(.231 * (double(k) + 1) + z);
				const Light x{f, 1., .32, -.13, .1};
				for (double psi : {0., .37})
				{
					auto g = *f.twist(psi);
					auto y = change_frame(x, g).value();
					auto sw = gpu::stokes_words(y).value();
					auto cw = gpu::psh_words(c).value();
					in.insert(in.end(), sw.begin(), sw.end());
					in.push_back(std::bit_cast<unsigned>(.125f));
					in.push_back(unsigned(L));
					in.insert(in.end(), cw.begin(), cw.end());
					auto& row = expected.emplace_back();
					auto rotated = psh::rotate(rotation, c).value();
					auto unpack = [&](unsigned offset)
					{
						auto words = gpu::psh_words(rotated).value();
						for (unsigned k = 0; k < 56; k++)
							row[offset + k] = std::bit_cast<float>(words[k]);
					};
					unpack(0);
					auto basis = psh::Basis<L>::make(g).value();
					basis.accumulate(rotated, y, .125).value();
					unpack(56);
					auto result = basis.evaluate(rotated).value();
					row[112] = result.i;
					row[113] = result.q;
					row[114] = result.u;
					row[115] = result.v;
				}
			}
		};
		append.operator()<0>();
		append.operator()<1>();
		append.operator()<2>();
		append.operator()<3>();
		require(in.size() == 71 * expected.size());
		for (double x : plan.blocks())
			in.push_back(std::bit_cast<unsigned>(float(x)));
		const auto out = s.run({dir / "psh.spv"}, in, 121 * expected.size(), static_cast<unsigned>(expected.size()));
		std::size_t j = 0;
		for (auto& row : expected)
		{
			for (unsigned k = 0; k < 5; k++)
			{
				auto status = k == 4 ? 8. : 0.;
				s.check({"psh-status", "degree,short", Rule::category}, j + k, status, out[j + k], status);
			}
			for (unsigned k = 0; k < 116; k++)
				s.check({"psh", k < 56  ? "rotate" :
				                k < 112 ? "add" :
				                          "evaluate"},
				        j + 5 + k, row[k], std::bit_cast<float>(out[j + 5 + k]), row[k]);
			j += 121;
		}
	}
} // namespace gpu_tests
