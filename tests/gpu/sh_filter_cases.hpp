#pragma once
#include "../cases/harmonics.hpp"
#include "almond/math/spectral/sh/filter.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	inline void sh_filter_cases(Suite& s, const Path& dir)
	{
		using namespace harmonics;
		using namespace almond::math;
		Words in;
		for (const auto& d : directions)
		{
			for (unsigned k = 0; k < 3; ++k)
				in.push_back(std::bit_cast<unsigned>(static_cast<float>(d.coordinates()[k])));
			in.push_back(std::bit_cast<unsigned>(2.f));
			in.push_back(std::bit_cast<unsigned>(.125f));
		}
		const auto out =
			s.run({dir / "sh_filter.spv"}, in, directions.size() * 33, static_cast<unsigned>(directions.size()));
		std::size_t offset = 0;
		for (const auto& d : directions)
		{
			const auto b = sh::low_basis(d).value();
			s.check({"sh-filter-status", "valid", Rule::category}, offset, 0, out[offset], 0);
			for (unsigned i = 0; i < 2; ++i)
			{
				const auto response = i ? sh::Lambert::unit_albedo : sh::Lambert::irradiance;
				for (unsigned l = 0; l <= 3; ++l)
					for (int m = -int(l); m <= int(l); ++m)
					{
						const auto k = *sh::index(l, m);
						const double actual = sh::lambert_multiplier(l, response) * (1 + .25 * b[k]);
						const auto ref = std::array{1., 2. / 3, .25, 0.}[l] * (i ? 1 : std::numbers::pi) *
						                 (1 + .25 * reference(d, l, m));
						const auto pos = offset + 1 + 16 * i + k;
						s.check({"sh-filter", "E,E/pi"}, pos, actual, std::bit_cast<float>(out[pos]), ref);
					}
			}
			offset += 33;
		}
	}
} // namespace gpu_tests
