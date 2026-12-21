#include <numbers>
#include <numeric>

#include "almond/math/discrete/surface.hpp"
#include "cases/discrete.hpp"
#include "cases/refine.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool round_surface()
	{
		using namespace discrete;
		auto s = cases::sphere();
		for (int level = 0; level < 3; ++level)
		{
			cases::Mesh input(s);
			auto& c = input.c;
			auto m = Metric::from_positions(c, input.x).value();
			auto e = Embedding::prepare(c, m, input.x, NormalWeight::angle).value();
			double defect = std::accumulate(m.defect.begin(), m.defect.end(), 0.);
			if (std::abs(defect - 4 * std::numbers::pi) > 1e-10)
				return false;
			auto reversed = s;
			for (auto& f : reversed.faces)
				std::swap(f[0], f[1]);
			cases::Mesh inv(reversed);
			auto r = Metric::from_positions(inv.c, inv.x).value();
			auto flipped = Embedding::prepare(inv.c, r, inv.x, NormalWeight::angle).value();
			for (Id i = 0; i < c.count(0); ++i)
			{
				if (linalg::dot(e.mean[i], input.x[i]) >= 0 ||
				    std::abs(e.signed_mean[i] + flipped.signed_mean[i]) > 1e-10 ||
				    std::abs(m.gaussian[i] * m.area[i] - m.defect[i]) > 1e-12)
					return false;
			}
			s = cases::refine(s);
		}
		return true;
	}
} // namespace almond::math::tests
