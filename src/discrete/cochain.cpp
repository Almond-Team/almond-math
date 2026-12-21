#include "almond/math/discrete/cochain.hpp"
namespace almond::math::discrete
{
	sp::Result<sp::Matrix> incidence(const Complex& c, Id degree, Side side, const Relative& rel)
	{
		if (!rel.compatible(c))
			return std::unexpected(sp::Error::stale);
		if (degree >= c.dimension())
			return std::unexpected(sp::Error::size);
		bool dual = side == Side::dual;
		Id k = dual ? c.dimension() - degree - 1 : degree;
		sp::Triplets t;
		for (Id i = 0; i < c.count(k + 1); ++i)
			if (!rel.excluded(k + 1, i))
				for (auto [j, s] : c.cell(k + 1, i).boundary)
					if (!rel.excluded(k, j))
					{
						if (dual && ((k + 1) % 2))
							s = -s;
						t.push_back({dual ? j : i, dual ? i : j, static_cast<double>(s)});
					}
		return sp::Matrix::assemble(c.count(k + !dual), c.count(k + dual), t);
	}
} // namespace almond::math::discrete
