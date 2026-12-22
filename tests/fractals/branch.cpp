#include "almond/math/fractals/ifs.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		using namespace fractals;
		template <size_t N>
		auto triangle() -> bool
		{
			using Map = AffineMap<double, N>;
			std::array<Map, 3> maps{};
			for (size_t j = 0; j < 3; ++j)
			{
				for (size_t k = 0; k < N; ++k)
					maps[j].linear(k, k) = .5;
				linalg::Vec<double, N> translation{};
				if (j)
					translation[j - 1] = .5;
				maps[j].translation = geometry::Displacement<double, void, N>{translation};
			}
			const auto weights = MapWeights::make(std::array{1., 1., 1.}).value();
			auto view = std::span<const Map>{maps};
			size_t count = 1;
			for (unsigned depth = 0; depth <= 5; ++depth)
			{
				auto layer = branch(view, weights, {}, depth, count);
				if (!layer || layer->size() != count || branch(view, weights, {}, depth, count - 1))
					return false;
				double sum = 0;
				for (auto& b : *layer)
				{
					auto x = b.point.coordinates();
					if (x[0] < 0 || x[1] < 0 || x[0] + x[1] > 1 || std::abs(b.mass - 1. / count) > 1e-14)
						return false;
					if (depth &&
					    (!b.previous || (*b.previous == 1) != (x[0] >= .5) || (*b.previous == 2) != (x[1] >= .5)))
						return false;
					sum += b.mass;
				}
				if (std::abs(sum - 1) > 1e-13)
					return false;
				count *= 3;
			}
			return true;
		}
	} // namespace
	auto fractal_branch() -> bool
	{
		return triangle<2>() && triangle<3>() && triangle<8>();
	}
} // namespace almond::math::tests
