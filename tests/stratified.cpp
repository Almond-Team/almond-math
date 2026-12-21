#include "almond/math/sampling/stratified.hpp"

namespace almond::math::tests
{
	auto latin_designs() -> bool
	{
		using namespace sampling;
		if (stratified({}, 0, 0, 0) || stratified({}, 5, 5, 0) || latin_column({}, 0, 0) ||
		    latin_column({}, 2, 0, 0) != std::unexpected(DrawError::exhausted))
			return false;
		constexpr Word count = 4096;
		constexpr unsigned repeats = 16;
		double xy = 0, x2 = 0;
		for (auto seed : {123456789u, 0u, ~0u})
		{
			xy = x2 = 0;
			for (Word r = 0; r < repeats; ++r)
			{
				Stream key{seed, r};
				auto x = latin_column(key, count, 0);
				auto y = latin_column(key, count, 1);
				if (!x || !y || x == y || x != latin_column(key, count, 0))
					return false;
				for (auto& axis : {&*x, &*y})
				{
					std::array<bool, count> occupied{};
					for (const auto& item : *axis)
					{
						if (item.index >= count || occupied[item.index] || !(item.value >= 0 && item.value < 1) ||
						    static_cast<Word>(item.value * count) != item.index)
							return false;
						occupied[item.index] = true;
					}
				}
				for (Word i = 0; i < count; ++i)
				{
					if ((*x)[i] != stratified(key, count, (*x)[i].index, 0))
						return false;
					xy += (*x)[i].value * (*y)[i].value;
					x2 += (*x)[i].value * (*x)[i].value;
				}
				const auto edge = stratified(key, ~0u, ~0u - 1, 2);
				if (!edge || edge->value >= 1 || static_cast<Word>(edge->value * ~0u) != edge->index)
					return false;
			}
			// Latin pairing has variance approximately 1/(144*N) for mean(X*Y).
			constexpr double samples = double(repeats) * count;
			if (std::abs(xy / samples - .25) > 6 / (12 * std::sqrt(samples)) ||
			    std::abs(x2 / samples - 1. / 3) > 2. / count)
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
