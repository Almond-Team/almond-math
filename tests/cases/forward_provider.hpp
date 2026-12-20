#pragma once
#include <autodiff/forward/dual.hpp>
#include <autodiff/forward/real.hpp>

#include "loss_provider.hpp"

namespace almond::math::tests::providers
{
	/// Same seven one-lane passes per observation as almond's forward<1>.
	template <typename X>
	auto camera_forward(const examples::camera_loss::Inputs& x) -> examples::camera_loss::Result
	{
		namespace loss = examples::camera_loss;
		loss::Result result;
		for (std::size_t i = 0; i < loss::count; ++i)
		{
			for (std::size_t j = 0; j < 7; ++j)
			{
				std::array<X, 3> p{X{x[3 * i]}, X{x[3 * i + 1]}, X{x[3 * i + 2]}};
				std::array<X, 4> shared{X{x[loss::k]}, X{x[loss::k + 1]}, X{x[loss::k + 2]}, X{x[loss::k + 3]}};
				seed<1>(j < 3 ? p[j] : shared[j - 3], 1.);
				X term = loss::local(p, shared, i);
				if (j == 0)
					result.value += derivative<0>(term);
				result.gradient[j < 3 ? 3 * i + j : loss::k + j - 3] += derivative<1>(term);
			}
		}
		return result;
	}
} // namespace almond::math::tests::providers
