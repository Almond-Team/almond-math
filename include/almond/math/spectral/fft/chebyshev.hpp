#pragma once
#include "almond/math/polynomial/chebyshev_fit.hpp"
#include "almond/math/spectral/fft/dct.hpp"
namespace almond::math::polynomial
{
	/// Sample order is from the upper endpoint towards the lower endpoint, including for the roots.
	struct DctCoefficients
	{
		std::pmr::memory_resource& memory = *std::pmr::get_default_resource();
		template <spectral::Precision T>
		auto operator()(Nodes nodes, std::span<const T> values, std::span<const T> angles, std::span<T> out) const
			-> std::expected<void, NumericError>
		{
			const auto n = values.size();
			if (!n || n != out.size() || angles.size() != n)
				return std::unexpected(NumericError::invalid_argument);
			if (n == 1)
			{
				if (!std::isfinite(values[0]))
					return std::unexpected(NumericError::non_finite);
				out[0] = values[0];
				return {};
			}
			const bool endpoints = nodes == Nodes::lobatto;
			auto plan = spectral::CosinePlan<T>::make(
				n, endpoints ? spectral::Cosine::type_i : spectral::Cosine::type_ii, memory);
			if (!plan)
				return std::unexpected(plan.error());
			try
			{
				std::pmr::vector<numbers::Complex<T>> workspace(plan->scratch_size(), &memory);
				if (auto ok = plan->execute(values, out, workspace); !ok)
					return ok;
			}
			catch (const std::bad_alloc&)
			{
				return std::unexpected(NumericError::unavailable);
			}
			for (auto& x : out)
				x /= T(endpoints ? n - 1 : n);
			out.front() /= 2;
			if (endpoints)
				out.back() /= 2;
			return {};
		}
	};
} // namespace almond::math::polynomial
