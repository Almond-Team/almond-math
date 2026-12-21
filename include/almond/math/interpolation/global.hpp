#pragma once
#include "almond/math/interpolation/nodes.hpp"
namespace almond::math::interpolation
{
	enum class GlobalMethod
	{
		lagrange,
		newton
	};
	template <detail::SupportedCoefficient T>
	class GlobalPolynomial
	{
		Samples<T> data_;
		GlobalMethod method_;
		std::vector<T> work_;
		GlobalPolynomial(Samples<T> data, GlobalMethod method)
			: data_(std::move(data)), method_(method), work_(data_.knots().size())
		{}

	public:
		[[nodiscard]] static auto prepare(Samples<T> data, GlobalMethod method) -> Result<GlobalPolynomial>
		{
			GlobalPolynomial p{std::move(data), method};
			const auto x = p.data_.knots(), y = p.data_.values();
			auto& w = p.work_;
			if (method == GlobalMethod::lagrange)
			{
				// Normalize logarithms before exponentiation. The signs alternate on a sorted grid.
				for (std::size_t i = 0; i < x.size(); ++i)
					for (std::size_t j = 0; j < x.size(); ++j)
						if (i != j)
							w[i] -= std::log(std::abs(x[i] - x[j]));
				const T largest = *std::max_element(w.begin(), w.end());
				for (std::size_t i = 0; i < x.size(); ++i)
				{
					w[i] = (i % 2 ? -1 : 1) * std::exp(w[i] - largest);
					if (!w[i])
						return std::unexpected(NumericError::out_of_range);
				}
			}
			else
			{
				std::copy(y.begin(), y.end(), w.begin());
				for (std::size_t j = 1; j < x.size(); ++j)
					for (auto end = x.size(); end > j; --end)
					{
						const auto k = end - 1;
						w[k] = (w[k] - w[k - 1]) / (x[k] - x[k - j]);
					}
			}
			for (T c : w)
				if (!std::isfinite(c))
					return std::unexpected(NumericError::out_of_range);
			return p;
		}
		[[nodiscard]] auto evaluate(T u, Boundary policy = Boundary::reject) const -> Result<T>
		{
			const auto s = data_.locate(u, policy);
			if (!s)
				return std::unexpected(s.error());
			const auto x = data_.knots(), y = data_.values();
			if (s->t == 0)
				return y[s->index];
			if (s->t == 1)
				return y[s->index + 1];
			if (policy != Boundary::extrapolate && (u < x.front() || u > x.back()))
				u = std::lerp(x[s->index], x[s->index + 1], s->t);
			T result{};
			if (method_ == GlobalMethod::lagrange)
			{
				T sum{};
				const auto scale = std::min(std::abs(u - x[s->index]), std::abs(u - x[s->index + 1]));
				for (std::size_t i = 0; i < x.size(); ++i)
				{
					T w = work_[i] * (scale / (u - x[i]));
					sum += w;
					result += w * y[i];
				}
				if (sum == 0)
					return std::unexpected(NumericError::ill_conditioned);
				result /= sum;
			}
			else
			{
				result = work_.back();
				for (auto k = x.size() - 1; k > 0; --k)
					result = result * (u - x[k - 1]) + work_[k - 1];
			}
			if (!std::isfinite(result))
				return std::unexpected(NumericError::out_of_range);
			return result;
		}
	};
} // namespace almond::math::interpolation
