#pragma once

#include <span>

#include "almond/math/probability/gaussian.hpp"

namespace almond::math::fields
{
	template <CoordinateSpace V, typename T = double>
	struct GaussianTerm
	{
		probability::GaussianKernel<V, T> kernel;
		T peak{1};
	};

	template <CoordinateSpace V, typename T = double>
	struct GaussianSample
	{
		T value{};
		Element<V, T> gradient{};
		linalg::LinearMap<V, V, T> hessian{};
		[[nodiscard]] auto level(T threshold) const -> std::expected<T, NumericError>
		{
			if (!std::isfinite(threshold))
				return std::unexpected(NumericError::non_finite);
			const T residual = value - threshold;
			if (!std::isfinite(residual))
				return std::unexpected(NumericError::out_of_range);
			return residual;
		}
	};

	/// Borrowed unit-peak kernels. The owner chooses and maintains the neighbourhood.
	template <CoordinateSpace V, typename T = double>
	struct GaussianField
	{
		using Input = Element<V, T>;
		using Value = GaussianSample<V, T>;
		static constexpr auto n = space_traits<V>::dimension;
		using Neighbours = std::optional<std::span<const std::size_t>>;
		std::span<const GaussianTerm<V, T>> terms;

		/// An omitted subset visits every term. An explicitly empty subset gives the zero field.
		[[nodiscard]] auto evaluate(const Input& point, Neighbours subset = {}) const
			-> std::expected<Value, NumericError>
		{
			if (!linalg::factorization::finite(point))
				return std::unexpected(NumericError::non_finite);
			Value result{};
			const std::size_t count = subset ? subset->size() : terms.size();
			for (std::size_t i = 0; i < count; ++i)
			{
				const auto index = subset ? (*subset)[i] : i;
				if (index >= terms.size())
					return std::unexpected(NumericError::out_of_range);
				const auto& term = terms[index];
				if (!std::isfinite(term.peak))
					return std::unexpected(NumericError::non_finite);
				if (term.kernel.rank() != n)
					return std::unexpected(NumericError::singular);
				if (term.peak == 0)
					continue;
				const auto y = term.kernel.evaluate(point);
				if (!y)
					return std::unexpected(y.error());
				result.value += term.peak * y->value;
				result.gradient = result.gradient + scale(y->gradient, term.peak);
				result.hessian = result.hessian + scale(y->hessian, term.peak);
			}
			if (!std::isfinite(result.value) || !linalg::factorization::finite(result.gradient) ||
			    !linalg::factorization::finite(result.hessian))
				return std::unexpected(NumericError::out_of_range);
			return result;
		}

		/// Axis zero varies fastest. The visitor owns storage and receives an independent status per sample.
		template <typename Visitor>
		[[nodiscard]] auto sample_grid(const Input& origin, const linalg::LinearMap<V, V, T>& steps,
		                               const std::array<std::size_t, n>& extents, Visitor&& visit,
		                               Neighbours subset = {}) const -> std::expected<std::size_t, NumericError>
		{
			if (!linalg::factorization::finite(origin) || !linalg::factorization::finite(steps))
				return std::unexpected(NumericError::non_finite);
			if (std::ranges::find(extents, 0u) != extents.end())
				return std::size_t{};
			std::size_t count = 1;
			for (auto size : extents)
			{
				if (count > std::numeric_limits<std::size_t>::max() / size)
					return std::unexpected(NumericError::out_of_range);
				count *= size;
			}
			for (std::size_t i = 0; i < count; i++)
			{
				auto offset = i;
				Input index{};
				for (std::size_t j = 0; j < n; ++j)
				{
					detail::coordinate(index, j) = static_cast<T>(offset % extents[j]);
					offset /= extents[j];
				}
				const auto x = origin + linalg::apply(steps, index);
				visit(i, x, evaluate(x, subset));
			}
			return count;
		}
	};
} // namespace almond::math::fields
