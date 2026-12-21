#pragma once
#include "almond/math/geometry/simplex.hpp"

namespace almond::math::geometry
{
	template <std::size_t K, class T = double, class Frame = void, std::size_t N = 3>
	requires(K >= 1 && K <= 3 && N >= K)
	struct P1
	{
		using Cell = Simplex<K, T, Frame, N>;
		using Samples = typename Cell::Weights;
		using Vector = linalg::Vec<T, N, Frame>;
		using Matrix = std::array<Samples, K + 1>;
		T measure{};
		std::array<Vector, K + 1> gradients{};
		Matrix mass{}, stiffness{};
		Samples lumped{};
		static auto prepare(const Cell& cell) -> std::expected<P1, NumericError>
		{
			auto d = cell.differentials();
			if (!d)
				return std::unexpected(d.error());
			P1 p;
			p.measure = cell.measure();
			for (std::size_t i = 0; i <= K; ++i)
			{
				p.gradients[i].coefficients() = (*d)[i].coefficients();
				p.lumped[i] = p.measure / T(K + 1);
				for (std::size_t j = 0; j <= i; ++j)
				{
					p.mass[i][j] = p.mass[j][i] = p.lumped[i] * (i == j ? 2 : 1) / T(K + 2);
					p.stiffness[i][j] = p.stiffness[j][i] = p.measure * linalg::dot(p.gradients[i], p.gradients[j]);
					if (!std::isfinite(p.stiffness[i][j]))
						return std::unexpected(NumericError::out_of_range);
				}
			}
			return p;
		}
		template <class Value>
		static auto interpolate(const std::array<Value, K + 1>& values, const Samples& weights)
		{
			auto y = values[0] * weights[0];
			for (std::size_t i = 1; i <= K; ++i)
				y = y + values[i] * weights[i];
			return y;
		}
		auto gradient(const Samples& values) const
		{
			return interpolate(gradients, values);
		}
		auto energy(const Samples& values) const
		{
			auto g = gradient(values);
			return measure * linalg::dot(g, g);
		}
	};
} // namespace almond::math::geometry
