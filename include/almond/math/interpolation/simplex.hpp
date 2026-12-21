#pragma once
#include "almond/math/fields/field.hpp"
#include "almond/math/geometry/p1.hpp"
#include "almond/math/interpolation/nodes.hpp"

namespace almond::math::interpolation
{
	/// A query on caller-provided cells. Reuse only with the same positions and connectivity.
	template <std::size_t K, detail::SupportedCoefficient T, class F = void, std::size_t N = 3>
	class SimplexWeights
	{
		using Basis = geometry::P1<K, T, F, N>;
		using Cell = typename Basis::Cell;
		struct Hit
		{
			std::size_t cell;
			Index<K + 1> ids;
			typename Cell::Weights weights;
			Basis basis;
		};
		std::vector<Hit> hits_;
		SimplexWeights() = default;

	public:
		using Point = typename Cell::Position;
		struct Sample
		{
			T value;
			typename Basis::Vector gradient;
		};
		[[nodiscard]] static auto prepare(std::span<const Point> vertices, std::span<const Index<K + 1>> cells, Point p)
			-> Result<SimplexWeights>
		{
			SimplexWeights result;
			for (std::size_t f = 0; f < cells.size(); ++f)
			{
				typename Cell::Vertices positions;
				for (std::size_t j = 0; j <= K; ++j)
				{
					if (cells[f][j] >= vertices.size())
						return std::unexpected(NumericError::out_of_range);
					positions[j] = vertices[cells[f][j]];
				}
				auto simplex = Cell::make(positions);
				if (!simplex)
					return std::unexpected(simplex.error());
				auto projection = simplex->project(p);
				if (!projection)
					return std::unexpected(projection.error());
				if (!projection->contained)
					continue;
				auto basis = Basis::prepare(*simplex);
				if (!basis)
					return std::unexpected(basis.error());
				result.hits_.push_back({f, cells[f], projection->barycentric, *basis});
			}
			if (result.hits_.empty())
				return std::unexpected(NumericError::out_of_range);
			return result;
		}
		template <fields::Site S>
		requires(S == fields::Site::vertex || S == fields::Site::corner)
		[[nodiscard]] auto apply(fields::Sampled<S, T> field, std::optional<std::size_t> cell = {}) const
			-> Result<Sample>
		{
			std::optional<Sample> result;
			for (const auto& hit : hits_)
			{
				if (cell && *cell != hit.cell)
					continue;
				typename Cell::Weights values{};
				for (std::size_t j = 0; j <= K; ++j)
				{
					auto v = field.evaluate({S == fields::Site::vertex ? hit.ids[j] : hit.cell * (K + 1) + j});
					if (!v)
						return std::unexpected(v.error());
					if (!std::isfinite(*v))
						return std::unexpected(NumericError::non_finite);
					values[j] = *v;
				}
				const Sample candidate{Basis::interpolate(values, hit.weights), hit.basis.gradient(values)};
				if (!std::isfinite(candidate.value) || !detail::finite(candidate.gradient))
					return std::unexpected(NumericError::out_of_range);
				if (result)
				{
					auto differs = [](T a, T b)
					{
						return std::abs(a - b) >
						       128 * std::numeric_limits<T>::epsilon() * std::max({T{1}, std::abs(a), std::abs(b)});
					};
					if (differs(candidate.value, result->value))
						return std::unexpected(NumericError::wrong_component);
					for (std::size_t k = 0; k < N; ++k)
						if (differs(candidate.gradient[k], result->gradient[k]))
							return std::unexpected(NumericError::wrong_component);
				}
				result = candidate;
			}
			if (!result)
				return std::unexpected(NumericError::out_of_range);
			return *result;
		}
	};
} // namespace almond::math::interpolation
