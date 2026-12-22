#pragma once

#include "almond/math/fractals/variations.hpp"

namespace almond::math::fractals::flame
{
	template <class T, size_t N>
	struct Particle
	{
		geometry::Point<T, void, N> position{};
		T color{}, opacity = 1;
	};
	template <class T, size_t N>
	struct Map
	{
		using Affine = AffineMap<T, N>;
		Affine before{linalg::identity<VectorSpace<N>, T>(), {}};
		std::vector<Variation<T>> variations{{Kind::linear}};
		Affine after{linalg::identity<VectorSpace<N>, T>(), {}};
		T color{}, speed = T{.5}, opacity = 1;
		[[nodiscard]] auto valid() const -> bool
		{
			if (variations.empty() ||
			    !(color >= 0 && color <= 1 && speed >= 0 && speed <= 1 && opacity >= 0 && opacity <= 1))
				return false;
			for (const auto& v : variations)
				if (!v.valid(N))
					return false;
			for (auto m : {&before, &after})
			{
				if (!detail::finite(m->translation.coordinates()))
					return false;
				for (size_t i = 0; i < N; ++i)
					for (size_t j = 0; j < N; ++j)
						if (!std::isfinite(m->linear(i, j)))
							return false;
			}
			return true;
		}
		template <class Draw>
		[[nodiscard]] auto apply(Particle<T, N> sample, const Draw& draw) const
			-> std::expected<Particle<T, N>, NumericError>
		{
			if (!valid() || !(sample.color >= 0 && sample.color <= 1))
				return std::unexpected(NumericError::invalid_argument);
			const auto arg = geometry::transform_point(before, sample.position).coordinates();
			linalg::Vec<T, N> sum{};
			for (size_t j = 0; j < variations.size(); ++j)
			{
				auto& v = variations[j];
				if (v.weight == 0)
					continue;
				auto result = vary(v, arg, draw(j, traits(v.kind).draws));
				if (!result)
					return std::unexpected(result.error());
				sum = sum + *result;
			}
			sample.position = geometry::transform_point(after, geometry::Point<T, void, N>{sum});
			if (!detail::finite(sample.position.coordinates()))
				return std::unexpected(NumericError::out_of_range);
			sample.color = std::lerp(sample.color, color, speed);
			sample.opacity = opacity;
			return sample;
		}
	};
} // namespace almond::math::fractals::flame
