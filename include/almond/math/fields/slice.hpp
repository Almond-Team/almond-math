#pragma once

#include <functional>
#include <optional>

#include "almond/math/geometry/rectangular_frame.hpp"
#include "almond/math/interpolation/grid.hpp"

namespace almond::math::fields
{
	template <class T, std::size_t N, class F = void>
	struct GridField
	{
		std::array<interpolation::Axis<T>, N> axes;
		TensorView<const T, N> values;
		[[nodiscard]] auto operator()(geometry::Point<T, F, N> x) const
			-> std::expected<interpolation::GridSample<T, N>, NumericError>
		{
			std::array<T, N> argument{};
			for (std::size_t i = 0; i < N; ++i)
				argument[i] = x.coordinates()[i];
			auto weights = interpolation::GridWeights<T, N>::prepare(axes, argument);
			if (!weights)
				return std::unexpected(weights.error());
			return weights->apply(values);
		}
	};

	template <class T, std::size_t K>
	struct SliceSample
	{
		std::size_t id;
		std::expected<interpolation::GridSample<T, K>, NumericError> sample;
	};

	/// Pull back the derivative by the embedding, keeping the original basis scaling.
	template <class T, std::size_t N, std::size_t K, class A, class B, class Field>
	[[nodiscard]] auto slice(const geometry::RectangularFrame<T, N, K, A, B>& frame, const Field& field, std::size_t id,
	                         geometry::Point<T, B, K> x) -> SliceSample<T, K>
	{
		auto point = frame.embed(x);
		if (!point)
			return {id, std::unexpected(point.error())};
		const auto value = std::invoke(field, *point);
		if (!value)
			return {id, std::unexpected(value.error())};
		interpolation::GridSample<T, K> sample{};
		sample.value = value->value;
		if (!std::isfinite(sample.value))
			return {id, std::unexpected(NumericError::non_finite)};
		for (std::size_t j = 0; j < K; ++j)
		{
			for (std::size_t i = 0; i < N; ++i)
				sample.gradient[j] += frame.embedding()(i, j) * value->gradient[i];
			if (!std::isfinite(sample.gradient[j]))
				return {id, std::unexpected(NumericError::non_finite)};
		}
		return {id, sample};
	}

	enum class InvalidSamples
	{
		reject,
		skip
	};

	template <class T, std::size_t N, class F = void>
	struct LayerNode
	{
		geometry::Displacement<T, F, N> offset;
		T weight;
	};

	template <class T>
	struct Summary
	{
		T mass{}, integral{};
		std::size_t accepted{}, invalid{};
		std::optional<T> maximum, mean, occupancy;
	};

	/// Offsets are quadrature nodes along the chosen hidden axes. The caller supplies the physical measure.
	template <class T, class F, std::size_t N, class Field, class Predicate>
	[[nodiscard]] auto layer(geometry::Point<T, F, N> center,
	                         std::type_identity_t<std::span<const LayerNode<T, N, F>>> nodes, const Field& field,
	                         const Predicate& inside, InvalidSamples policy = InvalidSamples::reject)
		-> std::expected<Summary<T>, NumericError>
	{
		if (!almond::math::detail::finite(center.coordinates()))
			return std::unexpected(NumericError::non_finite);
		Summary<T> result;
		T occupied{};
		for (const auto& node : nodes)
		{
			if (node.weight < 0 || !std::isfinite(node.weight))
				return std::unexpected(NumericError::invalid_argument);
			const auto point = center + node.offset;
			const std::expected<T, NumericError> sample =
				almond::math::detail::finite(point.coordinates()) ?
					std::expected<T, NumericError>{std::invoke(field, point)} :
					std::unexpected(NumericError::non_finite);
			if (!sample || !std::isfinite(*sample))
			{
				if (policy == InvalidSamples::reject)
					return std::unexpected(sample ? NumericError::non_finite : sample.error());
				++result.invalid;
				continue;
			}
			++result.accepted;
			if (!result.maximum || *sample > *result.maximum)
				result.maximum = *sample;
			result.mass += node.weight;
			result.integral += node.weight * *sample;
			if (std::invoke(inside, *sample))
				occupied += node.weight;
			if (!std::isfinite(result.mass) || !std::isfinite(result.integral))
				return std::unexpected(NumericError::out_of_range);
		}
		if (result.mass > 0)
		{
			result.mean = result.integral / result.mass;
			result.occupancy = occupied / result.mass;
			if (!std::isfinite(*result.mean))
				return std::unexpected(NumericError::out_of_range);
		}
		return result;
	}
} // namespace almond::math::fields
