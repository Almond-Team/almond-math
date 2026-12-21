#pragma once
#include <functional>

#include "almond/math/calculus/samples.hpp"
#include "almond/math/fields/section.hpp"

namespace almond::math::fields
{
	template <class Field>
	concept FieldLike = requires(const Field& f, const typename Field::Input& x) {
		typename Field::Value;
		{
			f.evaluate(x)
		} -> std::same_as<std::expected<typename Field::Value, NumericError>>;
	};
	template <class C, class F>
	struct Analytic
	{
		using Input = typename C::Arguments;
		using Value = std::remove_cvref_t<std::invoke_result_t<const F&, typename Input::Parameters>>;
		const C* chart;
		F formula;
		Analytic(const C& c, F f) : chart(&c), formula(std::move(f)) {}
		Analytic(const C&&, F) = delete;
		auto evaluate(const Input& p) const -> std::expected<Value, NumericError>
		{
			if (!chart->contains(p.components()))
				return std::unexpected(NumericError::out_of_range);
			return std::invoke(formula, p.components());
		}
		auto section(const Input& p) const -> std::expected<Section<C, Value>, NumericError>
		{
			auto y = evaluate(p);
			if (!y)
				return std::unexpected(y.error());
			return Section<C, Value>{Anchor{*chart, p}, std::move(*y)};
		}
	};
	enum class Site
	{
		grid,
		vertex,
		edge,
		face,
		corner,
		cell
	};
	template <Site S>
	struct SampleId
	{
		std::size_t index;
	};
	template <Site S, class T>
	struct Sampled
	{
		using Input = SampleId<S>;
		using Value = T;
		StridedSpan<const T> samples;
		auto evaluate(Input id) const -> std::expected<T, NumericError>
		{
			if (id.index >= samples.size())
				return std::unexpected(NumericError::out_of_range);
			return samples[id.index];
		}
		template <std::size_t N, std::floating_point W>
		requires requires(T v, W w) {
			{
				v * w + v
			} -> std::convertible_to<T>;
		}
		auto interpolate(const std::array<Input, N>& ids, const std::array<W, N>& weights) const
			-> std::expected<T, NumericError>
		{
			W total{};
			T value{};
			for (std::size_t i = 0; i < N; ++i)
			{
				auto y = evaluate(ids[i]);
				if (!y)
					return std::unexpected(y.error());
				total += weights[i];
				value = value + *y * weights[i];
			}
			if (!std::isfinite(total) || std::abs(total - 1) > 64 * std::numeric_limits<W>::epsilon())
				return std::unexpected(NumericError::invalid_argument);
			return value;
		}
		auto difference(Input id, T spacing, calculus::Boundary b, calculus::Stencil s) const
		requires(S == Site::grid && std::floating_point<T>)
		{
			return calculus::sample_difference(samples, {id.index}, 0, spacing, b, s);
		}
	};
} // namespace almond::math::fields
