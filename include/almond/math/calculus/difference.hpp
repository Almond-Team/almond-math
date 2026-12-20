#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <expected>
#include <functional>
#include <span>
#include <type_traits>
#include <utility>

#include "almond/math/core/element.hpp"

namespace almond::math::calculus
{
	enum class Stencil
	{
		forward,
		backward,
		central,
		five_point,
		second
	};
	enum class DifferenceError
	{
		invalid_step,
		non_finite,
		collapsed,
		domain,
		insufficient_samples,
		axis
	};
	struct ProbeError
	{
		DifferenceError reason;
		int offset{}, other_offset{};
		auto operator==(const ProbeError&) const -> bool = default;
	};
	struct Unrestricted
	{
		template <typename X>
		constexpr auto operator()(const X&, const X&) const noexcept -> bool
		{
			return true;
		}
	};
	namespace fd
	{
		template <typename V>
		auto entries(const V& x)
		{
			if constexpr (detail::is_element<V>)
				return std::span{x.coefficients().data(), V::shape_type::size};
			else
				return std::span{&x, 1};
		}
		template <typename V>
		auto finite(const V& x) -> bool
		{
			return std::ranges::all_of(entries(x),
			                           [](auto c)
			                           {
										   return std::isfinite(c);
									   });
		}
		template <typename V>
		auto moved(const V& point, const V& sample, const V& v) -> bool
		{
			const auto a = entries(point), b = entries(sample), direction = entries(v);
			for (std::size_t n = 0; n < a.size(); ++n)
				if (direction[n] != 0 && a[n] == b[n])
					return false;
			return true;
		}
		struct Formula
		{
			std::array<int, 4> offsets, weights;
			std::size_t count;
			int denominator;
		};
		constexpr auto formula(Stencil mode) -> Formula
		{
			switch (mode)
			{
				case Stencil::forward:
					return {{1, 0}, {1, -1}, 2, 1};
				case Stencil::backward:
					return {{0, -1}, {1, -1}, 2, 1};
				case Stencil::central:
					return {{1, -1}, {1, -1}, 2, 2};
				case Stencil::five_point:
					return {{1, -1, 2, -2}, {8, -8, -1, 1}, 4, 12};
				case Stencil::second:
					return {{1, 0, -1}, {1, -2, 1}, 3, 1};
			}
			return {};
		}
		template <typename V>
		auto checked(V v) -> std::expected<V, ProbeError>
		{
			if (!finite(v))
				return std::unexpected(ProbeError{DifferenceError::non_finite});
			return v;
		}
	} // namespace fd
	/// The domain predicate must admit the complete segment between point and sample.
	template <typename F, typename X, typename Domain = Unrestricted>
	[[nodiscard]] auto directional_difference(F&& f, const X& point, const X& direction,
	                                          detail::coefficient_type_t<X> h, Stencil mode = Stencil::central,
	                                          Domain domain = {})
		-> std::expected<std::invoke_result_t<F&, const X&>, ProbeError>
	{
		using T = detail::coefficient_type_t<X>;
		using V = std::invoke_result_t<F&, const X&>;
		const auto rule = fd::formula(mode);
		if (!(h > 0) || !std::isfinite(h) || !rule.count)
			return std::unexpected(ProbeError{DifferenceError::invalid_step});
		if (!fd::finite(point) || !fd::finite(direction))
			return std::unexpected(ProbeError{DifferenceError::non_finite});
		V sum{};
		std::array<X, 4> samples{};
		for (std::size_t i = 0; i < rule.count; ++i)
		{
			const auto k = rule.offsets.at(i);
			auto& sample = samples.at(i);
			sample = point + direction * (static_cast<T>(k) * h);
			if (!fd::finite(sample))
				return std::unexpected(ProbeError{DifferenceError::non_finite, k});
			if (k && !fd::moved(point, sample, direction))
				return std::unexpected(ProbeError{DifferenceError::collapsed, k});
			for (std::size_t j = 0; j < i; ++j)
				if (!fd::moved(samples.at(j), sample, direction))
					return std::unexpected(ProbeError{DifferenceError::collapsed, k});
			if (!domain(point, sample))
				return std::unexpected(ProbeError{DifferenceError::domain, k});
		}
		for (std::size_t i = 0; i < rule.count; ++i)
		{
			const auto value = std::invoke(f, std::as_const(samples.at(i)));
			if (!fd::finite(value))
				return std::unexpected(ProbeError{DifferenceError::non_finite, rule.offsets.at(i)});
			sum = sum + value * static_cast<T>(rule.weights.at(i));
		}
		auto derivative = (sum / static_cast<T>(rule.denominator)) / h;
		if (mode == Stencil::second)
			derivative = derivative / h;
		return fd::checked(derivative);
	}

	template <typename F, std::floating_point T, typename Domain = Unrestricted>
	[[nodiscard]] auto difference(F&& f, T x, T h, Stencil mode = Stencil::central, Domain domain = {})
	{
		return directional_difference(std::forward<F>(f), x, T{1}, h, mode, domain);
	}

	template <typename F, typename X, typename Domain = Unrestricted>
	[[nodiscard]] auto mixed_difference(F&& f, const X& p, const X& u, const X& v, detail::coefficient_type_t<X> h,
	                                    detail::coefficient_type_t<X> k, Domain domain = {})
		-> std::expected<std::invoke_result_t<F&, const X&>, ProbeError>
	{
		using T = detail::coefficient_type_t<X>;
		using V = std::invoke_result_t<F&, const X&>;
		if (!(h > 0 && k > 0) || !std::isfinite(h) || !std::isfinite(k))
			return std::unexpected(ProbeError{DifferenceError::invalid_step});
		if (!fd::finite(p) || !fd::finite(u) || !fd::finite(v))
			return std::unexpected(ProbeError{DifferenceError::non_finite});
		V sum{};
		for (int i : {1, -1})
			for (int j : {1, -1})
			{
				const auto a = p + u * (static_cast<T>(i) * h);
				const auto b = p + v * (static_cast<T>(j) * k);
				const auto x = a + v * (static_cast<T>(j) * k);
				if (!fd::finite(a) || !fd::finite(b) || !fd::finite(x))
					return std::unexpected(ProbeError{DifferenceError::non_finite, i, j});
				if (!fd::moved(a, x, v) || !fd::moved(b, x, u))
					return std::unexpected(ProbeError{DifferenceError::collapsed, i, j});
				if (!domain(p, x))
					return std::unexpected(ProbeError{DifferenceError::domain, i, j});
				const auto y = std::invoke(f, x);
				if (!fd::finite(y))
					return std::unexpected(ProbeError{DifferenceError::non_finite, i, j});
				sum = sum + y * static_cast<T>(i * j);
			}
		return fd::checked(((sum / T{4}) / h) / k);
	}
} // namespace almond::math::calculus
