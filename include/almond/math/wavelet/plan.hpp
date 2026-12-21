#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <numbers>
#include <span>
#include <vector>

#include "almond/math/core/numeric_error.hpp"
namespace almond::math::wavelet
{
	enum class Filter
	{
		haar,
		cdf53,
		cdf97
	};
	enum class Boundary
	{
		symmetric,
		periodic
	};
	enum class Threshold
	{
		hard,
		soft
	};
	enum class Traversal
	{
		lines,
		tiles
	};
	using Extent = std::array<std::size_t, 3>;
	struct Level
	{
		Extent input, low;
	};
	template <class T>
	concept Sample = std::same_as<T, std::int32_t> || std::same_as<T, float> || std::same_as<T, double>;
	namespace detail
	{
		constexpr auto floor_div(std::int64_t n, std::int64_t d) noexcept -> std::int64_t
		{
			return n / d - (n % d < 0);
		}
		template <Sample T>
		auto lift(std::span<T> strip, std::size_t n, std::size_t lanes, Filter filter, Boundary boundary,
		          bool inverse) noexcept -> bool
		{
			const auto m = n / 2, low = n - m;
			auto a = strip.first(low * lanes);
			auto d = strip.subspan(low * lanes, m * lanes);
			const bool wrap = boundary == Boundary::periodic;
			if constexpr (std::floating_point<T>)
			{
				if (filter == Filter::haar)
				{
					for (std::size_t j = 0; j < d.size(); ++j)
					{
						auto v = a[j], w = d[j];
						a[j] = (v + w) * (std::numbers::sqrt2_v<T> / 2);
						d[j] = (v - w) * (std::numbers::sqrt2_v<T> / 2);
					}
					return true;
				}
			}
			// Indices below address the even and odd bands separately. Their lengths
			// differ for an odd input. Only one sample beyond either end is needed.
			auto stage = [&](bool predict, double weight)
			{
				auto dst = predict ? d : a;
				auto src = predict ? a : d;
				const auto count = src.size() / lanes;
				for (std::size_t j = 0; j < dst.size() / lanes; ++j)
				{
					const auto left = predict ? j : j ? j - 1 : wrap ? count - 1 : 0;
					const auto right = j + std::size_t(predict);
					const auto r = right < count ? right : wrap ? 0 : count - 1;
					for (std::size_t k = 0; k < lanes; ++k)
					{
						auto& out = dst[j * lanes + k];
						const auto u = src[left * lanes + k], v = src[r * lanes + k];
						if constexpr (std::integral<T>)
						{
							const auto sum = std::int64_t(u) + v;
							const auto change = predict ? -floor_div(sum, 2) : floor_div(sum + 2, 4);
							const auto result = out + (inverse ? -change : change);
							if (result < std::numeric_limits<T>::min() || result > std::numeric_limits<T>::max())
								return false;
							out = static_cast<T>(result);
						}
						else
							out += T(inverse ? -weight : weight) * (u + v);
					}
				}
				return true;
			};
			if (filter == Filter::cdf53)
				return inverse ? stage(false, .25) && stage(true, -.5) : stage(true, -.5) && stage(false, .25);
			if constexpr (std::floating_point<T>)
			{
				constexpr double alpha = -1.586134342059924, beta = -.052980118572961, gamma = .882911075530934,
								 delta = .443506852043971;
				const T scale = T(1.1496043988602418);
				if (inverse)
				{
					for (auto& x : a)
						x /= scale;
					for (auto& x : d)
						x *= scale;
					return stage(false, delta) && stage(true, gamma) && stage(false, beta) && stage(true, alpha);
				}
				stage(true, alpha);
				stage(false, beta);
				stage(true, gamma);
				stage(false, delta);
				for (auto& x : a)
					x *= scale;
				for (auto& x : d)
					x /= scale;
				return true;
			}
			return false;
		}
	} // namespace detail
	class Plan
	{
		Extent shape_{}, stride_{};
		std::vector<Level> levels_;
		std::size_t size_{}, longest_{};
		Filter filter_;
		Boundary boundary_;
		Plan() = default;

	public:
		static auto make(Extent extent, unsigned depth, Filter filter, Boundary boundary = Boundary::symmetric,
		                 unsigned axes = 1) -> std::expected<Plan, NumericError>
		{
			if (axes == 0 || axes > 7 || filter > Filter::cdf97 || boundary > Boundary::periodic)
				return std::unexpected(NumericError::invalid_argument);
			Plan p;
			p.filter_ = filter;
			p.boundary_ = boundary;
			p.shape_ = extent;
			p.size_ = 1;
			for (unsigned i = 0; i < 3; i++)
			{
				if (!extent[i] || extent[i] > SIZE_MAX / p.size_)
					return std::unexpected(NumericError::out_of_range);
				p.stride_[i] = p.size_;
				p.size_ *= extent[i];
				if (axes & (1u << i))
					p.longest_ = std::max(p.longest_, extent[i]);
			}
			if (p.longest_ > SIZE_MAX / 8)
				return std::unexpected(NumericError::out_of_range);
			for (unsigned level = 0; level < depth; level++)
			{
				auto next = extent;
				for (unsigned i = 0; i < 3; i++)
					if (axes & (1u << i))
					{
						if (next[i] < 2)
							return std::unexpected(NumericError::invalid_argument);
						next[i] -= next[i] / 2;
					}
				p.levels_.push_back({extent, next});
				extent = next;
			}
			return p;
		}
		auto levels() const& noexcept -> std::span<const Level>
		{
			return levels_;
		}
		auto levels() const&& = delete;
		auto size() const noexcept
		{
			return size_;
		}
		auto scratch(Traversal traversal = Traversal::lines) const noexcept -> std::size_t
		{
			return levels_.empty() ? 0 : longest_ * (traversal == Traversal::lines ? 1 : 8);
		}
		template <Sample T>
		auto transform(std::span<T> data, std::span<T> work, bool inverse = false,
		               Traversal traversal = Traversal::lines) const noexcept -> std::expected<void, NumericError>
		{
			if (data.size() != size_ || work.size() < scratch(traversal) || traversal > Traversal::tiles ||
			    (std::integral<T> && filter_ != Filter::cdf53))
				return std::unexpected(NumericError::invalid_argument);
			if (levels_.empty())
				return {};
			if (std::less<>{}(data.data(), work.data() + work.size()) &&
			    std::less<>{}(work.data(), data.data() + data.size()))
				return std::unexpected(NumericError::invalid_argument);
			if constexpr (std::floating_point<T>)
				for (auto x : data)
					if (!std::isfinite(x))
						return std::unexpected(NumericError::non_finite);
			for (std::size_t level = 0; level < levels_.size(); level++)
			{
				const auto& l = levels_[inverse ? levels_.size() - level - 1 : level];
				for (unsigned a = 0; a < 3; ++a)
				{
					const unsigned axis = inverse ? 2 - a : a;
					const auto n = l.input[axis], low = l.low[axis];
					if (n == low)
						continue;
					const unsigned b = axis == 0 ? 1 : 0, c = axis == 2 ? 1 : 2;
					const auto lines = l.input[b] * l.input[c];
					const std::size_t width = traversal == Traversal::lines ? 1 : 8;
					for (std::size_t start = 0; start < lines;)
					{
						const auto lanes = std::min(lines - start, width);
						std::array<std::size_t, 8> offsets{};
						for (std::size_t k = 0; k < lanes; ++k)
							offsets[k] =
								((start + k) % l.input[b]) * stride_[b] + ((start + k) / l.input[b]) * stride_[c];
						auto index = [&](std::size_t i)
						{
							return (i % 2 ? low : 0) + i / 2;
						};
						for (std::size_t i = 0; i < n; ++i)
							for (std::size_t k = 0; k < lanes; ++k)
								work[(inverse ? i : index(i)) * lanes + k] = data[offsets[k] + i * stride_[axis]];
						if (!detail::lift(work, n, lanes, filter_, boundary_, inverse))
							return std::unexpected(NumericError::out_of_range);
						for (std::size_t i = 0; i < n; ++i)
							for (std::size_t k = 0; k < lanes; ++k)
							{
								const auto value = work[(inverse ? index(i) : i) * lanes + k];
								if constexpr (std::floating_point<T>)
									if (!std::isfinite(value))
										return std::unexpected(NumericError::out_of_range);
								data[offsets[k] + i * stride_[axis]] = value;
							}
						start += lanes;
					}
				}
			}
			return {};
		}
		template <std::floating_point T>
		auto threshold(std::span<T> data, T cutoff, Threshold mode) const noexcept
			-> std::expected<std::size_t, NumericError>
		{
			if (data.size() != size_ || !(cutoff >= 0) || !std::isfinite(cutoff) || mode > Threshold::soft)
				return std::unexpected(NumericError::invalid_argument);
			const auto low = levels_.empty() ? shape_ : levels_.back().low;
			std::size_t kept = 0;
			for (std::size_t i = 0; i < size_; i++)
			{
				if (!std::isfinite(data[i]))
					return std::unexpected(NumericError::non_finite);
				if (i % shape_[0] < low[0] && i / stride_[1] % shape_[1] < low[1] && i / stride_[2] < low[2])
					continue;
				auto& v = data[i];
				if (std::abs(v) <= cutoff)
					v = T(0);
				else if (mode == Threshold::soft)
					v = std::copysign(std::abs(v) - cutoff, v);
				kept += v != 0;
			}
			return kept;
		}
	};
	template <std::floating_point T>
	auto rmse(std::span<const T> original, std::span<const T> restored) -> std::expected<double, NumericError>
	{
		if (original.size() != restored.size() || original.empty())
			return std::unexpected(NumericError::invalid_argument);
		double norm = 0;
		for (std::size_t i = 0; i < original.size(); ++i)
			norm = std::hypot(norm, double(original[i]) - double(restored[i]));
		if (!std::isfinite(norm))
			return std::unexpected(NumericError::non_finite);
		return norm / double(std::sqrt(double(original.size())));
	}
} // namespace almond::math::wavelet
