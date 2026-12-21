#pragma once

#include <array>
#include <span>

#include "almond/math/numbers/expansion/transforms.hpp"

namespace almond::math::numbers::expansion
{
	/// Components are ordered by increasing magnitude. Only error-free transforms can append nonzero terms.
	template <detail::SupportedCoefficient T, std::size_t N>
	requires(N > 0)
	class Expansion
	{
		std::array<T, N> values_{};
		std::size_t size_{};
		constexpr auto append(T x) noexcept -> bool
		{
			if (x == 0)
				return true;
			if (size_ == N)
				return false;
			values_.at(size_++) = x;
			return true;
		}

	public:
		using Result = std::expected<Expansion, Error>;
		[[nodiscard]] constexpr auto terms() const& noexcept -> std::span<const T>
		{
			return {values_.data(), size_};
		}
		auto terms() const&& -> std::span<const T> = delete;
		[[nodiscard]] constexpr auto size() const noexcept -> std::size_t
		{
			return size_;
		}
		[[nodiscard]] auto sign() const noexcept -> int
		{
			return !size_ ? 0 : std::signbit(values_.at(size_ - 1)) ? -1 : 1;
		}

		[[nodiscard]] auto add(T value) const noexcept -> Result
		{
			if (!fp::supported())
				return std::unexpected(Error::environment);
			if (!std::isfinite(value))
				return std::unexpected(Error::non_finite);
			Expansion out;
			for (const auto x : terms())
			{
				const auto part = two_sum(value, x);
				if (!part)
					return std::unexpected(part.error());
				if (!out.append(part->low))
					return std::unexpected(Error::capacity);
				value = part->high;
			}
			if (!out.append(value))
				return std::unexpected(Error::capacity);
			return out;
		}

		template <std::size_t M>
		[[nodiscard]] auto add(const Expansion<T, M>& rhs) const noexcept -> Result
		{
			Result result{*this};
			for (T value : rhs.terms())
			{
				result = result->add(value);
				if (!result)
					break;
			}
			return result;
		}

		[[nodiscard]] auto scale(T factor, Product method = Product::split) const noexcept -> Result
		{
			if (auto status = eft::check(factor, T{}); !status)
				return std::unexpected(status.error());
			Result out{};
			for (const auto x : terms())
			{
				const auto part = two_product(x, factor, method);
				if (!part)
					return std::unexpected(part.error());
				out = out->add(part->low);
				if (!out)
					return out;
				out = out->add(part->high);
				if (!out)
					return out;
			}
			return out;
		}

		[[nodiscard]] auto compress() const noexcept -> Result
		{
			if (!fp::supported())
				return std::unexpected(Error::environment);
			if (size_ < 2)
				return *this;
			std::array<T, N> work{};
			auto bottom = size_;
			auto q = values_.at(size_ - 1);
			for (std::size_t i = size_ - 1; i > 0; --i)
			{
				const auto part = two_sum(q, values_.at(i - 1));
				if (!part)
					return std::unexpected(part.error());
				if (part->low != 0)
				{
					work.at(--bottom) = part->high;
					q = part->low;
				}
				else
					q = part->high;
			}
			Expansion out;
			for (; bottom < size_; ++bottom)
			{
				const auto part = two_sum(q, work.at(bottom));
				if (!part)
					return std::unexpected(part.error());
				if (!out.append(part->low))
					return std::unexpected(Error::capacity);
				q = part->high;
			}
			if (!out.append(q))
				return std::unexpected(Error::capacity);
			return out;
		}
	};
} // namespace almond::math::numbers::expansion
