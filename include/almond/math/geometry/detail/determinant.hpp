#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "almond/math/core/fp_environment.hpp"

namespace almond::math::geometry::predicate_detail
{
	// Each finite binary64 value is an integer times 2^-1074. Three differences
	// and six products need fewer than 6400 signed-magnitude bits.
	class ExactInteger
	{
	public:
		[[nodiscard]] static auto from_double(double value) noexcept -> ExactInteger
		{
			static_assert(std::numeric_limits<double>::is_iec559 && std::numeric_limits<double>::digits == 53);
			ExactInteger result;
			const auto bits = std::bit_cast<std::uint64_t>(value);
			const auto biased = static_cast<std::size_t>((bits >> 52U) & 0x7FFU);
			auto significand = bits & ((std::uint64_t{1} << 52U) - 1);
			const auto shift = biased == 0 ? 0 : biased - 1;
			if (biased != 0)
			{
				significand |= std::uint64_t{1} << 52U;
			}
			if (significand != 0)
			{
				const auto first = shift / word_bits;
				const auto offset = shift % word_bits;
				result.words_.at(first) = static_cast<std::uint32_t>(significand << offset);
				const auto high = significand >> (word_bits - offset);
				result.words_.at(first + 1) = static_cast<std::uint32_t>(high);
				result.words_.at(first + 2) = static_cast<std::uint32_t>(high >> word_bits);
				result.used_ = first + 3;
				result.negative_ = std::signbit(value);
				result.trim();
			}
			return result;
		}

		[[nodiscard]] auto sign() const noexcept -> int
		{
			return used_ == 0 ? 0 : (negative_ ? -1 : 1);
		}

		/// Returns a normalized signed fraction and exponent for the integer.
		[[nodiscard]] auto fraction(int& exponent) const noexcept -> double
		{
			exponent = 0;
			if (used_ == 0)
			{
				return 0.0;
			}
			double leading = words_.at(used_ - 1);
			for (std::size_t offset = 1; offset < std::min(used_, std::size_t{3}); ++offset)
			{
				leading += std::ldexp(static_cast<double>(words_.at(used_ - 1 - offset)),
				                      -static_cast<int>(word_bits * offset));
			}
			const auto fraction = std::frexp(negative_ ? -leading : leading, &exponent);
			exponent += static_cast<int>(word_bits * (used_ - 1));
			return fraction;
		}

		[[nodiscard]] friend auto operator+(ExactInteger a, const ExactInteger& b) noexcept -> ExactInteger
		{
			if (a.negative_ == b.negative_)
			{
				const auto last = std::max(a.used_, b.used_);
				std::uint64_t carry = 0;
				for (std::size_t i = 0; i < last; ++i)
				{
					carry += static_cast<std::uint64_t>(a.words_.at(i)) + b.words_.at(i);
					a.words_.at(i) = static_cast<std::uint32_t>(carry);
					carry >>= word_bits;
				}
				a.used_ = last;
				if (carry != 0)
				{
					a.words_.at(a.used_) = static_cast<std::uint32_t>(carry);
					++a.used_;
				}
				return a;
			}
			if (a.magnitude_less(b))
			{
				auto difference = b;
				difference.subtract_magnitude(a);
				return difference;
			}
			a.subtract_magnitude(b);
			return a;
		}

		[[nodiscard]] friend auto operator-(const ExactInteger& a, ExactInteger b) noexcept -> ExactInteger
		{
			b.negative_ = !b.negative_;
			return a + b;
		}

		[[nodiscard]] friend auto operator*(const ExactInteger& a, const ExactInteger& b) noexcept -> ExactInteger
		{
			ExactInteger product;
			if (a.used_ == 0 || b.used_ == 0)
			{
				return product;
			}
			for (std::size_t i = 0; i < a.used_; ++i)
			{
				std::uint64_t carry = 0;
				for (std::size_t j = 0; j < b.used_; ++j)
				{
					auto& destination = product.words_.at(i + j);
					carry += (static_cast<std::uint64_t>(a.words_.at(i)) * b.words_.at(j)) + destination;
					destination = static_cast<std::uint32_t>(carry);
					carry >>= word_bits;
				}
				product.words_.at(i + b.used_) = static_cast<std::uint32_t>(carry);
			}
			product.used_ = a.used_ + b.used_;
			product.negative_ = a.negative_ != b.negative_;
			product.trim();
			return product;
		}

	private:
		[[nodiscard]] auto magnitude_less(const ExactInteger& other) const noexcept -> bool
		{
			if (used_ != other.used_)
			{
				return used_ < other.used_;
			}
			for (auto i = used_; i != 0; --i)
			{
				if (words_.at(i - 1) != other.words_.at(i - 1))
				{
					return words_.at(i - 1) < other.words_.at(i - 1);
				}
			}
			return false;
		}

		void subtract_magnitude(const ExactInteger& other) noexcept
		{
			std::uint64_t borrow = 0;
			for (std::size_t i = 0; i < used_; ++i)
			{
				const auto current = static_cast<std::uint64_t>(words_.at(i));
				const auto subtrahend = static_cast<std::uint64_t>(other.words_.at(i)) + borrow;
				words_.at(i) = static_cast<std::uint32_t>(current - subtrahend);
				borrow = static_cast<std::uint64_t>(current < subtrahend);
			}
			trim();
		}

		void trim() noexcept
		{
			while (used_ != 0 && words_.at(used_ - 1) == 0)
			{
				--used_;
			}
		}

		static constexpr std::size_t word_bits = 32;
		std::array<std::uint32_t, 200> words_{};
		std::size_t used_{};
		bool negative_{};
	};

	struct Difference
	{
		double a;
		double b;

		[[nodiscard]] auto exact() const noexcept
		{
			return ExactInteger::from_double(a) - ExactInteger::from_double(b);
		}

		[[nodiscard]] auto value() const noexcept -> double
		{
			return a - b;
		}
	};

	struct Determinant
	{
		double fraction;
		int exponent;

		[[nodiscard]] auto sign() const noexcept -> int
		{
			return fraction > 0.0 ? 1 : (fraction < 0.0 ? -1 : 0);
		}
	};

	using Difference3 = std::array<Difference, 3>;

	[[nodiscard]] inline auto exact_triple(const Difference3& first, const Difference3& second,
	                                       const Difference3& third) noexcept -> ExactInteger
	{
		const auto ax = first.at(0).exact();
		const auto ay = first.at(1).exact();
		const auto az = first.at(2).exact();
		const auto bx = second.at(0).exact();
		const auto by = second.at(1).exact();
		const auto bz = second.at(2).exact();
		const auto cx = third.at(0).exact();
		const auto cy = third.at(1).exact();
		const auto cz = third.at(2).exact();
		return (ax * ((by * cz) - (bz * cy))) + (ay * ((bz * cx) - (bx * cz))) + (az * ((bx * cy) - (by * cx)));
	}
	[[nodiscard]] inline auto comfortably_normal(double x) noexcept -> bool
	{
		const auto m = std::abs(x);
		return (m == 0.0 || m >= 0x1p-200) && m <= 0x1p200;
	}

	[[nodiscard]] inline auto triple(const Difference3& first, const Difference3& second, const Difference3& third,
	                                 bool* refined = nullptr) noexcept -> Determinant
	{
		double value = 0;
		double permanent = 0;
		bool safe = fp::supported();
		for (const auto* row : {&first, &second, &third})
			for (const auto& d : *row)
				safe = safe && comfortably_normal(d.a) && comfortably_normal(d.b);
		for (std::size_t i = 0; safe && i < 3; ++i)
		{
			const auto j = (i + 1) % 3;
			const auto k = (i + 2) % 3;
			const auto x = first.at(i).value();
			const auto y = second.at(j).value();
			const auto z = third.at(k).value();
			const auto v = second.at(k).value();
			const auto w = third.at(j).value();
			safe = safe && comfortably_normal(x) && comfortably_normal(y) && comfortably_normal(z) &&
			       comfortably_normal(v) && comfortably_normal(w);
			const auto positive = (x * y) * z;
			const auto negative = (x * v) * w;
			value += positive - negative;
			permanent += std::abs(positive) + std::abs(negative);
		}
		int exponent = 0;
		// The larger margin keeps the returned values useful for coordinate construction as well as signs.
		if (safe && std::abs(value) > (0x1p-26 * permanent))
		{
			const auto fraction = std::frexp(value, &exponent);
			return {fraction, exponent};
		}
		if (refined)
			*refined = true;
		const auto exact = exact_triple(first, second, third);
		const auto fraction = exact.fraction(exponent);
		return {fraction, exponent - (3 * 1074)};
	}

	[[nodiscard]] inline auto ratio(Determinant numerator, Determinant denominator) noexcept -> double
	{
		return std::ldexp(numerator.fraction / denominator.fraction, numerator.exponent - denominator.exponent);
	}
} // namespace almond::math::geometry::predicate_detail
