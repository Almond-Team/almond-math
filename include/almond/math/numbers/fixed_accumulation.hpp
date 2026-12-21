#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>

namespace almond::math::numbers
{
	enum class AccumulationError
	{
		invalid_step,
		non_finite,
		out_of_range,
		unsafe_scale,
		count_limit,
		incompatible_plan
	};

	/// All blocks share a bound, a total input limit and a binary step.
	/// The exact accumulated value is units() * 2^exponent().
	class FixedAccumulator
	{
		using Word = std::uint64_t;
		static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);
		static constexpr Word sign_bit = Word{1} << 63;
		static constexpr Word infinity = 0x7ff0000000000000ull;
		static constexpr Word hidden = Word{1} << 52;

		// Operate on a magnitude's encoding so tiny steps do not depend on FTZ or the ambient rounding mode.
		static constexpr auto rounded(Word magnitude, int exponent) noexcept -> Word
		{
			const int e = static_cast<int>(magnitude >> 52);
			const Word m = (magnitude & (hidden - 1)) | (e ? hidden : 0);
			const int shift = (e ? e : 1) - 1075 - exponent;
			if (!m || shift < -53)
				return 0;
			if (shift >= 0)
			{
				if (shift >= 63 || m > ((sign_bit - 1) >> shift))
					return sign_bit;
				return m << shift;
			}
			const Word first = m >> (-shift);
			const Word half = Word{1} << (-shift - 1);
			const Word tail = m & ((half << 1) - 1);
			return first + Word(tail > half || (tail == half && (first & 1)));
		}
		constexpr FixedAccumulator(Word maximum, Word limit, int exponent) noexcept
			: maximum_(maximum), limit_(limit), exponent_(exponent)
		{}
		Word maximum_, limit_;
		int exponent_;
		Word count_{};
		std::int64_t units_{};

	public:
		using Status = std::expected<void, AccumulationError>;
		/// If step is omitted choose the finest representable power of two satisfying the whole-plan bound.
		[[nodiscard]] static constexpr auto make(double maximum, Word limit, std::optional<double> step = {}) noexcept
			-> std::expected<FixedAccumulator, AccumulationError>
		{
			using enum AccumulationError;
			const Word raw = std::bit_cast<Word>(maximum);
			const Word bound = raw & ~sign_bit;
			if (bound >= infinity)
				return std::unexpected(non_finite);
			if (bound && (raw & sign_bit))
				return std::unexpected(out_of_range);
			const auto safe = [=](int k)
			{
				return !limit || rounded(bound, k) <= (sign_bit - 1) / limit;
			};
			int exponent = 0;
			if (step)
			{
				const Word bits = std::bit_cast<Word>(*step);
				if (!bits || bits >= infinity)
					return std::unexpected(invalid_step);
				if (bits < hidden)
				{
					if (!std::has_single_bit(bits))
						return std::unexpected(invalid_step);
					exponent = std::countr_zero(bits) - 1074;
				}
				else
				{
					if (bits & (hidden - 1))
						return std::unexpected(invalid_step);
					exponent = static_cast<int>(bits >> 52) - 1023;
				}
			}
			else if (limit && bound)
			{
				int lo = -1074, hi = 1023;
				while (lo < hi)
				{
					const int mid = lo + (hi - lo) / 2;
					if (safe(mid))
						hi = mid;
					else
						lo = mid + 1;
				}
				exponent = lo;
			}
			if (!safe(exponent))
				return std::unexpected(unsafe_scale);
			return FixedAccumulator{bound, limit, exponent};
		}

		[[nodiscard]] constexpr auto add(double value) noexcept -> Status
		{
			const Word u = std::bit_cast<Word>(value);
			const auto mag = u & ~sign_bit;
			if (mag >= infinity)
				return std::unexpected(AccumulationError::non_finite);
			if (mag > maximum_)
				return std::unexpected(AccumulationError::out_of_range);
			if (count_ == limit_)
				return std::unexpected(AccumulationError::count_limit);
			const auto q = static_cast<std::int64_t>(rounded(mag, exponent_));
			units_ += (u & sign_bit) ? -q : q;
			++count_;
			return {};
		}
		[[nodiscard]] constexpr auto merge(const FixedAccumulator& other) noexcept -> Status
		{
			if (other.exponent_ != exponent_ || other.maximum_ != maximum_ || other.limit_ != limit_)
				return std::unexpected(AccumulationError::incompatible_plan);
			if (other.count_ > limit_ - count_)
				return std::unexpected(AccumulationError::count_limit);
			count_ += other.count_;
			units_ += other.units_;
			return {};
		}
		[[nodiscard]] constexpr auto count() const noexcept -> Word
		{
			return count_;
		}
		[[nodiscard]] constexpr auto units() const noexcept -> std::int64_t
		{
			return units_;
		}
		[[nodiscard]] constexpr auto exponent() const noexcept -> int
		{
			return exponent_;
		}
		/// The exact absolute quantization error bound is count() * 2^error_exponent().
		[[nodiscard]] constexpr auto error_exponent() const noexcept -> int
		{
			return exponent_ - 1;
		}
		[[nodiscard]] auto value() const noexcept -> double
		{
			return std::ldexp(static_cast<double>(units_), exponent_);
		}
	};
} // namespace almond::math::numbers
