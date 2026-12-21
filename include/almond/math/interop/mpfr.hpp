#pragma once

#include <mpfr.h>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace almond::math::mpfr
{
	[[nodiscard]] inline auto version() noexcept -> std::string_view
	{
		return mpfr_get_version();
	}
	enum class Rounding
	{
		nearest,
		down,
		up
	};
	[[nodiscard]] constexpr auto native_rounding(Rounding rounding) noexcept -> mpfr_rnd_t
	{
		switch (rounding)
		{
			case Rounding::down:
				return MPFR_RNDD;
			case Rounding::up:
				return MPFR_RNDU;
			default:
				return MPFR_RNDN;
		}
	}

	struct Precision
	{
		mpfr_prec_t bits;
		Rounding rounding = Rounding::nearest;
	};

	/// Owns its limbs. The native handle is borrowed and never outlives the object.
	class Real
	{
	public:
		explicit Real(Precision p, double value = 0.)
		{
			if (p.bits < MPFR_PREC_MIN || p.bits > MPFR_PREC_MAX)
				throw std::invalid_argument("MPFR precision");
			mpfr_init2(value_, p.bits);
			mpfr_set_d(value_, value, native_rounding(p.rounding));
		}
		Real(const Real& rhs) : Real(Precision{rhs.bits()})
		{
			mpfr_set(value_, rhs.value_, MPFR_RNDN);
		}
		Real(Real&& rhs) noexcept : Real(Precision{MPFR_PREC_MIN})
		{
			mpfr_swap(value_, rhs.value_);
		}
		auto operator=(Real rhs) noexcept -> Real&
		{
			mpfr_swap(value_, rhs.value_);
			return *this;
		}
		~Real()
		{
			mpfr_clear(value_);
		}
		[[nodiscard]] auto bits() const noexcept -> mpfr_prec_t
		{
			return mpfr_get_prec(value_);
		}
		[[nodiscard]] auto native() const& noexcept -> mpfr_srcptr
		{
			return value_;
		}
		auto native() const&& -> mpfr_srcptr = delete;
		[[nodiscard]] auto to_double(Rounding rounding = Rounding::nearest) const noexcept -> double
		{
			return mpfr_get_d(value_, native_rounding(rounding));
		}
		friend auto operator==(const Real& a, const Real& b) noexcept -> bool
		{
			return mpfr_equal_p(a.value_, b.value_) != 0;
		}
		friend auto operator<(const Real& a, const Real& b) noexcept -> bool
		{
			return mpfr_less_p(a.value_, b.value_) != 0;
		}

	private:
		mpfr_t value_;
		friend struct Operations;
	};

	struct Operations
	{
		template <auto Operation, class... Args>
		[[nodiscard]] static auto evaluate(Precision p, const Args&... args) -> Real
		{
			Real result{p};
			Operation(result.value_, args.native()..., native_rounding(p.rounding));
			return result;
		}
	};
	[[nodiscard]] inline auto add(Precision p, const Real& x, const Real& y) -> Real
	{
		return Operations::evaluate<&mpfr_add>(p, x, y);
	}
	[[nodiscard]] inline auto subtract(Precision p, const Real& x, const Real& y) -> Real
	{
		return Operations::evaluate<&mpfr_sub>(p, x, y);
	}
	[[nodiscard]] inline auto multiply(Precision p, const Real& x, const Real& y) -> Real
	{
		return Operations::evaluate<&mpfr_mul>(p, x, y);
	}
	[[nodiscard]] inline auto divide(Precision p, const Real& x, const Real& y) -> Real
	{
		return Operations::evaluate<&mpfr_div>(p, x, y);
	}
	[[nodiscard]] inline auto sqrt(Precision p, const Real& x) -> Real
	{
		return Operations::evaluate<&mpfr_sqrt>(p, x);
	}
	[[nodiscard]] inline auto exp(Precision p, const Real& x) -> Real
	{
		return Operations::evaluate<&mpfr_exp>(p, x);
	}
	[[nodiscard]] inline auto log(Precision p, const Real& x) -> Real
	{
		return Operations::evaluate<&mpfr_log>(p, x);
	}
	[[nodiscard]] inline auto sin(Precision p, const Real& x) -> Real
	{
		return Operations::evaluate<&mpfr_sin>(p, x);
	}
	[[nodiscard]] inline auto cos(Precision p, const Real& x) -> Real
	{
		return Operations::evaluate<&mpfr_cos>(p, x);
	}
} // namespace almond::math::mpfr
