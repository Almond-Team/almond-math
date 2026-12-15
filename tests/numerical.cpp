#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>

#ifdef ALMOND_MATH_TEST_GLM
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#endif
#ifdef ALMOND_MATH_TEST_CGLM
#include <cglm/util.h>
#endif
#ifdef ALMOND_MATH_TEST_HLSLPP
#include <hlsl++.h>
#endif
#ifdef ALMOND_MATH_TEST_IMATH
#include <ImathEuler.h>
#endif
#ifdef ALMOND_MATH_TEST_RTM
#include <rtm/quatf.h>
#endif

#include "almond/math/interop/coefficients.hpp"
#include "almond/math/linalg.hpp"
#include "almond/math/numeric.hpp"
#include "almond/math/numeric/integer.hpp"
#include "almond/math/storage/matrix_view.hpp"
#include "almond/math/storage/strided_span.hpp"
#include "almond/math/storage/tensor_view.hpp"
#include "almond/math/tensor.hpp"
#include "runtime_cases.hpp"

namespace
{
	namespace math = almond::math;
	namespace num = math::numeric;

	template <typename A, typename B>
	concept CanDivide = requires(A a, B b) { num::divide(a, b); };

	template <typename Shape, typename Tag = void>
	using Tensor = math::Tensor<double, Shape, Tag>;

	struct ForeignBasis {};
	using Tensor3 = Tensor<math::Shape<2, 3, 4>>;
	static_assert(!CanDivide<Tensor3, Tensor<math::Shape<2, 3, 4>, ForeignBasis>>);
	static_assert(!CanDivide<Tensor3, math::Tensor<float, math::Shape<2, 3, 4>>>);
	static_assert(!CanDivide<Tensor3, float>);
	static_assert(num::reciprocal(2.0) == 0.5 && num::square(-3.0F) == 9.0F);

	template <typename Value>
	constexpr auto arithmetic() -> bool
	{
		using T = Value::coefficient_type;
		constexpr auto size = Value::shape_type::size;
		Value a;
		Value b;
		for (auto& coefficient : std::span{a.coefficients().data(), size})
		{
			coefficient = T{12};
		}
		for (auto& coefficient : std::span{b.coefficients().data(), size})
		{
			coefficient = T{3};
		}
		static_assert(std::same_as<decltype(num::divide(a, b)), Value>);
		static_assert(std::same_as<decltype(a *= T{2}), Value&>);
		const auto componentwise = num::divide(a, b);
		const auto broadcast = num::divide(T{24}, a);
		a += b;
		a -= b;
		a /= T{3};
		a *= T{-1};
		return std::span{componentwise.coefficients().data(), size}.back() == T{4} &&
		       std::span{broadcast.coefficients().data(), size}.front() == T{2} &&
		       std::span{a.coefficients().data(), size}.back() == T{-4};
	}

	static_assert(arithmetic<math::Scalar<>>());
	static_assert(arithmetic<math::linalg::Vec3<float>>());
	static_assert(arithmetic<math::linalg::Mat<2, 3, double>>());
	static_assert(arithmetic<Tensor3>());
	static_assert(arithmetic<Tensor<math::Shape<2, 1, 2, 3>>>());
	static_assert(num::powi(-2.0, -3) == -0.125);
	static_assert(num::powi(-1.0, std::numeric_limits<int>::min()) == 1.0);

	auto elementary() -> bool
	{
		Tensor3 input;
		input.at({1, 2, 3}) = 0.25;
		const auto [sine, cosine] = num::sin_cos(input);
		const auto near_zero = std::ldexp(1.0, -56);
		const auto large = std::numeric_limits<double>::max() / 4;
		const auto angle = num::atan2(-1.0, -1.0);
		const auto distance = num::hypot(large, large);
		const bool agrees = sine.at({1, 2, 3}) == std::sin(0.25) && cosine.at({1, 2, 3}) == std::cos(0.25) &&
		                    angle == std::atan2(-1.0, -1.0) && std::isfinite(distance) &&
		                    distance == std::hypot(large, large) && num::cbrt(-8.0) == -2.0 &&
		                    num::log1p(near_zero) == near_zero && num::expm1(near_zero) == near_zero &&
		                    num::asin(0.5) == std::asin(0.5) && num::acos(0.5) == std::acos(0.5);
#ifdef ALMOND_MATH_TEST_GLM
		const auto lanes = math::linalg::make_vec(0.25F, 0.5F, 0.75F, 1.0F);
		const glm::vec4 reference{0.25F, 0.5F, 0.75F, 1.0F};
		const auto trig = num::sin(lanes);
		const auto power = num::pow(lanes, 2.0F);
		const auto reference_trig = glm::sin(reference);
		const auto reference_power = glm::pow(reference, glm::vec4{2.0F});
		constexpr auto tolerance = 8.0F * std::numeric_limits<float>::epsilon();
		for (auto i = 0; i != reference.length(); ++i)
		{
			const math::Index<1> index{static_cast<std::size_t>(i)};
			if (std::abs(trig.at(index) - reference_trig[i]) > tolerance ||
			    std::abs(power.at(index) - reference_power[i]) > tolerance)
			{
				return false;
			}
		}
#endif
		return agrees;
	}
	auto ranges() -> bool
	{
		const auto nan = std::numeric_limits<double>::quiet_NaN();
		const auto lo = -std::numeric_limits<double>::max();
		const auto hi = std::numeric_limits<double>::max();
		const bool agrees =
			num::mod(-3.0, 2.0) == 1.0 && num::fmod(-3.0, 2.0) == -1.0 && num::fract(-1.25) == 0.75 &&
			num::round(2.5) == 3.0 && num::round_even(2.5) == 2.0 && num::round_even(-3.5) == -4.0 &&
			std::signbit(num::round_even(-0.5)) && std::isnan(num::min(nan, 1.0)) && std::isnan(num::min(1.0, nan)) &&
			std::isnan(num::max(nan, 1.0)) && std::isnan(num::max(1.0, nan)) && std::signbit(num::min(0.0, -0.0)) &&
			std::signbit(num::min(-0.0, 0.0)) && !std::signbit(num::max(0.0, -0.0)) &&
			!std::signbit(num::max(-0.0, 0.0)) && num::inverse_lerp(lo, hi, 0.0) == 0.5 &&
			num::remap(10.0, 20.0, 0.0, 1.0, 25.0) == 1.5 && num::remap(10.0, 20.0, 0.0, 1.0, 10.0) == 0.0 &&
			num::remap_clamped(10.0, 20.0, 0.0, 1.0, 25.0) == 1.0 && std::isnan(num::smoothstep(0.0, 0.0, 1.0)) &&
			std::isnan(num::step(0.0, nan)) && num::smoothstep(lo, hi, 0.0) == 0.5;
#ifdef ALMOND_MATH_TEST_GLM
		if (num::mod(-3.0, 2.0) != glm::mod(-3.0, 2.0) || num::round_even(2.5) != glm::roundEven(2.5))
		{
			return false;
		}
#endif
#ifdef ALMOND_MATH_TEST_CGLM
		if (num::smoothstep(-2.0F, 2.0F, 1.0F) != glm_smoothstep(-2.0F, 2.0F, 1.0F))
		{
			return false;
		}
#endif
#ifdef ALMOND_MATH_TEST_HLSLPP
		const auto reference = hlslpp::frac(hlslpp::float2{-1.25F, 1.75F});
		const auto fractional = num::fract(math::linalg::make_vec(-1.25F, 1.75F));
		if (fractional.at({0}) != static_cast<float>(reference.x) ||
		    fractional.at({1}) != static_cast<float>(reference.y))
		{
			return false;
		}
#endif
		return agrees;
	}
	auto checked_domains() -> bool
	{
		using Error = math::NumericError;
		Tensor3 divisors;
		for (auto& coefficient : std::span{divisors.coefficients().data(), Tensor3::shape_type::size})
		{
			coefficient = 2.0;
		}
		divisors.at({1, 0, 0}) = 0.0;
		divisors.at({0, 1, 2}) = 0.0;
		const auto failure = num::try_divide(6.0, divisors);
		auto quotient = num::try_divide(divisors, 2.0);
		const auto non_finite = num::try_log(std::numeric_limits<double>::infinity());
		const auto overflow = num::try_divide(std::numeric_limits<double>::max(), 0.5);
		const auto bad_root = num::try_sqrt(-1.0F);
		const auto bad_step = num::try_smoothstep(1.0, 0.0, 0.5);
		const auto bad_range = num::try_remap(20.0, 20.0, 0.0, 1.0, 25.0);
		return !failure && failure.error().error == Error::zero_divisor &&
		       failure.error().index == math::Index<3>{0, 1, 2} && quotient && quotient->at({1, 2, 0}) == 1.0 &&
		       !non_finite && non_finite.error() == Error::non_finite && !overflow &&
		       overflow.error() == Error::out_of_range && !bad_root && bad_root.error() == Error::invalid_argument &&
		       !bad_step && bad_step.error() == Error::invalid_argument && !bad_range &&
		       bad_range.error() == Error::invalid_argument;
	}
	template <typename Value>
	auto shaped_rsqrt() -> bool
	{
		using T = Value::coefficient_type;
		constexpr auto size = Value::shape_type::size;
		Value a;
		for (auto& coefficient : std::span{a.coefficients().data(), size})
		{
			coefficient = T{4};
		}
		const auto result = num::rsqrt(a);
		static_assert(std::same_as<std::remove_cvref_t<decltype(result)>, Value>);
		if constexpr (std::same_as<T, float>)
		{
			const auto estimate = num::rsqrt(a, num::RsqrtPolicy::portable_estimate);
			if (std::abs(std::span{estimate.coefficients().data(), size}.back() - T{0.5}) > T{0.001})
			{
				return false;
			}
		}
		return std::span{result.coefficients().data(), size}.back() == T{0.5};
	}

	auto reciprocal_roots() -> bool
	{
		constexpr std::array<std::uint32_t, 4> tail{0U, 1U, 0x007FFFFEU, 0x007FFFFFU};
		const auto bounded = [](std::uint32_t bits)
		{
			const auto x = std::bit_cast<float>(bits);
			const auto actual = num::rsqrt(x, num::RsqrtPolicy::portable_estimate);
			const auto expected = 1.0 / std::sqrt(static_cast<double>(x));
			return std::abs((static_cast<double>(actual) / expected) - 1.0) <= 0.002;
		};
		for (std::uint32_t exponent = 1; exponent < 255U; ++exponent)
		{
			for (std::uint32_t mantissa = 0; mantissa < 0x00800000U; mantissa += 0x00002000U)
			{
				if (!bounded((exponent << 23U) | mantissa))
				{
					return false;
				}
			}
			for (const auto mantissa : tail)
			{
				if (!bounded((exponent << 23U) | mantissa))
				{
					return false;
				}
			}
		}
		constexpr auto inf = std::numeric_limits<float>::infinity();
		constexpr auto subnormal = std::numeric_limits<float>::denorm_min();
		constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
		constexpr auto policy = num::RsqrtPolicy::portable_estimate;
		return num::rsqrt(-0.0F, policy) == -inf && num::rsqrt(0.0F, policy) == inf &&
		       num::rsqrt(inf, policy) == 0.0F && !std::signbit(num::rsqrt(inf, policy)) &&
		       std::isnan(num::rsqrt(nan, policy)) && std::isnan(num::rsqrt(-inf, policy)) &&
		       std::isnan(num::rsqrt(-1.0F, policy)) && num::rsqrt(subnormal, policy) == num::rsqrt(subnormal) &&
		       shaped_rsqrt<math::Scalar<>>() && shaped_rsqrt<math::linalg::Vec3<float>>() &&
		       shaped_rsqrt<math::linalg::Mat<2, 3, double>>() && shaped_rsqrt<Tensor3>() &&
		       shaped_rsqrt<math::Tensor<float, math::Shape<2, 1, 2, 3>>>();
	}
	template <typename Value>
	concept CanSelectTensor3 =
		requires(num::Mask<typename Tensor3::space_type> mask, Value value) { num::select(mask, value, value); };

	static_assert(!std::convertible_to<num::Mask<typename Tensor3::space_type>, bool>);
	static_assert(!CanSelectTensor3<Tensor<math::Shape<2, 3, 4>, ForeignBasis>>);

	auto masks() -> bool
	{
		constexpr auto payload = std::uint32_t{0x7FC01234U};
		const auto nan = std::bit_cast<float>(payload);
		const auto values = math::linalg::make_vec(nan, 2.0F, -0.0F);
		const auto chosen = num::select(num::is_nan(values) | num::equal(values, 0.0F), values, 3.0F);
		const auto low = num::less_than(values, 1.0F);
		const auto near = num::near_equal(values, 1.0F, 1.0F);
		const auto not_finite = ~num::is_finite(values);
		const auto discordant = low ^ near;
		const auto non_finite_low = not_finite & low;
		Tensor3 tensor;
		tensor.at({1, 0, 3}) = 10.0;
		const auto masked = num::select(num::greater_than(tensor, 0.0), tensor, -0.0);
		return std::bit_cast<std::uint32_t>(chosen.at({0})) == payload && chosen.at({1}) == 3.0F &&
		       std::signbit(chosen.at({2})) && !low.at({0}) && low.at({2}) && near.at({1}) && near.at({2}) &&
		       discordant.at({1}) && !discordant.at({2}) && !non_finite_low.at({0}) && masked.at({1, 0, 3}) == 10.0 &&
		       std::signbit(masked.at({1, 1, 3}));
	}
	auto reductions() -> bool
	{
		const std::array row_major{1e20, -1e20, 1.0, 1000.0, 1.0, 0.0, 0.0, 1000.0};
		const std::array col_major{1e20, 1.0, -1e20, 0.0, 1.0, 0.0};
		const auto rows = math::MatrixView<const double>::make(std::span{row_major}, 2, 3, 4, 1);
		const auto cols = math::MatrixView<const double>::make(std::span{col_major}, 2, 3, 1, 2);
		const auto empty = math::StridedSpan<const double>::make(std::span{row_major}, 0, 2);
		if (!rows || !cols || !empty)
		{
			return false;
		}
		const auto is_one = [](double x)
		{
			return x == 1.0;
		};
		const auto first = num::first_of(*rows, is_one);
		const auto last = num::last_of(*cols, is_one);
		int calls = 0;
		const auto found = num::last_of(*rows,
		                                [&](double value)
		                                {
											++calls;
											return is_one(value);
										});
		math::Scalar<> scalar;
		const auto zero = num::equal(scalar, 0.0F);
		Tensor3 tensor;
		tensor.at({0, 2, 1}) = -4.0;
		tensor.at({1, 0, 0}) = -4.0;
		return first == math::Index<2>{0, 2} && last == math::Index<2>{1, 0} && num::first_of(*cols, is_one) == first &&
		       found == last && calls == 3 && num::sum(*rows) == 2.0 && num::sum(*rows) == num::sum(*cols) &&
		       num::argmin(tensor) == math::Index<3>{0, 2, 1} && num::min_component(tensor) == -4.0 &&
		       num::first_of(zero) == math::Index<0>{} && num::count_true(zero) == 1 && num::all_of(zero) &&
		       !num::any_of(*empty, is_one) && num::all_of(*empty, is_one) && num::none_of(*empty, is_one) &&
		       num::sum(*empty) == 0.0 && num::product(*empty) == 1.0 && !num::max_component(*empty) &&
		       !num::last_of(*empty, is_one);
	}
	template <typename Value>
	concept CanNormalize = requires(Value value) { math::linalg::try_normalize(value); };

	static_assert(!CanNormalize<math::ExtentVector<3>>);

	auto integer_sizes() -> bool
	{
		using Error = math::NumericError;
		constexpr auto maximum = std::numeric_limits<std::uint32_t>::max();
		math::ExtentVector<3> extent;
		extent.at({0}) = maximum;
		extent.at({1}) = 2047U;
		const auto groups = num::ceil_div(extent, 8U);
		const auto mip = num::ceil_div(extent, 2U);
		const auto zero = num::ceil_div(extent, 0U);
		const auto overflow = num::try_integer_divide(std::numeric_limits<std::int32_t>::min(), -1);
		const auto too_wide = num::try_index_cast<std::int32_t>(extent);
		const auto out_of_range = num::try_index_cast<std::uint32_t>(4294967296.0F);
		const auto negative = num::try_integer_subtract(0U, 1U);
		const auto mul_overflow = num::try_integer_multiply(maximum, maximum);
		return groups && groups->at({0}) == 536870912U && groups->at({1}) == 256U && groups->at({2}) == 0U && mip &&
		       mip->at({1}) == 1024U && num::any_of(num::greater_than(extent, 2047U)) && !zero &&
		       zero.error().error == Error::zero_divisor && !overflow && overflow.error() == Error::out_of_range &&
		       !too_wide && too_wide.error().index == math::Index<1>{0} && !out_of_range &&
		       out_of_range.error() == Error::out_of_range && !negative && negative.error() == Error::out_of_range &&
		       !mul_overflow && mul_overflow.error() == Error::out_of_range;
	}
	auto coefficient_exchange() -> bool
	{
		namespace io = math::interop;
		const std::array input{1.0, 2.0, 3.0, -77.0, 4.0, 5.0, 6.0, -77.0};
		std::array output{-9.0, -9.0, -9.0, -9.0, -9.0, -9.0, -9.0, -9.0, -9.0};
		const auto rows = math::MatrixView<const double>::make(std::span{input}, 2, 3, 4, 1);
		const auto columns = math::MatrixView<double>::make(std::span{output}, 2, 3, 1, 3);
		const auto wrong = math::MatrixView<double>::make(std::span{output}, 2, 2, 1, 3);
		if (!rows || !columns || !wrong)
		{
			return false;
		}
		const auto value = io::import_coefficients<math::linalg::Mat<2, 3, double>>(*rows);
		const auto old_output = output;
		if (!value || io::export_coefficients(*wrong, *value) || output != old_output ||
		    !io::export_coefficients(*columns, *value) ||
		    output != std::array{1.0, 4.0, -9.0, 2.0, 5.0, -9.0, 3.0, 6.0, -9.0})
		{
			return false;
		}
		const std::array track{1.0F, -2.0F, 2.0F, -2.0F, 3.0F, -2.0F, 4.0F, -2.0F};
		std::array<float, 8> destination{};
		const auto track_view = math::StridedSpan<const float>::make(std::span{track}, 4, 2);
		const auto output_view = math::StridedSpan<float>::make(std::span{destination}, 4, 2);
		const std::array zero{0.0F, 0.0F, 0.0F, 0.0F};
		const auto zero_view = math::StridedSpan<const float>::make(std::span{zero}, 4);
		if (!track_view || !output_view || !zero_view)
		{
			return false;
		}
		const auto raw = io::import_quaternion(*track_view, io::QuaternionOrder::xyzw);
		const auto rotation = io::import_rotation<void>(*track_view, io::QuaternionOrder::xyzw);
		const auto invalid = io::import_rotation<void>(*zero_view, io::QuaternionOrder::xyzw);
		return raw && rotation && !invalid && io::export_quaternion(*output_view, *raw, io::QuaternionOrder::wxyz) &&
		       destination == std::array{4.0F, 0.0F, 1.0F, 0.0F, 2.0F, 0.0F, 3.0F, 0.0F};
	}
	auto tensor_view() -> bool
	{
		std::array<double, 24> first{};
		std::array<double, 48> second{};
		const auto packed = math::TensorView<double, 3>::make(std::span{first}, {2, 3, 4}, {1, 2, 6});
		const auto padded = math::TensorView<double, 3>::make(std::span{second}, {2, 3, 4}, {24, 6, 1});
		const auto overlap = math::TensorView<double, 3>::make(std::span{first}, {2, 3, 4}, {1, 1, 4});
		const auto overflow = math::TensorView<double, 3>::make(std::span{first}, {2, 3, 4},
		                                                        {std::numeric_limits<std::size_t>::max(), 2, 6});
		if (!packed || !padded || overlap || overlap.error() != math::ViewError::overlapping_elements || overflow ||
		    overflow.error() != math::ViewError::outside_buffer)
		{
			return false;
		}
		const auto slice = padded->slice({1, 0, 0}, {1, 3, 2}, {1, 1, 2});
		const auto rejected = padded->slice({1, 0, 0}, {2, 3, 2}, {1, 1, 2});
		if (!slice || rejected)
		{
			return false;
		}
		slice->at({0, 1, 1}) = 10.0;
		packed->at({1, 1, 2}) = 10.0;
		const auto match = [](double x)
		{
			return x != 0.0;
		};
		const auto expected = math::Index<3>{1, 1, 2};
		const auto imported = math::interop::import_coefficients<Tensor3>(*padded);
		static_assert(std::same_as<decltype(std::declval<math::TensorView<const double, 3>>().at({})), const double&>);
		return imported && imported->at(expected) == 10.0 && num::first_of(*padded, match) == expected &&
		       num::last_of(*packed, match) == expected && second.at(32) == 10.0;
	}
	auto matrix_utilities() -> bool
	{
		namespace la = math::linalg;
		using From = math::VectorSpace<3, ForeignBasis>;
		using To = math::VectorSpace<2>;
		la::LinearMap<From, To, double> map;
		la::set_column(map, 1, la::make_vec(2.0, 3.0));
		la::set_row(map, 1, la::euclidean_covector(la::make_vec<double, ForeignBasis>(4.0, 5.0, 6.0)));
		const auto vector = la::make_vec<double, ForeignBasis>(1.0, 2.0, 3.0);
		const auto functional = la::euclidean_covector(la::make_vec(7.0, 11.0));
		const auto dual = la::pullback(map, functional);
		const auto rank_one = la::outer(la::make_vec(2.0, 3.0), dual);
		const auto id = la::identity<To, double>();
		const auto diagonal = la::diagonal(la::make_vec(3.0, 4.0));
#ifdef ALMOND_MATH_TEST_GLM
		const glm::dmat3x2 reference{glm::dvec2{0, 4}, glm::dvec2{2, 5}, glm::dvec2{0, 6}};
		const glm::dvec2 applied = reference * glm::dvec3(1, 2, 3);
		const auto actual = la::apply(map, vector);
		if (actual.at({0}) != applied.x || actual.at({1}) != applied.y)
		{
			return false;
		}
#endif
		return la::pair(dual, vector) == la::pair(functional, la::apply(map, vector)) &&
		       la::column(map, 1).at({1}) == 5.0 && la::row(map, 1).at({2}) == 6.0 && rank_one(1, 2) == 198.0 &&
		       la::trace(id) == 2.0 && la::trace(diagonal) == 7.0 && la::frobenius_norm(diagonal) == 5.0;
	}
	auto small_solve() -> bool
	{
		namespace la = math::linalg;
		using From = math::VectorSpace<3, ForeignBasis>;
		using To = math::VectorSpace<3>;
		la::LinearMap<From, To, double> a;
		la::set_column(a, 0, la::make_vec(0.0, 3.0, 1.0));
		la::set_column(a, 1, la::make_vec(2.0, 0.0, 1.0));
		la::set_column(a, 2, la::make_vec(1.0, 0.0, 4.0));
		const auto b = la::make_vec(7.0, 3.0, 15.0);
		const auto result = la::try_solve(a, b, 0.01);
		if (!result || la::distance(la::apply(a, *result), b) > 1e-12 ||
		    la::distance(*result, la::make_vec<double, ForeignBasis>(1.0, 2.0, 3.0)) > 1e-12)
		{
			return false;
		}
		const auto small = la::make_vec(1e-8, 1.0, 1.0);
		const auto ill = la::try_solve(la::diagonal(small), b, 0.1);
		la::set_column(a, 0, la::column(a, 1));
		const auto singular = la::try_solve(a, b);
		const auto tiny = la::try_solve(la::diagonal(la::make_vec(1e-315, 1e-315)), la::make_vec(1e-315, 2e-315), 0.5);
		return !ill && ill.error() == math::NumericError::ill_conditioned && !singular &&
		       singular.error() == math::NumericError::singular && tiny && std::abs(tiny->at({1}) - 2.0) < 1e-8;
	}
	auto covariance() -> bool
	{
		namespace la = math::linalg;
		auto a = la::identity<math::VectorSpace<3>, double>();
		a(0, 0) = -2.0;
		a(1, 0) = 0.75;
		a(2, 1) = -0.5;
		const auto lengths = la::diagonal(la::make_vec(3.0, 1e-8, 0.0));
		const auto factor = la::compose(a, lengths);
		const auto actual = la::transport_covariance(a, la::compose(lengths, lengths));
		const auto axes = la::principal_axes(factor);
		if (!axes || axes->lengths.at({2}) != 0.0 || axes->lengths.at({1}) <= 0.0)
		{
			return false;
		}
		const auto axis_factor = la::compose(axes->orientation, la::diagonal(axes->lengths));
		const auto reconstructed = la::compose(axis_factor, la::transpose(axis_factor));
		const auto expected = la::compose(factor, la::transpose(factor));
		// Area of the parallelogram of the surviving columns equals their singular-value product.
		const auto area = la::length(la::cross(la::column(factor, 0), la::column(factor, 1)));
		if (std::abs(axes->lengths.at({0}) * axes->lengths.at({1}) - area) > 5e-20)
		{
			return false;
		}
		return la::frobenius_norm(actual - expected) < 1e-12 && la::frobenius_norm(reconstructed - expected) < 1e-12 &&
		       std::abs(la::determinant(axes->orientation) - 1.0) < 1e-12;
	}
	auto vector_metrics() -> bool
	{
		namespace la = math::linalg;
		const auto a = la::make_vec(3.0, 4.0, 0.0);
		const auto x = la::make_vec(1.0, 0.0, 0.0);
		const auto y = la::make_vec(0.0, 1.0, 0.0);
		const auto z = la::make_vec(0.0, 0.0, 1.0);
		const auto projection = la::try_projection(a, x);
		const auto rejection = la::try_rejection(a, x);
		const auto basis = la::try_basis(z, la::make_vec(0.0, 1e-18, 1.0));
		const auto angle = la::try_signed_angle(y, x, z);
		return la::length_squared(a) == 25.0 && la::distance_squared(x, y) == 2.0 && projection && rejection &&
		       projection->at({0}) == 3.0 && rejection->at({1}) == 4.0 && basis &&
		       la::dot(basis->tangent, basis->axis) == 0.0 &&
		       la::distance(la::cross(basis->tangent, basis->bitangent), z) < 1e-15 && angle &&
		       std::abs(*angle + std::numbers::pi / 2.0) < 1e-15 && !la::try_basis(la::Vec3<double>{}) &&
		       !la::try_signed_angle(z, y, z);
	}
	auto rotations() -> bool
	{
		namespace la = math::linalg;
		const auto from = la::make_vec(1.0, 0.0, 0.0);
		const auto to = la::make_vec(-1.0, 0.0, 0.0);
		const auto opposite = la::rotation_between(from, to);
		const auto near_opposite = la::rotation_between(from, la::make_vec(-1.0, 1e-10, 0.0));
		const auto locked = la::from_euler_xyz(la::make_vec(0.5, std::numbers::pi / 2.0, -0.75));
		const auto raw = la::Quat<double>{2.0, 1.0, 3.0, 4.0};
		const auto inverse = la::try_inverse(raw);
		const auto general = la::from_euler_xyz(la::make_vec(0.2, -0.6, 0.3));
		if (!opposite || !near_opposite || !locked || !inverse || !general)
		{
			return false;
		}
		const auto angles = la::to_euler_xyz(*locked);
		const auto recovered = la::from_euler_xyz(angles);
		const auto negative = la::UnitQuat<double>::from_quat(-locked->raw());
		const auto product = la::hamilton_product(raw, *inverse);
		const auto axis_rotation = la::axis_angle(*opposite);
		const auto actual = la::rotate(*general, from);
#ifdef ALMOND_MATH_TEST_GLM
		const auto reference = glm::dquat{glm::dvec3(0.2, -0.6, 0.3)} * glm::dvec3(1.0, 0.0, 0.0);
		if (std::abs(reference.x - actual.at({0})) > 1e-14 || std::abs(reference.z - actual.at({2})) > 1e-14)
		{
			return false;
		}
#endif
#ifdef ALMOND_MATH_TEST_IMATH
		const Imath::Eulerd imath_angles{0.2, -0.6, 0.3, Imath::Eulerd::XYZ};
		const auto imath_reference = Imath::V3d(1, 0, 0) * imath_angles.toMatrix33();
		if (std::abs(imath_reference.x - actual.at({0})) > 1e-14 ||
		    std::abs(imath_reference.z - actual.at({2})) > 1e-14)
		{
			return false;
		}
#endif
#ifdef ALMOND_MATH_TEST_RTM
		const auto q = general->raw();
		const auto xyz = q.imaginary();
		const auto rtm_q = rtm::quat_set(static_cast<float>(xyz.at({0})), static_cast<float>(xyz.at({1})),
		                                 static_cast<float>(xyz.at({2})), static_cast<float>(q.real()));
		const auto rtm_reference = rtm::quat_mul_vector3(rtm::vector_set(1.0F, 0.0F, 0.0F, 0.0F), rtm_q);
		if (std::abs(rtm::vector_get_x(rtm_reference) - actual.at({0})) > 1e-6 ||
		    std::abs(rtm::vector_get_z(rtm_reference) - actual.at({2})) > 1e-6)
		{
			return false;
		}
#endif
		return la::distance(la::rotate(*opposite, from), to) < 1e-15 &&
		       la::distance(la::rotate(*near_opposite, from), la::make_vec(-1.0, 1e-10, 0.0)) < 1e-15 &&
		       axis_rotation.radians == std::numbers::pi && std::abs(la::dot(axis_rotation.axis, from)) < 1e-15 &&
		       recovered && negative && la::same_rotation(*locked, *recovered, 1e-14) &&
		       la::same_rotation(*locked, *negative, 1e-14) && angles.at({2}) == 0.0 &&
		       std::abs(product.real() - 1.0) < 1e-15 && la::length(product.imaginary()) < 1e-15 &&
		       std::abs(la::length(actual) - 1.0) < 1e-15;
	}
	auto rotation_interpolation() -> bool
	{
		namespace la = math::linalg;
		const auto x = la::make_vec(1.0, 0.0, 0.0);
		const auto z = la::make_vec(0.0, 0.0, 1.0);
		const auto prev = *la::UnitQuat<double>::from_axis_angle(z, -0.5);
		const auto a = la::UnitQuat<double>::identity();
		const auto b = *la::UnitQuat<double>::from_axis_angle(z, 0.5);
		const auto next = *la::UnitQuat<double>::from_axis_angle(z, 1.0);
		const auto negative = *la::UnitQuat<double>::from_quat(-b.raw());
		const auto begin = la::squad(prev, a, b, next, 0.0);
		const auto end = la::squad(prev, a, b, next, 1.0);
		const auto middle = la::squad(prev, a, b, next, 0.5);
		const auto flipped_middle = la::squad(prev, a, negative, next, 0.5);
		const auto nlerp = la::nlerp(a, negative, 0.5);
		const auto small = la::make_vec(1e-16, 1e-17, -2e-16);
		const auto small_rotation = la::exp_rotation(small);
		const auto pi_rotation = la::exp_rotation(math::scale(z, std::numbers::pi));
		const auto expected = la::make_vec(std::cos(0.25), std::sin(0.25), 0.0);
		return begin && end && middle && flipped_middle && nlerp && small_rotation && pi_rotation &&
		       la::same_rotation(a, *begin, 1e-15) && la::same_rotation(b, *end, 1e-15) &&
		       la::same_rotation(*middle, *flipped_middle, 1e-15) &&
		       la::distance(la::rotate(*middle, x), expected) < 1e-14 &&
		       la::distance(la::rotate(*nlerp, x), expected) < 1e-14 &&
		       la::distance(la::log_rotation(*small_rotation), small) < 1e-28 &&
		       la::distance(la::log_rotation(*pi_rotation), math::scale(z, std::numbers::pi)) < 1e-14;
	}
} // namespace

auto almond::math::tests::numerical() -> bool
{
	math::Scalar<float> a;
	a.at({}) = 1.0F + std::ldexp(1.0F, -13);
	const auto b = 1.0F - std::ldexp(1.0F, -13);
	const auto fused = num::fma(a, b, -1.0F);
	if (fused.at({}) != -std::ldexp(1.0F, -26) || num::fma(2.0, 3.0, 4.0) != 10.0)
	{
		std::fputs("Rank-generic arithmetic failed.\n", stderr);
		return false;
	}
	if (!elementary())
	{
		std::fputs("Rank-generic elementary functions failed.\n", stderr);
		return false;
	}
	if (!ranges())
	{
		std::fputs("Rank-generic range operations failed.\n", stderr);
		return false;
	}
	if (!checked_domains())
	{
		std::fputs("Checked numerical domains failed.\n", stderr);
		return false;
	}
	if (!reciprocal_roots())
	{
		std::fputs("Reciprocal square root checks failed.\n", stderr);
		return false;
	}
	if (!masks())
	{
		std::fputs("Rank-generic masks failed.\n", stderr);
		return false;
	}
	if (!reductions())
	{
		std::fputs("Rank-generic predicate and reduction checks failed.\n", stderr);
		return false;
	}
	if (!integer_sizes())
	{
		std::fputs("Checked integral sizes failed.\n", stderr);
		return false;
	}
	if (!coefficient_exchange())
	{
		std::fputs("Logical coefficient exchange failed.\n", stderr);
		return false;
	}
	if (!tensor_view())
	{
		std::fputs("Checked tensor view failed.\n", stderr);
		return false;
	}
	if (!matrix_utilities())
	{
		std::fputs("Typed matrix utilities failed.\n", stderr);
		return false;
	}
	if (!small_solve())
	{
		std::fputs("Checked small system solve failed.\n", stderr);
		return false;
	}
	if (!covariance())
	{
		std::fputs("Covariance transport and principal axes failed.\n", stderr);
		return false;
	}
	if (!vector_metrics())
	{
		std::fputs("Vector metrics and basis failed.\n", stderr);
		return false;
	}
	if (!rotations())
	{
		std::fputs("Quaternion rotation utilities failed.\n", stderr);
		return false;
	}
	if (!rotation_interpolation())
	{
		std::fputs("Rotation interpolation failed.\n", stderr);
		return false;
	}
	return true;
}
