#include <array>
#include <concepts>
#include <span>
#include <tuple>

#include "almond/math/calculus/jet.hpp"
#include "almond/math/calculus/taylor.hpp"
#include "almond/math/core/conversion.hpp"
#include "almond/math/linalg/matrix.hpp"
#include "almond/math/linalg/quaternion.hpp"
#include "almond/math/linalg/vector.hpp"
#include "almond/math/numbers/arithmetic.hpp"
#include "almond/math/numeric.hpp"
#include "almond/math/storage/strided_span.hpp"
#include "almond/math/tensor.hpp"
#include "cases/numerical_cost.hpp"

namespace
{
	struct ThrowingCopy
	{
		ThrowingCopy() noexcept = default;
		ThrowingCopy(const ThrowingCopy&) noexcept(false) {}
		auto operator=(const ThrowingCopy&) noexcept(false) -> ThrowingCopy&
		{
			return *this;
		}
	};
} // namespace
template <>
struct almond::math::coefficient_traits<ThrowingCopy>
{
	using storage_type = ThrowingCopy;
	using compute_type = double;
	static constexpr bool smooth = true;
};

namespace
{
	using namespace almond::math;
	struct World;
	struct Camera;
	using V = linalg::Vec3<float, World>;
	using J = calculus::Jet<double>;
	template <class T>
	concept Ownable = requires { typename Element<VectorSpace<3>, T>; };
	template <class T>
	concept MultiSeed = requires { typename numbers::MultiJet<T, 2>; };
	template <class T>
	concept CheckedNumber = requires(T x) { numbers::checked_result(x); };
	template <class T>
	concept ViewSum = requires(StridedSpan<T> x) { numeric::sum_as<double>(x); };
	template <class T>
	concept PackedCopy = requires(const T& x) { detail::packed_coefficient(x, 0); };
	using ThrowingDual = numbers::Extension<ThrowingCopy, 0>;
	static_assert(!Ownable<ThrowingCopy> && !Ownable<ThrowingDual> && !MultiSeed<ThrowingCopy>);
	static_assert(!CheckedNumber<ThrowingCopy> && !PackedCopy<ThrowingCopy> && !numbers::FirstOrder<ThrowingDual>);
	static_assert(!std::is_nothrow_constructible_v<ThrowingDual, ThrowingCopy> && !ViewSum<ThrowingCopy>);
	static_assert(std::same_as<decltype(std::declval<StridedSpan<ThrowingCopy>>().at({0})), ThrowingCopy&>);
	static_assert(Ownable<J> && MultiSeed<float> && CheckedNumber<J> && ViewSum<float> && PackedCopy<J>);

	template <class L, class R>
	concept HasDot = requires(L l, R r) { linalg::dot(l, r); };

	static_assert(sizeof(V) == 3 * sizeof(float) && alignof(V) == alignof(float));
	static_assert(sizeof(Tensor<double, Shape<2, 3, 4>>) == 24 * sizeof(double));
	static_assert(std::same_as<J, numbers::Dual<double>> && sizeof(J) == 2 * sizeof(double));
	static_assert(std::same_as<coefficient_traits<float>::storage_type, float>);
	static_assert(!HasDot<V, linalg::Vec3<float, Camera>> && !HasDot<V, linalg::Vec3<double, World>>);
	static_assert(!HasDot<linalg::Vec3<J>, linalg::Vec3<J>>);
	static_assert(std::same_as<decltype(linalg::dot(V{}, V{})), float>);
	static_assert(std::same_as<decltype(numeric::sum(V{})), float>);

	constexpr auto baseline() -> bool
	{
		constexpr auto v = linalg::make_vec(1.f, 2.f, 3.f);
		constexpr std::array values{1.f, -99.f, 2.f, -99.f, 3.f};
		auto view = StridedSpan<const float>::make(std::span{values}, 3, 2);
		constexpr J x{3., 1.};
		return view && numeric::sum(*view) == 6.f && linalg::dot(v, v) == 14.f && (x * x).imaginary == 6.;
	}
	static_assert(baseline());
	static_assert(detail::StorageCoefficient<std::int32_t> && !AdditiveCoefficient<std::int32_t>);
	static_assert(detail::StorageCoefficient<std::uint32_t> && !detail::ValueCoefficient<std::uint32_t>);
	static_assert(OrderedCoefficient<double> && CommutativeCoefficient<float> && DivisibleCoefficient<float>);
	static_assert(CommutativeCoefficient<numbers::Complex<>> && !OrderedCoefficient<numbers::Complex<>>);
	static_assert(CommutativeCoefficient<J> && !OrderedCoefficient<J>);
	static_assert(CommutativeCoefficient<numbers::SplitComplex<>>);
	static_assert(MultiplicativeCoefficient<linalg::Quat<float>> && !CommutativeCoefficient<linalg::Quat<float>>);
	static_assert(sizeof(calculus::Taylor<double, 4>) == 5 * sizeof(double));
	static_assert(detail::ValueCoefficient<calculus::Taylor<double, 4>>);

	template <class X>
	constexpr bool conversion()
	{
		const auto mapped = numeric::map_coefficients(X{},
		                                              [](float x, std::size_t i)
		                                              {
														  return double(x) + static_cast<double>(i);
													  });
		static_assert(std::same_as<decltype(mapped), const Element<typename X::space_type, double>>);
		std::size_t n = 0;
		bool ok = true;
		detail::visit_indices(X::shape_type::extents,
		                      [&](auto idx)
		                      {
								  return ok = mapped.at(idx) == static_cast<double>(n++);
							  });
		return ok && n == X::shape_type::size;
	}
	static_assert(conversion<Scalar<float, World>>() && conversion<V>() && conversion<linalg::Mat<2, 3, float>>() &&
	              conversion<Tensor<float, Shape<2, 3, 4>, World>>());
	static_assert(numeric::map_coefficients(2.f,
	                                        [](float x, std::size_t)
	                                        {
												return double(x);
											}) == 2.);
	constexpr bool first_failure()
	{
		Tensor<float, Shape<2, 3, 4>> x;
		x.at({0, 1, 0}) = x.at({1, 0, 0}) = 1;
		std::size_t calls{};
		auto r = numeric::try_map_coefficients(x,
		                                       [&](float v, std::size_t) -> std::expected<double, NumericError>
		                                       {
												   ++calls;
												   if (v != 0)
													   return std::unexpected(NumericError::out_of_range);
												   return v;
											   });
		return !r && r.error().index == Index<3>{0, 1, 0} && calls == 5;
	}
	static_assert(first_failure());
	static_assert(std::same_as<compute_t<float>, float> && std::same_as<accumulator_t<double>, double>);
	static_assert(AccumulatesInto<float, double> && !AccumulatesInto<double, float>);
	static_assert(!ComputeCoefficient<std::int32_t> && !AccumulatesInto<J, float>);
	constexpr auto cancelled = std::apply(
		[](auto... x)
		{
			return linalg::make_vec(x...);
		},
		tests::numerical::cancellation);
	constexpr auto ones = linalg::make_vec(1.f, 1.f, 1.f);
	static_assert(numeric::sum(cancelled) == 0.f && numeric::sum_as<float>(cancelled) == 0.f);
	static_assert(numeric::sum_as<double>(cancelled) == 1.);
	static_assert(linalg::dot(cancelled, ones) == 0.f && numeric::dot_as<double>(cancelled, ones) == 1.);
} // namespace
