#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>
#include <utility>

#include "almond/math/core/coefficient_traits.hpp"
#include "almond/math/core/coefficients.hpp"
#include "almond/math/core/element.hpp"
#include "almond/math/core/shape.hpp"
#include "almond/math/core/space.hpp"
#include "almond/math/tensor.hpp"

namespace
{
	struct RectangularSpace {};
	struct RankZeroSpace {};
	struct RankThreeSpace {};
} // namespace

template <>
struct almond::math::space_traits<RectangularSpace>
{
	using shape_type = Shape<2, 3>;
	static constexpr std::size_t dimension = shape_type::size;
};

template <>
struct almond::math::space_traits<RankZeroSpace>
{
	using shape_type = Shape<>;
};

template <>
struct almond::math::space_traits<RankThreeSpace>
{
	using shape_type = Shape<2, 3, 4>;
};

namespace
{
	using almond::math::Shape;

	template <std::size_t... Extents>
	concept HasShape = requires { typename Shape<Extents...>; };

	constexpr auto max_extent = std::numeric_limits<std::size_t>::max();
	constexpr std::size_t rectangular_size = 6;

	static_assert(Shape<>::rank == 0 && Shape<>::size == 1 && Shape<>::extents.empty());
	static_assert(almond::math::Index<0>{}.empty());
	static_assert(Shape<4>::rank == 1);
	static_assert(Shape<4>::size == 4);
	static_assert(Shape<4>::extents == std::array<std::size_t, 1>{4});
	static_assert(Shape<2, 3>::rank == 2);
	static_assert(Shape<2, 3>::size == rectangular_size);
	static_assert(Shape<2, 3>::extents == std::array<std::size_t, 2>{2, 3});
	static_assert(Shape<2, 3, 4>::rank == 3 && Shape<2, 3, 4>::size == 24);
	static_assert(Shape<2, 3, 4, 5>::rank == 4 && Shape<2, 3, 4, 5>::size == 120);
	static_assert(Shape<max_extent, 1>::size == max_extent);
	static_assert(Shape<2, max_extent / 2, 1>::size == max_extent - 1);
	static_assert(!HasShape<0>);
	static_assert(!HasShape<0, 3>);
	static_assert(!HasShape<3, 0>);
	static_assert(!HasShape<1, 2, 0, 4>);
	static_assert(!HasShape<max_extent, 2>);
	static_assert(!HasShape<2, max_extent>);
	static_assert(!HasShape<2, max_extent / 2, 2>);

	using almond::math::coefficient_traits;
	using almond::math::Coefficients;

	template <typename T>
	concept HasCoefficients = requires { typename Coefficients<T, Shape<2>>; };

	template <typename T>
	concept HasVectorIndex = requires(T& value) { value[0]; };

	template <typename T>
	concept HasMatrixIndex = requires(T& value) { value(0, 0); };

	using PackedVector = Coefficients<float, Shape<2>, almond::math::layout::packed>;
	using PackedMatrix = Coefficients<double, Shape<2, 3>>;

	static_assert(std::same_as<decltype(coefficient_traits<float>::zero()), float>);
	static_assert(std::same_as<decltype(coefficient_traits<double>::one()), double>);
	static_assert(coefficient_traits<float>::zero() == 0.0F && coefficient_traits<float>::one() == 1.0F);
	static_assert(coefficient_traits<double>::zero() == 0.0 && coefficient_traits<double>::one() == 1.0);
	static_assert(HasCoefficients<int>);
	static_assert(!HasCoefficients<bool>);
	static_assert(HasVectorIndex<PackedVector> && !HasMatrixIndex<PackedVector>);
	static_assert(HasMatrixIndex<PackedMatrix> && !HasVectorIndex<PackedMatrix>);
	// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
	static_assert(std::same_as<decltype(std::declval<PackedVector&>()[0]), float&>);
	static_assert(std::same_as<decltype(std::declval<const PackedVector&>()[0]), const float&>);
	// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
	static_assert(std::same_as<decltype(std::declval<PackedMatrix&>()(0, 0)), double&>);
	static_assert(std::same_as<decltype(std::declval<const PackedMatrix&>()(0, 0)), const double&>);
	static_assert(std::same_as<decltype(std::declval<PackedMatrix&>().data()), double*>);
	static_assert(std::same_as<decltype(std::declval<const PackedMatrix&>().data()), const double*>);

	constexpr auto vector_access() -> bool
	{
		PackedVector vector;
		const auto& view = vector;
		constexpr auto value = 2.0F;
		const auto buffer = std::span{view.data(), Shape<2>::size};
		if (!std::ranges::equal(buffer, std::array<float, 2>{}))
		{
			return false;
		}
		// Exercise the vector's indexed API with a valid index.
		// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		vector[1] = value;
		return view[1] == value && buffer.back() == value;
		// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
	}

	constexpr auto matrix_storage() -> bool
	{
		using MatrixShape = Shape<2, 3>;
		PackedMatrix matrix;
		const auto& view = matrix;
		const auto buffer = std::span{view.data(), MatrixShape::size};
		if (!std::ranges::equal(buffer, std::array<double, MatrixShape::size>{}))
		{
			return false;
		}
		constexpr std::array rows{std::array{1.0, 2.0, 3.0}, std::array{4.0, 5.0, 6.0}};
		for (std::size_t row = 0; row < rows.size(); ++row)
		{
			for (std::size_t col = 0; col < rows.front().size(); ++col)
			{
				matrix(row, col) = rows.at(row).at(col);
			}
		}
		auto copy = matrix;
		copy(1, 2) = 0.0;
		constexpr std::array packed{1.0, 4.0, 2.0, 5.0, 3.0, 6.0};
		return view(1, 2) == rows.back().back() && copy(1, 2) == 0.0 && std::ranges::equal(buffer, packed);
	}

	static_assert(vector_access());
	static_assert(matrix_storage());

	constexpr auto rank_generic_access() -> bool
	{
		almond::math::Element<RankZeroSpace, float> scalar;
		almond::math::Element<RankThreeSpace, double> tensor;
		const auto& const_scalar = scalar;
		const auto& const_tensor = tensor;
		static_assert(std::same_as<decltype(const_scalar.at({})), const float&>);
		static_assert(std::same_as<decltype(const_tensor.at({1, 0, 2})), const double&>);
		scalar.at({}) = 2.0F;
		tensor.at({1, 0, 2}) = 7.0;
		const auto packed = std::span<const double, 24>{const_tensor.coefficients().data(), 24};
		return const_scalar.coefficients().at({}) == 2.0F && const_tensor.at({1, 0, 2}) == 7.0 &&
		       packed.subspan<13, 1>().front() == 7.0 && const_tensor.at({0, 1, 2}) == 0.0;
	}

	static_assert(rank_generic_access());

	using Scalar = almond::math::Scalar<>;
	using Tensor = almond::math::Tensor<double, Shape<2, 1, 3>>;
	struct TensorTag {};
	using TaggedTensor = almond::math::Tensor<double, Shape<2, 1, 3>, TensorTag>;
	static_assert(std::same_as<Scalar::shape_type, Shape<>>);
	static_assert(std::same_as<Tensor::shape_type, TaggedTensor::shape_type>);
	static_assert(!std::convertible_to<Tensor, TaggedTensor>);
	static_assert(!std::convertible_to<Scalar, float>);

	struct WorldTag {};
	struct ViewTag {};
	using WorldSpace = almond::math::VectorSpace<3, WorldTag>;
	using ViewSpace = almond::math::VectorSpace<3, ViewTag>;
	using WorldVector = almond::math::Element<WorldSpace, float>;
	using ViewVector = almond::math::Element<ViewSpace, float>;
	using RectangularElement = almond::math::Element<RectangularSpace, double>;

	static_assert(almond::math::space_traits<WorldSpace>::dimension == 3);
	static_assert(almond::math::space_traits<RectangularSpace>::dimension == rectangular_size);
	static_assert(std::same_as<WorldVector::space_type, WorldSpace>);
	static_assert(std::same_as<WorldVector::coefficient_type, float>);
	static_assert(std::same_as<WorldVector::shape_type, Shape<3>>);
	static_assert(std::same_as<decltype(std::declval<WorldVector&>().coefficients()), Coefficients<float, Shape<3>>&>);
	static_assert(std::same_as<decltype(std::declval<const WorldVector&>().coefficients()),
	                           const Coefficients<float, Shape<3>>&>);
	static_assert(std::same_as<WorldVector::shape_type, ViewVector::shape_type>);
	static_assert(!std::same_as<WorldVector, ViewVector>);
	static_assert(!std::convertible_to<WorldVector, ViewVector>);
	static_assert(!std::convertible_to<ViewVector, WorldVector>);
	static_assert(HasVectorIndex<WorldVector> && !HasMatrixIndex<WorldVector>);
	static_assert(HasMatrixIndex<RectangularElement> && !HasVectorIndex<RectangularElement>);

	constexpr auto element_access() -> bool
	{
		WorldVector vector;
		const auto& vector_view = vector;
		constexpr auto value = 2.0F;
		// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		vector[0] = value;

		RectangularElement matrix;
		const auto& matrix_view = matrix;
		matrix(0, 1) = 1.0;

		// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		return vector_view.coefficients()[0] == value && vector_view[1] == 0.0F && matrix_view(0, 1) == 1.0 &&
		       matrix_view.coefficients()(1, 0) == 0.0;
	}

	static_assert(element_access());

	template <typename Left, typename Right>
	concept CanAdd = requires(const Left& lhs, const Right& rhs) { lhs + rhs; };

	template <typename Value, typename Scalar>
	concept CanScale = requires(const Value& value, Scalar factor) { scale(value, factor); };

	using DoubleVector = almond::math::Element<WorldSpace, double>;

	static_assert(!CanAdd<WorldVector, ViewVector>);
	static_assert(!CanAdd<WorldVector, DoubleVector>);
	static_assert(!CanAdd<DoubleVector, WorldVector>);
	static_assert(!CanScale<WorldVector, double>);
	static_assert(!CanScale<DoubleVector, float>);
	static_assert(!CanScale<WorldVector, int>);

	template <typename T>
	constexpr auto vector_arithmetic() -> bool
	{
		using Vector = almond::math::Element<WorldSpace, T>;
		static_assert(std::same_as<decltype(std::declval<Vector>() + std::declval<Vector>()), Vector>);
		static_assert(std::same_as<decltype(scale(std::declval<Vector>(), std::declval<T>())), Vector>);

		Vector lhs;
		Vector rhs;
		constexpr std::array first{T{1}, T{2}, T{3}};
		constexpr std::array second{T{3}, T{1}, T{0}};
		std::ranges::copy(first, lhs.coefficients().data());
		std::ranges::copy(second, rhs.coefficients().data());

		const auto sum = lhs + rhs;
		const auto result = scale(sum, T{2});
		const auto sum_coefficients = std::span{sum.coefficients().data(), first.size()};
		const auto scaled_coefficients = std::span{result.coefficients().data(), first.size()};
		constexpr std::array expected_sum{T{4}, T{3}, T{3}};
		constexpr std::array expected_scaled{T{8}, T{6}, T{6}};
		return std::ranges::equal(sum_coefficients, expected_sum) &&
		       std::ranges::equal(scaled_coefficients, expected_scaled);
	}

	constexpr auto matrix_arithmetic() -> bool
	{
		RectangularElement lhs;
		RectangularElement rhs;
		constexpr std::array first{0.0, 2.0, 1.0, 0.0, 0.0, 0.0};
		constexpr std::array second{0.0, 0.0, 3.0, 0.0, 0.0, -2.0};
		std::ranges::copy(first, lhs.coefficients().data());
		std::ranges::copy(second, rhs.coefficients().data());

		constexpr auto factor = 2.0;
		const auto result = scale(lhs + rhs, factor);
		const auto buffer = std::span{result.coefficients().data(), RectangularElement::shape_type::size};
		constexpr std::array expected{0.0, 4.0, 8.0, 0.0, 0.0, -4.0};
		return std::ranges::equal(buffer, expected);
	}

	static_assert(vector_arithmetic<float>());
	static_assert(vector_arithmetic<double>());
	static_assert(matrix_arithmetic());
} // namespace
