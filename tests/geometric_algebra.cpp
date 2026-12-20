#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <span>

#include "almond/math/ga/models.hpp"
#include "almond/math/ga/multivector.hpp"

namespace
{
	using almond::math::algebra_traits;
	using almond::math::Element;
	using almond::math::Shape;
	using almond::math::VectorSpace;
	using almond::math::ga::CliffordSpace;
	using almond::math::ga::DiagonalMetric;
	using almond::math::ga::embed_vector;
	using almond::math::ga::geometric_product;
	using almond::math::ga::grade;
	using almond::math::ga::Multivector;
	using almond::math::ga::vector_part;

	struct WorldTag {};
	using World = VectorSpace<3, WorldTag>;
	using PositiveMetric = DiagonalMetric<1, 1, 1>;
	using MixedMetric = DiagonalMetric<1, 1, -1>;
	using Euclidean = CliffordSpace<World, PositiveMetric>;
	using Mixed = CliffordSpace<World, MixedMetric>;
	using Algebra = algebra_traits<Euclidean>;
	using Value = Multivector<Euclidean, double>;
	using MixedValue = Multivector<Mixed, double>;
	constexpr std::size_t expected_blade_count = 8;

	template <typename Left, typename Right>
	concept Addable = requires(const Left& lhs, const Right& rhs) { lhs + rhs; };

	template <typename V, typename Metric>
	concept IsCliffordSpace = requires { typename CliffordSpace<V, Metric>; };

	template <int... Squares>
	concept IsMetric = requires { typename DiagonalMetric<Squares...>; };

	static_assert(std::same_as<Algebra::base_space, World>);
	static_assert(std::same_as<Algebra::metric_type, PositiveMetric>);
	static_assert(std::same_as<Value, Element<Euclidean, double>>);
	static_assert(std::same_as<Value::shape_type, Shape<expected_blade_count>>);
	static_assert(std::same_as<Value::shape_type, MixedValue::shape_type>);
	static_assert(!std::convertible_to<Value, MixedValue>);
	static_assert(!Addable<Value, MixedValue>);
	static_assert(!IsCliffordSpace<VectorSpace<2>, PositiveMetric>);
	static_assert(IsMetric<1, 1, 0>);
	static_assert(IsMetric<1, 1, 1, 1>);
	static_assert(!IsMetric<> && !IsMetric<1, 2, -1> && !IsMetric<-2, 0>);
	static_assert(!IsCliffordSpace<World, std::array<std::array<int, 3>, 3>>);
	static_assert(!IsCliffordSpace<World, DiagonalMetric<1, 1, 1, 1>>);
	static_assert(
		[]<std::size_t... I>(std::index_sequence<I...>)
		{
			return !IsMetric<(static_cast<void>(I), 1)...>;
		}(std::make_index_sequence<std::numeric_limits<std::size_t>::digits>{}));

	constexpr auto blade_order() -> bool
	{
		constexpr auto first_mask = Algebra::vector_mask(0);
		constexpr auto second_mask = Algebra::vector_mask(1);
		constexpr auto third_mask = Algebra::vector_mask(2);
		constexpr std::array masks{
			std::size_t{0},
			first_mask | second_mask,
			third_mask,
			first_mask | second_mask | third_mask,
		};
		constexpr std::array expected_masks{std::size_t{0}, std::size_t{3}, std::size_t{4}, std::size_t{7}};
		constexpr std::array expected{1.0, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0, 4.0};
		Value value;
		for (const auto mask : masks)
		{
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			value[mask] = expected.at(mask);
		}
		return masks == expected_masks &&
		       std::ranges::equal(std::span{value.coefficients().data(), Algebra::blade_count}, expected);
	}

	static_assert(blade_order());

	static_assert(std::same_as<Euclidean, almond::math::ga::Ega3<WorldTag>>);
	using Projective = almond::math::ga::Pga3<WorldTag>;
	using Conformal = almond::math::ga::Cga3<WorldTag>;
	static_assert(std::same_as<almond::math::ga::DenseMV<Projective>::shape_type, Shape<16>>);
	static_assert(std::same_as<almond::math::ga::DenseMV<Conformal>::shape_type, Shape<32>>);
	static_assert(std::same_as<algebra_traits<Projective>::euclidean_space, World>);
	static_assert(algebra_traits<Projective>::metric_type::entries.front() == 0);
	static_assert(algebra_traits<Conformal>::metric_type::entries.back() == -1);
	static_assert(!Addable<almond::math::ga::DenseMV<Projective>, almond::math::ga::DenseMV<Conformal>>);

	template <typename Space, typename T, std::size_t Size>
	constexpr auto value_from(const std::array<T, Size>& values) -> Element<Space, T>
	{
		static_assert(Size == Element<Space, T>::shape_type::size);
		Element<Space, T> result;
		std::ranges::copy(values, result.coefficients().data());
		return result;
	}

	template <typename Space, typename T, std::size_t Size>
	constexpr auto equals(const Element<Space, T>& value, const std::array<T, Size>& expected) -> bool
	{
		static_assert(Size == Element<Space, T>::shape_type::size);
		return std::ranges::equal(std::span{value.coefficients().data(), Size}, expected);
	}

	template <typename Cl, typename Vector>
	concept Embeddable = requires(const Vector& value) { embed_vector<Cl>(value); };

	template <std::size_t K, typename M>
	concept HasGrade = requires(const M& value) { grade<K>(value); };

	static_assert(!Embeddable<Euclidean, Element<VectorSpace<3>, double>>);
	static_assert(!HasGrade<Algebra::vector_dimension + 1, Value>);

	constexpr auto embedding_round_trip() -> bool
	{
		constexpr std::array input{7.0, 11.0, 13.0};
		constexpr std::array expected{0.0, 7.0, 11.0, 0.0, 13.0, 0.0, 0.0, 0.0};
		const auto embedded = embed_vector<Euclidean>(value_from<World>(input));
		const auto projected = vector_part(embedded);
		static_assert(std::same_as<decltype(embedded), const Value>);
		static_assert(std::same_as<decltype(projected), const Element<World, double>>);
		return equals(embedded, expected) && equals(projected, input);
	}

	constexpr auto project_vector_part() -> bool
	{
		constexpr std::array mixed_grades{3.0, 7.0, 11.0, 13.0, 17.0, 0.0, 0.0, 19.0};
		constexpr std::array expected{7.0, 11.0, 17.0};
		return equals(vector_part(value_from<Euclidean>(mixed_grades)), expected);
	}

	constexpr auto project_grade_two() -> bool
	{
		constexpr std::array scalar_and_bivector{11.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0};
		constexpr std::array expected{0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0};
		const auto projected = grade<2>(value_from<Euclidean>(scalar_and_bivector));
		static_assert(std::same_as<decltype(projected), const Value>);
		return equals(projected, expected);
	}

	static_assert(embedding_round_trip());
	static_assert(project_vector_part());
	static_assert(project_grade_two());

	template <typename Left, typename Right>
	concept HasGeometricProduct =
		requires(const Left& lhs, const Right& rhs) { geometric_product<Euclidean>(lhs, rhs); };

	static_assert(!HasGeometricProduct<Element<World, float>, Element<World, double>>);
	static_assert(!HasGeometricProduct<Element<World, float>, Element<VectorSpace<3>, float>>);

	template <typename T>
	constexpr auto generator_products() -> bool
	{
		const auto first_generator = value_from<World>(std::array{T{1}, T{0}, T{0}});
		const auto second_generator = value_from<World>(std::array{T{0}, T{1}, T{0}});
		const auto third_generator = value_from<World>(std::array{T{0}, T{0}, T{1}});
		constexpr std::array positive_norm{T{1}, T{0}, T{0}, T{0}, T{0}, T{0}, T{0}, T{0}};
		constexpr std::array negative_norm{T{-1}, T{0}, T{0}, T{0}, T{0}, T{0}, T{0}, T{0}};
		constexpr std::array forward{T{0}, T{0}, T{0}, T{1}, T{0}, T{0}, T{0}, T{0}};
		constexpr std::array reverse{T{0}, T{0}, T{0}, T{-1}, T{0}, T{0}, T{0}, T{0}};
		return equals(geometric_product<Euclidean>(third_generator, third_generator), positive_norm) &&
		       equals(geometric_product<Mixed>(third_generator, third_generator), negative_norm) &&
		       equals(geometric_product<Euclidean>(first_generator, second_generator), forward) &&
		       equals(geometric_product<Euclidean>(second_generator, first_generator), reverse);
	}

	static_assert(generator_products<float>());
	static_assert(generator_products<double>());
} // namespace
