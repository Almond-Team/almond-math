#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <span>
#include <utility>

#include "almond/math/linalg/linear_map.hpp"
#include "almond/math/linalg/vector.hpp"

namespace
{
	using almond::math::Element;
	using almond::math::Shape;
	using almond::math::VectorSpace;
	using almond::math::linalg::apply;
	using almond::math::linalg::compose;
	using almond::math::linalg::dot;
	using almond::math::linalg::LinearMap;
	using almond::math::linalg::Vec;

	struct WorldTag {};
	struct ViewTag {};
	struct ScreenTag {};

	using World = VectorSpace<3, WorldTag>;
	using View = VectorSpace<3, ViewTag>;
	using Screen = VectorSpace<2, ScreenTag>;
	using Projection = LinearMap<World, Screen, double>;

	template <typename Space, typename T, std::size_t Size>
	constexpr auto vector(const std::array<T, Size>& values) -> Element<Space, T>
	{
		static_assert(Size == almond::math::space_traits<Space>::dimension);
		Element<Space, T> result;
		std::ranges::copy(values, result.coefficients().data());
		return result;
	}

	template <typename Space, typename T, std::size_t Size>
	constexpr auto equals(const Element<Space, T>& value, const std::array<T, Size>& expected) -> bool
	{
		static_assert(Size == almond::math::space_traits<Space>::dimension);
		return std::ranges::equal(std::span{value.coefficients().data(), Size}, expected);
	}

	template <typename Map, typename Input>
	concept Applicable = requires(const Map& map, const Input& value) { apply(map, value); };

	static_assert(std::same_as<Vec<double, 3, WorldTag>, Element<World, double>>);
	static_assert(std::same_as<Projection::shape_type, Shape<2, 3>>);
	static_assert(std::same_as<decltype(apply(std::declval<Projection>(), std::declval<Element<World, double>>())),
	                           Element<Screen, double>>);
	static_assert(!Applicable<Projection, Element<View, double>>);
	static_assert(!Applicable<Projection, Element<World, float>>);

	constexpr auto rectangular_map() -> Projection
	{
		constexpr std::array rows{std::array{1.0, 2.0, 3.0}, std::array{4.0, 5.0, 6.0}};
		Projection map;
		for (std::size_t row = 0; row < rows.size(); ++row)
		{
			for (std::size_t column = 0; column < rows.front().size(); ++column)
			{
				map(row, column) = rows.at(row).at(column);
			}
		}
		return map;
	}

	constexpr auto rectangular_application() -> bool
	{
		const auto map = rectangular_map();
		constexpr std::array first_column{1.0, 4.0};
		constexpr std::array second_column{2.0, 5.0};
		constexpr std::array third_column{3.0, 6.0};
		constexpr std::array input{7.0, 8.0, 9.0};
		constexpr std::array expected{50.0, 122.0};
		return equals(apply(map, vector<World>(std::array{1.0, 0.0, 0.0})), first_column) &&
		       equals(apply(map, vector<World>(std::array{0.0, 1.0, 0.0})), second_column) &&
		       equals(apply(map, vector<World>(std::array{0.0, 0.0, 1.0})), third_column) &&
		       equals(apply(map, vector<World>(input)), expected);
	}

	static_assert(rectangular_application());

	using SumOfScreenCoordinates = LinearMap<Screen, VectorSpace<1>, double>;
	using OtherScreen = VectorSpace<2>;

	template <typename After, typename Before>
	concept Composable = requires(const After& after, const Before& before) { compose(after, before); };

	template <typename Left, typename Right>
	concept HasDotProduct = requires(const Left& lhs, const Right& rhs) { dot(lhs, rhs); };

	static_assert(std::same_as<decltype(compose(std::declval<SumOfScreenCoordinates>(), std::declval<Projection>())),
	                           LinearMap<World, VectorSpace<1>, double>>);
	static_assert(!Composable<LinearMap<OtherScreen, VectorSpace<1>, double>, Projection>);
	static_assert(!Composable<LinearMap<Screen, VectorSpace<1>, float>, Projection>);
	static_assert(!HasDotProduct<Element<World, double>, Element<View, double>>);
	static_assert(!HasDotProduct<Element<World, float>, Element<World, double>>);
	static_assert(!HasDotProduct<Projection, Projection>);

	constexpr auto composition_order() -> bool
	{
		using Map = LinearMap<Screen, Screen, double>;
		Map shear;
		shear(0, 0) = 1.0;
		shear(0, 1) = 1.0;
		shear(1, 1) = 1.0;
		Map stretch;
		constexpr auto stretch_factor = 2.0;
		stretch(0, 0) = stretch_factor;
		stretch(1, 1) = 1.0;
		const auto input = vector<Screen>(std::array{1.0, 1.0});
		constexpr std::array stretch_after_shear{4.0, 1.0};
		constexpr std::array shear_after_stretch{3.0, 1.0};
		return equals(apply(compose(stretch, shear), input), stretch_after_shear) &&
		       equals(apply(compose(shear, stretch), input), shear_after_stretch);
	}

	constexpr auto rectangular_composition() -> bool
	{
		SumOfScreenCoordinates sum;
		sum(0, 0) = 1.0;
		sum(0, 1) = 1.0;
		const auto projection = rectangular_map();
		constexpr std::array input{7.0, 8.0, 9.0};
		constexpr std::array expected{172.0};
		return equals(apply(compose(sum, projection), vector<World>(input)), expected);
	}

	template <typename T>
	constexpr auto vector_dot() -> bool
	{
		constexpr std::array first{T{1}, T{2}, T{0}};
		constexpr std::array second{T{3}, T{4}, T{0}};
		constexpr auto expected = T{11};
		const auto lhs = vector<World>(first);
		const auto rhs = vector<World>(second);
		static_assert(std::same_as<decltype(dot(lhs, rhs)), T>);
		return dot(lhs, rhs) == expected;
	}

	static_assert(composition_order());
	static_assert(rectangular_composition());
	static_assert(vector_dot<float>());
	static_assert(vector_dot<double>());
} // namespace
