#include <concepts>

#include "almond/math/linalg.hpp"

namespace
{
	struct Object;
	struct World;
	using Source = almond::math::VectorSpace<3, Object>;
	using Target = almond::math::VectorSpace<2, World>;
	using Vector = almond::math::linalg::Vec<float, 3, Object>;
	using Map = almond::math::linalg::LinearMap<Source, Target, float>;

	static_assert(std::same_as<Vector, almond::math::Element<Source, float>>);
	static_assert(std::same_as<Map::space_type, almond::math::linalg::HomSpace<Source, Target>>);
	static_assert(std::same_as<decltype(almond::math::linalg::apply(Map{}, Vector{})),
	                           almond::math::linalg::Vec<float, 2, World>>);
	template <typename T>
	constexpr auto graphics_arithmetic() -> bool
	{
		using namespace almond::math::linalg;
		static_assert(std::same_as<Vec2<T>, Vec<T, 2>>);
		static_assert(std::same_as<Vec3<T>, Vec<T, 3>>);
		static_assert(std::same_as<Vec4<T>, Vec<T, 4>>);
		static_assert(std::same_as<typename Mat2<T>::shape_type, almond::math::Shape<2, 2>>);
		static_assert(std::same_as<typename Mat3<T>::shape_type, almond::math::Shape<3, 3>>);
		static_assert(std::same_as<typename Mat4<T>::shape_type, almond::math::Shape<4, 4>>);
		Mat<2, 3, T> rectangular;
		rectangular(1, 2) = T{3};
		const auto transposed = transpose(rectangular);
		static_assert(std::same_as<decltype(transposed), const Mat<3, 2, T>>);
		Mat2<T> square;
		square(0, 1) = T{2};
		square(1, 0) = T{3};
		const auto x_axis = make_vec(T{1}, T{0}, T{0});
		const auto y_axis = make_vec(T{0}, T{1}, T{0});
		const auto z_axis = make_vec(T{0}, T{0}, T{1});
		const auto components = hadamard(x_axis + y_axis, x_axis);
		const auto difference = components - y_axis;
		constexpr auto expected_determinant = T{-6};
		constexpr auto expected_square = T{9};
		return transposed(2, 1) == T{3} && determinant(square) == expected_determinant &&
		       hadamard(square, square)(1, 0) == expected_square && dot(difference, y_axis) == T{-1} &&
		       dot(cross(x_axis, y_axis), z_axis) == T{1};
	}

	static_assert(graphics_arithmetic<float>());
	static_assert(graphics_arithmetic<double>());
} // namespace
