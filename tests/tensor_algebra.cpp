#include <concepts>

#include "almond/math/tensor/graded.hpp"
#include "almond/math/tensor/power.hpp"
#include "almond/math/tensor/product.hpp"
namespace
{
	using namespace almond::math;
	struct World;
	struct Camera;
	using V = VectorSpace<3, World>;
	using W = VectorSpace<3, Camera>;
	using X = VectorSpace<2>;
	using Z = VectorSpace<4>;
	template <typename A, typename B>
	concept Addable = requires(A a, B b) { a + b; };
	using Covariance = tensor::Value<float, V, V>;
	using Map = tensor::Value<float, V, dual_t<V>>;
	using Form = tensor::Value<float, dual_t<V>, dual_t<V>>;
	static_assert(!Addable<Covariance, Map> && !Addable<Form, Covariance> && !Addable<Map, Form>);
	static_assert(!Addable<Map, tensor::Value<float, W, dual_t<V>>>);
	static_assert(std::same_as<dual_t<Covariance::space_type>, Form::space_type>);
	static_assert(std::same_as<dual_t<Map::space_type>, TensorProduct<dual_t<V>, V>>);
	static_assert(std::same_as<TensorProduct<TensorProduct<X, V>, Z>, TensorProduct<X, TensorProduct<V, Z>>>);
	static_assert(std::same_as<space_traits<TensorProduct<X, V, Z>>::shape_type, Shape<2, 3, 4>>);
	static_assert(std::same_as<space_traits<TensorProduct<>>::shape_type, Shape<>>);
	static_assert(std::same_as<TensorProduct<TensorProduct<>, X, V>, TensorProduct<X, V>>);

	constexpr auto bind_shape() -> bool
	{
		Tensor<float, Shape<2, 3, 4>> data;
		data.at({1, 2, 3}) = 8;
		auto owned = tensor::bind<X, V, Z>(data);
		auto borrowed = tensor::borrow<X, V, Z>(data);
		borrowed.at({1, 2, 3}) = 2;
		return tensor::view(owned).at({1, 2, 3}) == 8 && data.at({1, 2, 3}) == 2;
	}
	static_assert(bind_shape());

	constexpr auto words() -> bool
	{
		tensor::Power<V, 2> a, b;
		a(0, 1) = 1;
		b(0, 2) = 1;
		const auto ab = tensor::product(a, b);
		const auto ba = tensor::product(b, a);
		static_assert(std::same_as<decltype(ab), const tensor::Power<V, 4>>);
		for (std::size_t i = 0; i < 81; ++i)
		{
			const auto word = *logical_index<Shape<3, 3, 3, 3>>(i);
			if (ab.at(word) != (word == Index<4>{0, 1, 0, 2} ? 1.f : 0.f) ||
			    ba.at(word) != (word == Index<4>{0, 2, 0, 1} ? 1.f : 0.f))
				return false;
		}
		tensor::Power<V, 1> e;
		e[0] = 1;
		const tensor::Power<V, 0> one = tensor::unit<float>();
		return tensor::product(e, e)(0, 0) == 1 && tensor::product(a, one)(0, 1) == 1 &&
		       tensor::product(one, b)(0, 2) == 1;
	}
	static_assert(words());

	template <std::size_t K>
	concept HasSeries = requires { typename tensor::Graded<V, K>; };
	static_assert(!HasSeries<std::numeric_limits<std::size_t>::max()>);
	constexpr auto series() -> bool
	{
		tensor::Graded<V, 1> a, b;
		a.get<0>() = tensor::unit<float>();
		b.get<0>() = tensor::unit<float>();
		a.get<1>()[0] = 1;
		b.get<1>()[1] = 1;
		const auto sum = a + b;
		const auto full = tensor::product(a, b);
		const auto linear = tensor::truncated_product<1>(a, b);
		const auto scalar = tensor::truncated_product<0>(a, b);
		const auto square = tensor::product(a, a);
		return sum.get<0>().at({}) == 2 && full.degree == 2 && full.get<2>()(0, 1) == 1 && full.get<2>()(1, 0) == 0 &&
		       full.get<1>()[0] == 1 && full.get<1>()[1] == 1 && linear.degree == 1 && linear.get<1>()[1] == 1 &&
		       scalar.degree == 0 && scalar.get<0>().at({}) == 1 && square.get<1>()[0] == 2;
	}
	static_assert(series());
} // namespace
