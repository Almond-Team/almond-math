#include "almond/math/exterior/power.hpp"
#include "almond/math/fields/field.hpp"
#include "almond/math/ga/ega3.hpp"
#include "almond/math/lie/algebra.hpp"
#include "almond/math/spin/module.hpp"
#include "almond/math/tensor.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace coordinates;
		using namespace fields;
		template <class A, class B>
		concept Addable = requires(A a, B b) { fields::add(a, b); };
		template <class C, class... V>
		bool constants(const C& map, const typename C::Arguments& p, V... values)
		{
			auto check = [&](auto v)
			{
				Analytic f{map, [v](const auto&)
				           {
							   return v;
						   }};
				static_assert(FieldLike<decltype(f)>);
				return f.section(p).has_value();
			};
			return (check(values) && ...);
		}
		bool sampled()
		{
			std::array<double, 3> data{0, 1, 2};
			auto view = *StridedSpan<const double>::make(std::span<const double>{data}, 3);
			Sampled<Site::grid, double> grid{view};
			Sampled<Site::vertex, double> samples{view};
			using I = SampleId<Site::vertex>;
			auto value = samples.interpolate(std::array{I{0}, I{1}, I{2}}, std::array{0.5, 0.25, 0.25});
			data[2] = 3;
			return value == 0.75 && samples.evaluate({2}) == 3 && !samples.evaluate({3}) &&
			       !grid.difference({0}, 1., calculus::Boundary::interior, calculus::Stencil::central);
		}
	} // namespace
	bool geometric_fields()
	{
		auto c = polar<>();
		auto xy = cartesian<2>();
		using C = decltype(c);
		using U = Section<C, Tangent<C>>;
		using W = Section<C, Covector<C>>;
		using G = Section<C, spin::Spin3<double>>;
		static_assert(!Addable<U, W> && !Addable<G, G>);
		auto p = *C::Arguments::make({2}, {1});
		auto q = *C::Arguments::make({3}, {1});
		Analytic field{c, [](const auto& x)
		               {
						   return x[0] + 2 * x[1];
					   }};
		const U v{Anchor{c, p}, linalg::make_vec<double, Polar<>>(1., 2.)};
		const W w{v.anchor, linalg::euclidean_covector(v.value)};
		auto a = reframe(v, xy);
		auto b = reframe(w, xy);
		return a && b && std::abs(*fields::pair(*b, *a) - 5) < 1e-12 && fields::pair(w, v) == 5 && add(v, v) &&
		       !add(v, U{Anchor{c, q}, v.value}) && sampled() && field.evaluate(p) == 4 &&
		       constants(c, p, v.value, w.value, Tensor<double, Shape<2, 2>>{}, exterior::Form<C::Local, 2, double>{},
		                 ga::ega3::Even<double>{}, spin::Spinor<spin::Module::pauli, double>{},
		                 spin::Spin3<double>::identity(), lie::Tangent<lie::Rotation<3>, double>{});
	}
} // namespace almond::math::tests
