#include "almond/math/spectral/fft/plan.hpp"
#include "cases/fourier.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	auto tensor_fft() -> bool
	{
		using namespace cases::fourier;
		using Pair = C<double>;
		using P = Plan<double, 4>;
		using L = Layout<double, 4>;
		using A = TensorView<const Pair, 4>;
		using B = TensorView<Pair, 4>;
		constexpr Index<4> shape{3, 2, 7, 2}, strides{2, 48, 6, 96}, transposed{32, 15, 2, 100};
		constexpr Index<2> axes{2, 0};
		for (auto sign : signs)
			for (auto norm : norms)
			{
				auto l = L::make(shape, axes, {Transform::c2c, sign, norm, storage::Placement::allow_exact}).value();
				auto plan = P::make(l).value();
				std::vector<Pair> work(l.scratch_size());
				std::array<Pair, 200> a, b;
				a.fill(Pair{1234.});
				b.fill(Pair{6789.});
				auto x = B::make(std::span{a}, shape, strides).value();
				auto src = A::make(std::span<const Pair>{a}, shape, strides).value();
				auto out = B::make(std::span{b}, shape, transposed).value();
				auto expected = b, overwritten = a;
				auto y = B::make(std::span{expected}, shape, transposed).value();
				auto z = B::make(std::span{overwritten}, shape, strides).value();
				for (std::size_t batch = 0; batch < 2; batch++)
					for (std::size_t channel = 0; channel < 2; channel++)
					{
						for (std::size_t i = 0; i < 3; i++)
							for (std::size_t j = 0; j < 7; j++)
								x.at({i, batch, j, channel}) =
									Pair{double(i + j + channel), double(batch + j) - double(i)};
						for (std::size_t k = 0; k < 3; k++)
							for (std::size_t m = 0; m < 7; m++)
							{
								Pair sum{};
								for (std::size_t i = 0; i < 3; i++)
									for (std::size_t j = 0; j < 7; j++)
									{
										double t = (sign == Direction::forward ? -2 : 2) * std::numbers::pi *
										           (double(k * i) / 3 + double(m * j) / 7);
										sum = sum + x.at({i, batch, j, channel}) * Pair{std::cos(t), std::sin(t)};
									}
								y.at({k, batch, m, channel}) = z.at({k, batch, m, channel}) =
									sum * factor(21, sign, norm);
							}
					}
				const auto before = a;
				if (!plan.execute(src, out, work) || a != before || !plan.execute(src, x, work))
					return false;
				for (std::size_t i = 0; i < a.size(); i++)
					if (!close(a[i], overwritten[i]) || !close(b[i], expected[i]))
						return false;
			}
		constexpr Index<4> empty{3, 2, 7, 0};
		auto skipped = P::make(*L::make(empty, axes)).value();
		return skipped
		    .execute(*A::make(std::span<const Pair>{}, empty, strides), *B::make(std::span<Pair>{}, empty, strides), {})
		    .has_value();
	}
} // namespace almond::math::tests
