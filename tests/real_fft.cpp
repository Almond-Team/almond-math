#include "almond/math/spectral/fft/plan.hpp"
#include "cases/fourier.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace cases::fourier;
		template <Precision T>
		auto rows(std::size_t n) -> bool
		{
			using Pair = C<T>;
			using P = Plan<T>;
			using A = TensorView<const T, 1>;
			using B = TensorView<Pair, 1>;
			using D = TensorView<const Pair, 1>;
			using E = TensorView<T, 1>;
			constexpr auto exact = storage::Placement::allow_exact;
			auto r = P::make(n, {Transform::r2c, Direction::forward, Normalization::backward, exact}).value();
			auto c = P::make(n, {Transform::c2r, Direction::inverse, Normalization::backward, exact}).value();
			auto bins = r.layout().output_shape()[0];
			std::vector<T> real(n), result(n), padded(2 * bins + 1, T{-52});
			std::vector<Pair> complex(n), full(n), half(bins), work(r.scratch_size());
			for (std::size_t i = 0; i < n; i++)
				complex[i].real = real[i] = padded[i] = T(.2 + std::sin(double(i) * .45));
			const auto view = A::make(std::span<const T>{real}, {n}, {1}).value();
			auto target = E::make(std::span{result}, {n}, {1}).value();
			auto packed = E::make(std::span{padded}, {2 * bins}, {1}).value();
			auto read = D::make(std::span<const Pair>{half}, {bins}, {1}).value();
			if (!r.execute(view, B::make(std::span{half}, {bins}, {1}).value(), work) ||
			    !P::make(n)->execute(complex, full, work) || !c.execute(read, target, work) ||
			    !r.execute_padded(packed, work))
				return false;
			for (std::size_t i = 0; i < bins; i++)
				if (!close(half[i], full[i], 1e-5) || half[i] != Pair{padded[2 * i], padded[2 * i + 1]})
					return false;
			if (!c.execute_padded(packed, work) || padded.back() != T{-52})
				return false;
			for (std::size_t i = 0; i < n; i++)
				if (std::abs(result[i] - real[i]) > 1e-5 || padded[i] != result[i])
					return false;
			auto before = result;
			half.front().imaginary = T(.01);
			if (c.execute(read, target, work) || before != result || !c.execute(read, target, work, T(.02)) ||
			    c.execute(read, target, work, T(-1)))
				return false;
			half.front().imaginary = 0;
			half.back().imaginary = 1;
			if (c.execute(read, target, work).has_value() != (n % 2 == 1 && n != 1))
				return false;
			if (n == 6 || n == 7)
			{
				auto short_row = E::make(std::span{padded}, {7}, {1}).value();
				if (r.execute_padded(short_row, work))
					return false;
			}
			return true;
		}
	} // namespace
	auto real_fft() -> bool
	{
		using namespace cases::fourier;
		for (auto n : {1uz, 6uz, 7uz, 11uz})
			if (!rows<double>(n) || !rows<float>(n))
				return false;
		using Pair = C<double>;
		using P = Plan<double, 2>;
		using L = Layout<double, 2>;
		using A = TensorView<const double, 2>;
		using B = TensorView<Pair, 2>;
		using D = TensorView<const Pair, 2>;
		using E = TensorView<double, 2>;
		constexpr Index<2> shape{5, 6}, axes{0, 1};
		auto r = P::make(*L::make(shape, axes, {Transform::r2c})).value();
		auto c = P::make(*L::make(shape, axes, {Transform::c2r, Direction::inverse})).value();
		std::array<double, 30> input{}, out{};
		input[7] = 1;
		std::array<Pair, 20> spectrum{};
		std::vector<Pair> work(r.scratch_size());
		auto stored = B::make(std::span{spectrum}, {5, 4}, {4, 1}).value();
		auto read = D::make(std::span<const Pair>{spectrum}, {5, 4}, {4, 1}).value();
		auto y = E::make(std::span{out}, shape, {6, 1}).value();
		if (!r.execute(A::make(std::span<const double>{input}, shape, {6, 1}).value(), stored, work) ||
		    !c.execute(read, y, work))
			return false;
		for (unsigned i = 0; i < 30; i++)
			if (std::abs(input[i] - out[i]) > 1e-13)
				return false;
		for (unsigned k : {0u, 3u})
		{
			if (std::abs(stored.at({1, k}).imaginary) < .1 ||
			    stored.at({4, k}) != numbers::conjugate(stored.at({1, k})))
				return false;
			out.fill(-57);
			auto before = out;
			stored.at({4, k}).real += .03;
			if (c.execute(read, y, work) || out != before)
				return false;
			stored.at({4, k}) = numbers::conjugate(stored.at({1, k}));
		}
		return true;
	}
} // namespace almond::math::tests
