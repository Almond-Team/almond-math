#include <future>

#include "almond/math/spectral/fft/plan.hpp"
#include "cases/fourier.hpp"
#include "cases/numerical_cost.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	auto split_fft() -> bool
	{
		using namespace cases::fourier;
		using A = TensorView<const float, 2>;
		using B = TensorView<float, 2>;
		constexpr Index<2> shape{17, 7};
		constexpr auto n = shape[0] * shape[1];
		numerical::Counts counts{};
		numerical::Workspace memory{counts};
		const auto key =
			Layout<float, 2>::make(shape, Index<1>{0}, {.placement = storage::Placement::allow_exact}).value();
		const auto plan = Plan<float, 2>::make(key, memory).value();
		auto allocations = counts.allocations;
		auto worker = [&](std::size_t step)
		{
			std::array<float, n * 4> x{}, y{};
			std::vector<C<float>> work(plan.scratch_size());
			auto lane = [&](std::size_t c)
			{
				return step == 1 ? n * c : c;
			};
			auto in = [&](std::size_t c)
			{
				return A::make(std::span<const float>{x}.subspan(lane(c)), shape, {7 * step, step}).value();
			};
			auto out = [&](auto& buf, std::size_t c)
			{
				return B::make(std::span{buf}.subspan(lane(c)), shape, {7 * step, step}).value();
			};
			auto re = out(x, 0), im = out(x, 1), a = out(y, 0), b = out(y, 1);
			auto values = signal<float>(n, Direction::forward);
			for (std::size_t k = 0; k < n; k++)
			{
				re.at({k / 7, k % 7}) = values[k].real;
				im.at({k / 7, k % 7}) = values[k].imaginary;
			}
			y.fill(-89);
			auto before = y;
			if (plan.execute_split(in(0), in(1), a, a, work) || plan.execute_split(in(0), in(1), im, b, work) ||
			    y != before)
				return false;
			for (unsigned repeat = 0; repeat < 3; repeat++)
				if (!plan.execute_split(in(0), in(1), a, b, work))
					return false;
			if (!plan.execute_split(in(0), in(1), re, im, work))
				return false;
			for (std::size_t channel = 0; channel < 7; channel++)
			{
				std::array<C<float>, 17> row{}, ref{};
				for (std::size_t i = 0; i < 17; i++)
					row[i] = values[i * 7 + channel];
				if (!dft<float>(row, ref))
					return false;
				for (std::size_t i = 0; i < 17; i++)
				{
					Index<2> id{i, channel};
					if (a.at(id) != re.at(id) || b.at(id) != im.at(id) ||
					    !close(C<float>{a.at(id), b.at(id)}, ref[i], 1e-5))
						return false;
				}
			}
			if (step > 2)
				for (std::size_t k = 2; k < y.size(); k += step)
					if (y[k] != -89)
						return false;
			return true;
		};
		auto first = std::async(std::launch::async, worker, 1), second = std::async(std::launch::async, worker, 2);
		bool third = worker(4);
		return first.get() && second.get() && third && counts.allocations == allocations;
	}
} // namespace almond::math::tests
