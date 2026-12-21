#include "almond/math/batch/sampling.hpp"
#include "almond/math/interpolation/grid.hpp"
#include "almond/math/interpolation/piecewise.hpp"
#include "runtime_cases.hpp"
namespace
{
	using namespace almond::math;
	template <class T, class Buffer>
	auto channel(Buffer& data, std::size_t n, std::size_t step = 1, std::size_t offset = 0)
	{
		return StridedSpan<T>::make(std::span<T>{data}.subspan(offset), n, step).value();
	}
	template <class T>
	auto compact_cases() -> bool
	{
		std::array<T, 130> packed{}, result{};
		std::array<float, 130> wide{};
		for (std::size_t i = 0; i < 65; ++i)
			packed[2 * i] = numbers::narrow<T>(float(i) / 64);
		packed[64] = T::from_bits(0x7fff);
		packed[128] = T::from_bits(1);
		wide.fill(-1.f);
		for (auto n : {0u, 1u, 63u, 64u, 65u})
		{
			auto src = channel<const T>(packed, n, 2);
			if (!batch::widen(src, channel<float>(wide, n, 2)) ||
			    !batch::narrow(channel<const float>(wide, n, 2), channel<T>(result, n, 2)))
				return false;
			for (std::size_t i = 0; i < n; ++i)
			{
				if (wide[2 * i + 1] != -1 || result[2 * i + 1].bits() ||
				    std::bit_cast<unsigned>(wide[2 * i]) != std::bit_cast<unsigned>(numbers::widen(packed[2 * i])) ||
				    result[2 * i].bits() != numbers::narrow<T>(wide[2 * i]).bits())
					return false;
			}
		}
		auto plus = [](float x)
		{
			return x * 2.f + 1.f;
		};
		if (!batch::transform_compact(channel<const T>(packed, 65, 2), channel<T>(result, 65, 2), plus))
			return false;
		for (std::size_t i = 0; i < 65; ++i)
			if (result[2 * i].bits() != numbers::narrow<T>(plus(wide[2 * i])).bits())
				return false;
		union Alias
		{
			float large;
			T small;
		};
		Alias alias{.large = 42.f};
		auto floating = StridedSpan<const float>::make(std::span<const float>{&alias.large, 1}, 1).value();
		auto compact = StridedSpan<T>::make(std::span<T>{&alias.small, 1}, 1).value();
		auto conflict = batch::narrow(floating, compact);
		return !conflict && conflict.error().kind == batch::BatchErrorKind::overlap && alias.large == 42.f;
	}
	auto sample_cases() -> bool
	{
		using namespace interpolation;
		std::array<float, 130> points{}, out{};
		std::array<float, 65> x{}, y{};
		std::array<batch::SampleStatus, 65> flags{};
		for (std::size_t i = 0; i < 65; ++i)
		{
			points[2 * i] = x[i] = float(i) / 64;
			points[2 * i + 1] = y[i] = .25f;
		}
		points[128] = x[64] = 2;
		auto status = channel<batch::SampleStatus>(flags, 65);
		auto value = channel<float>(out, 65, 2);
		auto derivative = channel<float>(out, 65, 2, 1);
		const std::array c{1.f, -2.f, 3.f};
		auto u = channel<const float>(x, 65);
		out.fill(-9);
		if (batch::polynomial_values(c, u, value, value, status) || out[0] != -9 ||
		    !batch::polynomial_values(c, u, value, derivative, status))
			return false;
		for (std::size_t i = 0; i < 65; ++i)
			if (flags[i] || value[i] != (3 * x[i] - 2) * x[i] + 1 || derivative[i] != 6 * x[i] - 2)
				return false;
		const std::array knots{0.f, 1.f};
		auto curve = PiecewiseCubic<float>::pchip(Samples<float>::make(knots, knots).value()).value();
		const std::array data{0.f, 1.f, 2.f, 3.f};
		auto grid = TensorView<const float, 2>::make(std::span{data}, {2, 2}, {1, 2}).value();
		const Axis<float> axis{knots};
		auto field = [&](auto p)
		{
			return GridWeights<float, 2>::prepare({axis, axis}, p)
			    .and_then(
					[&](auto w)
					{
						return w.apply(grid);
					})
			    .transform(
					[](auto s)
					{
						return s.value;
					});
		};
		for (auto inputs : {std::array{u, channel<const float>(y, 65)},
		                    std::array{channel<const float>(points, 65, 2), channel<const float>(points, 65, 2, 1)}})
		{
			out.fill(-3);
			if (!batch::sample(inputs, value, status, field) || !flags[64] || value[64] != -3)
				return false;
			for (std::size_t i = 0; i < 64; ++i)
				if (flags[i] || value[i] != x[i] + .5f || derivative[i] != -3)
					return false;
			if (!batch::sample(std::array{inputs[0]}, value, status,
			                   [&](auto p)
			                   {
								   return curve.evaluate(p[0]);
							   }) ||
			    !flags[64] || value[64] != -3)
				return false;
			for (std::size_t i = 0; i < 64; ++i)
				if (flags[i] || value[i] != curve.evaluate(x[i]).value())
					return false;
			if (batch::sample(inputs, channel<float>(out, 64), status, field) ||
			    (inputs[0].stride() == 2 && batch::sample(inputs, channel<float>(points, 65, 2), status, field)))
				return false;
		}
		return true;
	}
} // namespace
auto almond::math::tests::batch_sampling() -> bool
{
	return compact_cases<numbers::F16>() && compact_cases<numbers::BF16>() && sample_cases();
}
