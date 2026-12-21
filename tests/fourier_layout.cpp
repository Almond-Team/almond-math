#include "almond/math/spectral/fft/layout.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	auto fourier_layout() -> bool
	{
		using namespace spectral;
		using L = Layout<double, 3>;
		using C = numbers::Complex<double>;
		using In = TensorView<const C, 3>;
		using Out = TensorView<C, 3>;
		constexpr Index<2> axes{2, 0};
		constexpr Index<3> shape{3, 2, 4};
		auto l = L::make(shape, axes).value();
		auto inplace = L::make(shape, axes, {.placement = storage::Placement::allow_exact}).value();
		if (l == inplace || l != L::make(shape, axes) || l.points() != 12 || l.volume() != 24 ||
		    l.workspace().alignment != alignof(C) || l.workspace().bytes != 32 * sizeof(C) ||
		    L::make(shape, Index<2>{0, 0}) || L::make(shape, {}) || L::make(shape, Index<1>{3}) ||
		    L::make({0, 2, 4}, axes) || L::make({2, SIZE_MAX, 4}, axes) ||
		    L::make(shape, axes, {}, l.workspace().bytes - 1))
			return false;
		if (L::make({3, 0, 4}, axes)->workspace().bytes || L::make(shape, axes, {Transform::c2r}) ||
		    L::make(shape, axes, {Transform::r2c, Direction::inverse}))
			return false;
		auto real = L::make(shape, axes, {Transform::r2c}).value();
		if (real.output_shape() != Index<3>{2, 2, 4} || real.input_shape() != shape)
			return false;
		std::array<C, 128> data{};
		data.fill(C{7, 11});
		auto before = data;
		const auto x = In::make(std::span<const C>{data}, shape, {8, 4, 1}).value();
		auto at = [&](std::size_t offset)
		{
			return Out::make(std::span{data}.subspan(offset), shape, {8, 4, 1}).value();
		};
		auto scratch = std::span{data}.subspan(48);
		return l.validate(x, at(24), scratch) && !l.validate(x, at(24), scratch.first(31)) &&
		       !l.validate(x, at(0), scratch) && inplace.validate(x, at(0), scratch) &&
		       !inplace.validate(x, at(1), scratch) && !l.validate(x, at(24), std::span{data}.subspan(47)) &&
		       !l.validate(x, at(24), std::span{data}) && before == data;
	}
} // namespace almond::math::tests
