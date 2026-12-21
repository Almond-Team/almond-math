#pragma once
#include "almond/math/linalg/matrix_ops.hpp"
#include "almond/math/polarization/stokes.hpp"
namespace almond::math::polarization
{
	template <class Space = void>
	struct Mueller
	{
		Frame<Space> input, output;
		linalg::Mat4<double> matrix;
		[[nodiscard]] auto apply(const Stokes<Space>& light) const noexcept
			-> std::expected<Stokes<Space>, NumericError>
		{
			if (!input.matches(light.frame))
				return std::unexpected(NumericError::invalid_argument);
			if (!light.finite())
				return std::unexpected(NumericError::non_finite);
			const auto y = linalg::apply(matrix, linalg::make_vec(light.i, light.q, light.u, light.v));
			if (!detail::finite(y))
				return std::unexpected(NumericError::out_of_range);
			return Stokes<Space>{output, y[0], y[1], y[2], y[3]};
		}
	};
	template <class S>
	[[nodiscard]] auto compose(const Mueller<S>& after, const Mueller<S>& before) noexcept
		-> std::expected<Mueller<S>, NumericError>
	{
		if (!before.output.matches(after.input))
			return std::unexpected(NumericError::invalid_argument);
		auto matrix = linalg::compose(after.matrix, before.matrix);
		for (unsigned i = 0; i < 4; i++)
			for (unsigned j = 0; j < 4; j++)
				if (!std::isfinite(matrix(i, j)))
					return std::unexpected(NumericError::out_of_range);
		return Mueller<S>{before.input, after.output, matrix};
	}
	template <class S>
	[[nodiscard]] auto frame_map(const Frame<S>& from, const Frame<S>& to) noexcept
		-> std::expected<Mueller<S>, NumericError>
	{
		const auto axis = change_frame(Stokes{from, 0., 1.}, to);
		if (!axis)
			return std::unexpected(axis.error());
		linalg::Mat4<double> m{};
		m(0, 0) = m(3, 3) = 1;
		m(1, 1) = m(2, 2) = axis->q;
		m(1, 2) = -axis->u;
		m(2, 1) = axis->u;
		return Mueller<S>{from, to, m};
	}
	template <class S>
	[[nodiscard]] auto reframe(const Mueller<S>& op, const Frame<S>& input, const Frame<S>& output) noexcept
		-> std::expected<Mueller<S>, NumericError>
	{
		auto before = frame_map(input, op.input), after = frame_map(op.output, output);
		if (!before || !after)
			return std::unexpected(NumericError::invalid_argument);
		auto first = compose(op, *before);
		if (!first)
			return std::unexpected(first.error());
		return compose(*after, *first);
	}
	/// Ideal transmission along the a axis.
	template <class S>
	[[nodiscard]] auto polarizer(const Frame<S>& axes) noexcept -> Mueller<S>
	{
		linalg::Mat4<double> m{};
		m(0, 0) = m(0, 1) = m(1, 0) = m(1, 1) = .5;
		return {axes, axes, m};
	}
	/// Jones diagonal (exp(i delta),1) in the plate frame.
	template <class S>
	[[nodiscard]] auto retarder(const Frame<S>& axes, double delta) noexcept -> std::expected<Mueller<S>, NumericError>
	{
		if (!std::isfinite(delta))
			return std::unexpected(NumericError::non_finite);
		linalg::Mat4<double> m{};
		m(0, 0) = m(1, 1) = 1;
		m(2, 2) = m(3, 3) = std::cos(delta);
		m(3, 2) = std::sin(delta);
		m(2, 3) = -m(3, 2);
		return Mueller<S>{axes, axes, m};
	}
} // namespace almond::math::polarization
