#pragma once
#include <cmath>
#include <concepts>

#include "almond/math/numbers/extension.hpp"
#include "almond/math/spectral/fourier.hpp"
#include "almond/math/storage/operation_buffers.hpp"
namespace almond::math::spectral
{
	enum class Transform
	{
		c2c,
		r2c,
		c2r
	};
	enum class Direction
	{
		forward,
		inverse
	};
	enum class Normalization
	{
		backward,
		forward,
		ortho,
		none
	};
	template <class T>
	concept Precision = std::same_as<T, float> || std::same_as<T, double>;
	struct Options
	{
		Transform kind = Transform::c2c;
		Direction direction = Direction::forward;
		Normalization normalization = Normalization::backward;
		storage::Placement placement = storage::Placement::separate;
		constexpr auto operator==(const Options&) const -> bool = default;
	};
	[[nodiscard]] inline auto normalization_factor(Options options, std::size_t count) noexcept -> double
	{
		if (options.normalization == Normalization::ortho)
			return 1 / std::sqrt(double(count));
		const bool forward = options.direction == Direction::forward;
		return options.normalization == (forward ? Normalization::forward : Normalization::backward) ?
		           1 / double(count) :
		           1.;
	}
	namespace fft_detail
	{
		auto convolution_length(std::size_t n) noexcept -> std::expected<std::size_t, NumericError>;
		template <class A, class B>
		auto overlaps(A x, B y) noexcept -> bool
		{
			using namespace storage::detail;
			return intersects(footprint(x), footprint(y)) && any_row(x,
			                                                         [&](auto row)
			                                                         {
																		 return touches(y, row);
																	 });
		}
	} // namespace fft_detail
	/// A plan key. Batch dimensions are precisely the unselected axes. Strides belong to the call.
	template <Precision T, std::size_t R = 1>
	requires(R > 0)
	class Layout
	{
		using C = numbers::Complex<T>;

	public:
		[[nodiscard]] static auto make(Index<R> shape, std::span<const std::size_t> axes, Options options = {},
		                               std::size_t workspace_budget = SIZE_MAX) noexcept
			-> std::expected<Layout, NumericError>
		{
			if (axes.empty() || axes.size() > R || options.kind > Transform::c2r || options.kind < Transform::c2c ||
			    (options.direction != Direction::forward && options.direction != Direction::inverse) ||
			    options.normalization < Normalization::backward || options.normalization > Normalization::none ||
			    (options.placement != storage::Placement::separate &&
			     options.placement != storage::Placement::allow_exact) ||
			    (options.kind == Transform::r2c && options.direction != Direction::forward) ||
			    (options.kind == Transform::c2r && options.direction != Direction::inverse))
				return std::unexpected(NumericError::invalid_argument);
			Layout layout;
			layout.shape_ = layout.input_ = layout.output_ = shape;
			layout.options_ = options;
			constexpr auto limit = std::numeric_limits<std::ptrdiff_t>::max() / sizeof(C);
			const bool empty = std::ranges::find(shape, 0) != shape.end();
			std::array<bool, R> seen{};
			std::size_t line = 0;
			for (auto axis : axes)
			{
				if (axis >= R || seen[axis])
					return std::unexpected(NumericError::invalid_argument);
				seen[axis] = true;
				const auto n = shape[axis];
				if (!n)
					return std::unexpected(NumericError::zero_length);
				if (n > limit / layout.points_)
					return std::unexpected(NumericError::out_of_range);
				layout.points_ *= n;
				layout.axes_[layout.count_++] = axis;
				if (!empty)
				{
					auto m = fft_detail::convolution_length(n);
					if (!m || n > limit / 2 || *m > limit / 2 - n)
						return std::unexpected(NumericError::out_of_range);
					line = std::max(line, 2 * (n + *m));
				}
			}
			const auto last = axes.back();
			if (options.kind != Transform::c2c)
			{
				auto spectrum = real_spectrum(shape[last]);
				if (!spectrum)
					return std::unexpected(spectrum.error());
				(options.kind == Transform::c2r ? layout.input_ : layout.output_)[last] = spectrum->bins;
			}
			if (!empty)
			{
				layout.volume_ = 1;
				for (auto n : shape)
				{
					if (n > limit / layout.volume_)
						return std::unexpected(NumericError::out_of_range);
					layout.volume_ *= n;
				}
				if (layout.volume_ > limit - line)
					return std::unexpected(NumericError::out_of_range);
				layout.scratch_ = layout.volume_ + line;
				if (layout.scratch_ > workspace_budget / sizeof(C))
					return std::unexpected(NumericError::out_of_range);
			}
			return layout;
		}
		[[nodiscard]] auto operator==(const Layout&) const -> bool = default;
		[[nodiscard]] auto shape() const noexcept
		{
			return shape_;
		}
		[[nodiscard]] auto input_shape() const noexcept
		{
			return input_;
		}
		[[nodiscard]] auto output_shape() const noexcept
		{
			return output_;
		}
		[[nodiscard]] auto axes() const& noexcept -> std::span<const std::size_t>
		{
			return {axes_.data(), count_};
		}
		auto axes() const&& = delete;
		[[nodiscard]] auto points() const noexcept
		{
			return points_;
		}
		[[nodiscard]] auto volume() const noexcept
		{
			return volume_;
		}
		[[nodiscard]] auto options() const noexcept
		{
			return options_;
		}
		[[nodiscard]] auto scale() const noexcept
		{
			return T(normalization_factor(options_, points_));
		}
		[[nodiscard]] auto workspace() const noexcept -> storage::Workspace
		{
			return {scratch_ * sizeof(C), alignof(C)};
		}
		[[nodiscard]] auto scratch_size() const noexcept
		{
			return scratch_;
		}
		template <class I, class O>
		[[nodiscard]] auto validate(TensorView<const I, R> x, TensorView<O, R> y, std::span<C> scratch) const noexcept
			-> std::expected<void, NumericError>
		{
			if ((options_.kind == Transform::c2c && !(std::same_as<I, C> && std::same_as<O, C>)) ||
			    (options_.kind == Transform::c2r && !(std::same_as<I, C> && std::same_as<O, T>)) ||
			    (options_.kind == Transform::r2c && !(std::same_as<I, T> && std::same_as<O, C>)) ||
			    x.extents() != input_ || y.extents() != output_)
				return std::unexpected(NumericError::invalid_argument);
			if (!volume_)
				return {};
			if (scratch.size() < scratch_)
				return std::unexpected(NumericError::out_of_range);
			if constexpr (std::same_as<I, C> && std::same_as<O, C>)
			{
				if (!storage::validate_buffers(x, y, options_.placement, workspace(), std::as_writable_bytes(scratch)))
					return std::unexpected(NumericError::invalid_argument);
			}
			else
			{
				const storage::detail::Region work{storage::detail::address(scratch.data()), 0, workspace().bytes, 1};
				if (storage::detail::touches(x, work) || storage::detail::touches(y, work) ||
				    fft_detail::overlaps(x, y))
					return std::unexpected(NumericError::invalid_argument);
			}
			return {};
		}

	private:
		Layout() = default;
		Index<R> shape_{}, input_{}, output_{}, axes_{};
		std::size_t count_{}, points_{1}, volume_{}, scratch_{};
		Options options_{};
	};
} // namespace almond::math::spectral
