#pragma once
#include <optional>

#include "almond/math/spectral/fft/detail/line.hpp"
namespace almond::math::spectral
{
	/// Reusable read-only plan. Each concurrent call must supply its own complex workspace.
	template <Precision T, std::size_t R = 1>
	class Plan
	{
		using C = numbers::Complex<T>;
		using Key = Layout<T, R>;
		using Result = std::expected<void, NumericError>;

	public:
		[[nodiscard]] static auto make(const Key& layout,
		                               std::pmr::memory_resource& memory = *std::pmr::get_default_resource())
			-> std::expected<Plan, NumericError>
		{
			Plan plan{layout};
			if (!layout.volume())
				return plan;
			try
			{
				for (auto axis : layout.axes())
				{
					const auto n = layout.shape()[axis];
					plan.lines_[axis].emplace(n, *fft_detail::convolution_length(n), layout.options().direction,
					                          memory);
				}
			}
			catch (const std::bad_alloc&)
			{
				return std::unexpected(NumericError::unavailable);
			}
			return plan;
		}
		[[nodiscard]] static auto make(std::size_t n, Options options = {}, std::size_t budget = SIZE_MAX,
		                               std::pmr::memory_resource& memory = *std::pmr::get_default_resource())
			-> std::expected<Plan, NumericError>
		requires(R == 1)
		{
			auto key = Key::make({n}, Index<1>{0}, options, budget);
			if (!key)
				return std::unexpected(key.error());
			return make(*key, memory);
		}
		[[nodiscard]] auto layout() const noexcept
		{
			return key_;
		}
		[[nodiscard]] auto workspace() const noexcept
		{
			return key_.workspace();
		}
		[[nodiscard]] auto scratch_size() const noexcept
		{
			return key_.scratch_size();
		}
		[[nodiscard]] auto convolution_size(std::size_t axis) const noexcept -> std::optional<std::size_t>
		{
			if (axis >= R || !lines_[axis])
				return {};
			return lines_[axis]->convolution_size();
		}
		template <class I, class O>
		requires((std::same_as<I, C> || std::same_as<I, T>) && (std::same_as<O, C> || std::same_as<O, T>))
		[[nodiscard]] auto execute(TensorView<const I, R> x, TensorView<O, R> y, std::span<C> workspace,
		                           T tolerance = T{}) const noexcept -> Result
		{
			auto ok = key_.validate(x, y, workspace);
			if (!ok || !key_.volume())
				return ok;
			auto read = [&](Index<R> i)
			{
				return C{x.at(i)};
			};
			auto write = [&](Index<R> i, C v)
			{
				if constexpr (std::same_as<O, T>)
					y.at(i) = v.real;
				else
					y.at(i) = v;
			};
			return transform(read, write, workspace, tolerance);
		}
		[[nodiscard]] auto execute(std::span<const C> x, std::span<C> y, std::span<C> scratch) const noexcept -> Result
		requires(R == 1)
		{
			auto in = TensorView<const C, 1>::make(x, {x.size()}, {1});
			auto out = TensorView<C, 1>::make(y, {y.size()}, {1});
			if (!in || !out)
				return std::unexpected(NumericError::invalid_argument);
			return execute(*in, *out, scratch);
		}
		/// Separate scalar channels, including alternating lanes in a shared buffer.
		[[nodiscard]] auto execute_split(TensorView<const T, R> re, TensorView<const T, R> im, TensorView<T, R> out_re,
		                                 TensorView<T, R> out_im, std::span<C> scratch) const noexcept -> Result
		{
			if (key_.options().kind != Transform::c2c || re.extents() != key_.shape() || im.extents() != key_.shape() ||
			    out_re.extents() != key_.shape() || out_im.extents() != key_.shape())
				return std::unexpected(NumericError::invalid_argument);
			if (!key_.volume())
				return {};
			auto placement = key_.options().placement;
			const auto bytes = std::as_writable_bytes(scratch);
			if (!storage::validate_buffers(re, out_re, placement, workspace(), bytes) ||
			    !storage::validate_buffers(im, out_im, placement, workspace(), bytes) ||
			    fft_detail::overlaps(re, out_im) || fft_detail::overlaps(im, out_re) ||
			    fft_detail::overlaps(out_re, out_im))
				return std::unexpected(NumericError::invalid_argument);
			return transform(
				[&](Index<R> i)
				{
					return C{re.at(i), im.at(i)};
				},
				[&](Index<R> i, C z)
				{
					out_re.at(i) = z.real;
					out_im.at(i) = z.imaginary;
				},
				scratch, T{});
		}
		/// Interleaved scalar pairs. Each real row includes space for 2*(N/2+1) scalars.
		[[nodiscard]] auto execute_padded(TensorView<T, R> data, std::span<C> scratch, T tolerance = T{}) const noexcept
			-> Result
		{
			auto opts = key_.options();
			if (opts.kind == Transform::c2c || opts.placement != storage::Placement::allow_exact)
				return std::unexpected(NumericError::invalid_argument);
			const auto last = key_.axes().back();
			auto padded = key_.shape();
			padded[last] = real_spectrum(padded[last])->in_place_scalars;
			if (data.extents() != padded || data.strides()[last] != 1 || scratch.size() < scratch_size())
				return std::unexpected(NumericError::out_of_range);
			if (!key_.volume())
				return {};
			if (storage::detail::touches(data, {storage::detail::address(scratch.data()), 0, workspace().bytes, 1}))
				return std::unexpected(NumericError::invalid_argument);
			auto read = [&](Index<R> i)
			{
				if (opts.kind == Transform::r2c)
					return C{data.at(i)};
				i[last] *= 2;
				const auto a = data.at(i);
				i[last]++;
				return C{a, data.at(i)};
			};
			auto write = [&](Index<R> i, C v)
			{
				if (opts.kind == Transform::r2c)
				{
					i[last] *= 2;
					data.at(i) = v.real;
					i[last]++;
					data.at(i) = v.imaginary;
				}
				else
					data.at(i) = v.real;
			};
			return transform(read, write, scratch, tolerance);
		}

	private:
		explicit Plan(Key key) : key_(key) {}
		static auto unravel(std::size_t linear, Index<R> shape) noexcept -> Index<R>
		{
			Index<R> index{};
			for (std::size_t k = R; k > 0; k--)
			{
				index[k - 1] = linear % shape[k - 1];
				linear /= shape[k - 1];
			}
			return index;
		}
		auto mirror(Index<R> i) const noexcept -> Index<R>
		{
			for (auto a : key_.axes())
				if (i[a])
					i[a] = key_.shape()[a] - i[a];
			return i;
		}
		void run(std::span<C> work) const noexcept
		{
			auto data = work.data();
			auto input = data + key_.volume();
			const auto shape = key_.shape();
			for (auto axis : key_.axes())
			{
				auto n = shape[axis];
				if (n == 1)
					continue;
				auto output = input + n;
				std::size_t stride = 1;
				for (std::size_t i = axis + 1; i < R; i++)
					stride *= shape[i];
				for (std::size_t block = 0; block < key_.volume(); block += n * stride)
					for (std::size_t col = 0; col < stride; col++)
					{
						auto first = data + block + col;
						for (std::size_t i = 0; i < n; i++)
							input[i] = first[i * stride];
						lines_[axis]->apply(input, output, output + n);
						for (std::size_t i = 0; i < n; i++)
							first[i * stride] = output[i];
					}
			}
		}
		template <class Read, class Write>
		auto transform(Read read, Write write, std::span<C> work, T tolerance) const noexcept -> Result
		{
			if (!std::isfinite(tolerance) || tolerance < 0)
				return std::unexpected(NumericError::invalid_argument);
			const auto shape = key_.shape();
			const auto last = key_.axes().back();
			const bool half = key_.options().kind == Transform::c2r;
			const auto bins = shape[last] / 2 + 1;
			for (std::size_t k = 0; k < key_.volume(); k++)
			{
				const auto i = unravel(k, shape);
				const auto x = half && i[last] >= bins ? numbers::conjugate(read(mirror(i))) : read(i);
				if (!std::isfinite(x.real) || !std::isfinite(x.imaginary))
					return std::unexpected(NumericError::non_finite);
				if (half && (i[last] == 0 || (shape[last] % 2 == 0 && i[last] == shape[last] / 2)))
				{
					const auto j = mirror(i);
					auto diff = x - numbers::conjugate(read(j));
					const auto error = i == j ? std::abs(x.imaginary) : std::hypot(diff.real, diff.imaginary);
					if (!(error <= tolerance))
						return std::unexpected(NumericError::invalid_argument);
				}
				work[k] = x;
			}
			run(work);
			const auto factor = key_.scale();
			for (auto& x : work.first(key_.volume()))
			{
				x = x * factor;
				if (!std::isfinite(x.real) || !std::isfinite(x.imaginary))
					return std::unexpected(NumericError::out_of_range);
			}
			for (std::size_t k = 0; k < key_.volume(); k++)
			{
				auto i = unravel(k, shape);
				if (i[last] >= key_.output_shape()[last])
					continue;
				auto value = work[k];
				// Canonicalize conjugate pairs on stored boundary planes so a strict inverse accepts our output.
				if (key_.options().kind == Transform::r2c &&
				    (i[last] == 0 || (shape[last] % 2 == 0 && i[last] == shape[last] / 2)))
				{
					auto partner = mirror(i);
					if (i == partner)
						value.imaginary = 0;
					else if (i > partner)
					{
						std::size_t offset = 0;
						for (std::size_t axis = 0; axis < R; axis++)
							offset = offset * shape[axis] + partner[axis];
						value = numbers::conjugate(work[offset]);
					}
				}
				write(i, value);
			}
			return {};
		}
		Key key_;
		std::array<std::optional<fft_detail::Line<T>>, R> lines_{};
	};
} // namespace almond::math::spectral
