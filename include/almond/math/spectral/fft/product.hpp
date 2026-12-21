#pragma once
#include "almond/math/spectral/fft/plan.hpp"
namespace almond::math::spectral
{
	enum class Product
	{
		convolution,
		correlation
	};
	/// A period of zero denotes full linear support. Periodic inputs are zero extended to the specified period.
	template <Precision T>
	class ProductPlan
	{
		using C = numbers::Complex<T>;

	public:
		[[nodiscard]] static auto make(std::size_t nx, std::size_t ny, Product kind, std::size_t period = 0,
		                               Normalization norm = Normalization::backward,
		                               std::pmr::memory_resource& memory = *std::pmr::get_default_resource())
			-> std::expected<ProductPlan, NumericError>
		{
			if (!nx || !ny || (period && period < std::max(nx, ny)) ||
			    (kind != Product::correlation && kind != Product::convolution))
				return std::unexpected(NumericError::invalid_argument);
			constexpr auto limit = std::numeric_limits<std::ptrdiff_t>::max() / sizeof(C);
			if (nx > limit || ny > limit || period > limit)
				return std::unexpected(NumericError::out_of_range);
			const auto count = period ? period : nx + ny - 1;
			if (count > limit / 4)
				return std::unexpected(NumericError::out_of_range);
			const auto n = period ? period : std::bit_ceil(count);
			const auto budget = (limit - 3 * n) * sizeof(C);
			auto f = Plan<T>::make(n, {Transform::c2c, Direction::forward, norm}, budget, memory);
			if (!f)
				return std::unexpected(f.error());
			auto g = Plan<T>::make(n, {Transform::c2c, Direction::inverse, norm}, budget, memory);
			if (!g)
				return std::unexpected(g.error());
			return ProductPlan{
				nx,           ny, n, count, kind, !period && kind == Product::correlation ? nx - 1 : 0, std::move(*f),
				std::move(*g)};
		}
		[[nodiscard]] auto size() const noexcept
		{
			return count_;
		}
		[[nodiscard]] auto first_lag() const noexcept
		{
			return -static_cast<std::ptrdiff_t>(offset_);
		}
		[[nodiscard]] auto scratch_size() const noexcept
		{
			return 3 * n_ + forward_.scratch_size();
		}
		[[nodiscard]] auto workspace() const noexcept -> storage::Workspace
		{
			return {scratch_size() * sizeof(C), alignof(C)};
		}
		[[nodiscard]] auto execute(std::span<const C> x, std::span<const C> y, std::span<C> out,
		                           std::span<C> work) const noexcept -> std::expected<void, NumericError>
		{
			return apply(x, y, out, work);
		}
		[[nodiscard]] auto execute(std::span<const T> x, std::span<const T> y, std::span<T> out,
		                           std::span<C> work) const noexcept -> std::expected<void, NumericError>
		{
			return apply(x, y, out, work);
		}

	private:
		ProductPlan(std::size_t nx, std::size_t ny, std::size_t n, std::size_t count, Product kind, std::size_t offset,
		            Plan<T> f, Plan<T> g)
			: nx_(nx), ny_(ny), n_(n), count_(count), offset_(offset), kind_(kind), forward_(std::move(f)),
			  inverse_(std::move(g))
		{}
		template <class V>
		auto apply(std::span<const V> x, std::span<const V> y, std::span<V> out, std::span<C> work) const noexcept
			-> std::expected<void, NumericError>
		{
			if (x.size() != nx_ || y.size() != ny_ || out.size() != count_ || work.size() < scratch_size())
				return std::unexpected(NumericError::out_of_range);
			auto bytes = [](auto view) -> storage::detail::Region
			{
				return {storage::detail::address(view.data()), 0, view.size_bytes(), 1};
			};
			const auto scratch = bytes(work.first(scratch_size()));
			using storage::detail::intersects;
			if (intersects(scratch, bytes(x)) || intersects(scratch, bytes(y)) || intersects(scratch, bytes(out)) ||
			    intersects(bytes(out), bytes(x)) || intersects(bytes(out), bytes(y)))
				return std::unexpected(NumericError::invalid_argument);
			auto a = work.first(n_), b = work.subspan(n_, n_), time = work.subspan(2 * n_, n_),
				 temp = work.subspan(3 * n_);
			auto load = [&](auto input, auto spectrum)
			{
				for (std::size_t j = 0; j < input.size(); j++)
					time[j] = C{input[j]};
				std::ranges::fill(time.subspan(input.size()), C{});
				return forward_.execute(time, spectrum, temp);
			};
			if (auto ok = load(x, a); !ok)
				return ok;
			if (auto ok = load(y, b); !ok)
				return ok;
			const auto f = double(forward_.layout().scale()), g = double(inverse_.layout().scale());
			const auto factor = T(1 / (double(n_) * f * f * g));
			for (std::size_t i = 0; i < n_; i++)
				a[i] = (kind_ == Product::correlation ? numbers::conjugate(a[i]) : a[i]) * b[i] * factor;
			if (auto ok = inverse_.execute(a, time, temp); !ok)
				return ok;
			for (std::size_t i = 0; i < count_; i++)
			{
				auto z = time[i < offset_ ? n_ - offset_ + i : i - offset_];
				if constexpr (std::same_as<V, C>)
					out[i] = z;
				else
					out[i] = z.real;
			}
			return {};
		}
		std::size_t nx_, ny_, n_, count_, offset_;
		Product kind_;
		Plan<T> forward_, inverse_;
	};
} // namespace almond::math::spectral
