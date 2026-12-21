#pragma once
#include "almond/math/spectral/fft/plan.hpp"
namespace almond::math::spectral
{
	enum class Cosine
	{
		type_i,
		type_ii,
		type_iii
	};
	/// Unnormalized cosine transforms. Divide the second pass by pair_scale() to invert.
	template <Precision T>
	class CosinePlan
	{
		using C = numbers::Complex<T>;

	public:
		[[nodiscard]] static auto make(std::size_t n, Cosine kind,
		                               std::pmr::memory_resource& memory = *std::pmr::get_default_resource())
			-> std::expected<CosinePlan, NumericError>;
		[[nodiscard]] auto pair_scale() const noexcept
		{
			return length_;
		}
		[[nodiscard]] auto scratch_size() const noexcept
		{
			return 2 * length_ + plan_.scratch_size();
		}
		[[nodiscard]] auto workspace() const noexcept -> storage::Workspace
		{
			return {scratch_size() * sizeof(C), alignof(C)};
		}
		[[nodiscard]] auto execute(std::span<const T> x, std::span<T> y, std::span<C> scratch) const noexcept
			-> std::expected<void, NumericError>;

	private:
		CosinePlan(std::size_t n, std::size_t length, Cosine kind, Plan<T> plan, std::pmr::memory_resource& memory)
			: n_(n), length_(length), kind_(kind), plan_(std::move(plan)), phase_(&memory)
		{}
		std::size_t n_, length_;
		Cosine kind_;
		Plan<T> plan_;
		std::pmr::vector<C> phase_;
	};
	extern template class CosinePlan<float>;
	extern template class CosinePlan<double>;
} // namespace almond::math::spectral
