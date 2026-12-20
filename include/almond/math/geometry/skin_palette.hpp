#pragma once
#include "almond/math/geometry/dual_quaternion.hpp"

namespace almond::math::geometry
{
	/// A validated immutable palette entry. The signs of the WXYZ pair are preserved.
	template <detail::SupportedCoefficient T, typename From, typename To = From>
	class SkinBone
	{
	public:
		using Pair = numbers::DualQuat<T>;
		[[nodiscard]] static auto make(const Pair& pair) noexcept -> std::expected<SkinBone, NumericError>
		{
			auto rigid = try_rigid<From, To>(pair);
			if (!rigid)
				return std::unexpected(rigid.error());
			return SkinBone{pair};
		}
		[[nodiscard]] static auto make(const Rigid<T, From, To>& rigid) noexcept
			-> std::expected<SkinBone, NumericError>
		{
			return to_dual_quat(rigid).and_then(
				[](auto pair)
				{
					return make(pair);
				});
		}
		[[nodiscard]] static auto make(const Affine<T, From, To>& affine) noexcept
			-> std::expected<SkinBone, NumericError>
		{
			auto rotation = linalg::try_rotation(affine.linear);
			if (!rotation)
				return std::unexpected(rotation.error());
			return make(Rigid<T, From, To>{*rotation, affine.translation});
		}
		[[nodiscard]] auto pair() const noexcept -> const Pair&
		{
			return value_;
		}
		[[nodiscard]] auto rigid() const noexcept -> Rigid<T, From, To>
		{
			return *try_rigid<From, To>(value_);
		}

	private:
		explicit SkinBone(Pair pair) : value_(pair) {}
		Pair value_;
	};
} // namespace almond::math::geometry
