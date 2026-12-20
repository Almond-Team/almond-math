#pragma once
#include "almond/math/geometry/skin_palette.hpp"
#include "almond/math/gpu/exchange.hpp"
#include "almond/math/lie/update.hpp"
#include "almond/math/spin/spin4.hpp"
namespace almond::math::gpu
{
	struct alignas(16) Spin4Pair
	{
		Float4 left, right;
	};
	struct alignas(16) RigidPair
	{
		Float4 real, dual;
	};
	static_assert(offsetof(Spin4Pair, left) == 0 && offsetof(Spin4Pair, right) == 16 && sizeof(Spin4Pair) == 32);
	static_assert(offsetof(RigidPair, real) == 0 && offsetof(RigidPair, dual) == 16 && sizeof(RigidPair) == 32);
	template <typename A, typename B>
	[[nodiscard]] auto pack(const spin::Spin4<float, A, B>& spin) -> Spin4Pair
	{
		return {quaternion(spin.left.raw(), interop::QuaternionOrder::wxyz),
		        quaternion(spin.right.raw(), interop::QuaternionOrder::wxyz)};
	}
	template <typename A, typename B>
	[[nodiscard]] auto pack(const geometry::SkinBone<float, A, B>& bone) -> RigidPair
	{
		const auto& d = bone.pair();
		return {quaternion(d.real, interop::QuaternionOrder::wxyz),
		        quaternion(d.imaginary, interop::QuaternionOrder::wxyz)};
	}
	using Uint4 = std::array<std::uint32_t, 4>;
	/// Logical i,j,k. Strides and capacity are counted in float elements.
	struct alignas(16) Tensor234
	{
		std::array<float, 36> values{};
		Uint4 strides_capacity{};
		[[nodiscard]] auto view() &
		{
			const auto [i, j, k, n] = strides_capacity;
			using View = TensorView<float, 3>;
			if (n > values.size())
				return std::expected<View, ViewError>{std::unexpected(ViewError::outside_buffer)};
			return View::make(std::span{values}.first(n), {2, 3, 4}, {i, j, k});
		}
	};
	struct alignas(16) Bivector3
	{
		Float4 xy_xz_yz;
	};
	struct alignas(16) Pose3
	{
		Float4 wxyz, translation;
	};
	struct alignas(16) PoseJacobian
	{
		std::array<float, 12> rows;
		Uint4 side_rows_columns_stride;
	};
	template <typename A>
	[[nodiscard]] auto pack(const exterior::KVector<VectorSpace<3, A>, 2, float>& b) -> Bivector3
	{
		return {{b[0], b[1], b[2], 0}};
	}
	template <typename A, typename B>
	[[nodiscard]] auto pack(const geometry::Rigid<float, A, B>& g) -> Pose3
	{
		const auto& t = g.translation.coordinates();
		return {quaternion(g.rotation.raw(), interop::QuaternionOrder::wxyz), {t[0], t[1], t[2], 0}};
	}
	template <lie::Side S, typename A, typename B>
	[[nodiscard]] auto pack(const linalg::LinearMap<lie::Coordinates<lie::Motion<3>, A>, VectorSpace<2, B>, float>& jac)
		-> PoseJacobian
	{
		PoseJacobian dst{{}, {S == lie::Side::left ? 0u : 1u, 2, 6, 6}};
		for (std::size_t row = 0; row < 2; ++row)
			for (std::size_t col = 0; col < 6; ++col)
				dst.rows.at(row * 6 + col) = jac(row, col);
		return dst;
	}
	static_assert(sizeof(Tensor234) == 160 && offsetof(Tensor234, strides_capacity) == 144);
	static_assert(sizeof(Bivector3) == 16 && sizeof(Pose3) == 32 && sizeof(PoseJacobian) == 64 &&
	              offsetof(PoseJacobian, side_rows_columns_stride) == 48);
} // namespace almond::math::gpu
