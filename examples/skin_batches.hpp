#pragma once
#include <vector>

#include "almond/math/batch/skinning.hpp"
namespace almond::math::examples::skin_batches
{
	using namespace geometry;
	using Bone = SkinBone<float, void>;
	using Palette = std::array<Bone, 4>;
	inline auto prepare(float angle) -> Palette
	{
		auto bone = [](float z)
		{
			return *Bone::make(Rigid<float>{*linalg::UnitQuat<float>::from_quat(linalg::Quat<float>{1, 0, 0, z}),
			                                Displacement<float>{linalg::make_vec(1.f, 0.f, 0.f)}});
		};
		return {bone(angle), bone(-angle), bone(0), bone(0)};
	}
	template <typename T>
	auto channels(std::span<T> data, std::size_t n)
	{
		auto channel = [&](std::size_t i)
		{
			return *StridedSpan<T>::make(data.subspan(n * i, n), n);
		};
		return *PointSetView<T>::from_soa({channel(0), channel(1), channel(2)});
	}
	struct Mesh
	{
		using I = batch::Influences<float>;
		std::vector<Point<float>> vertices;
		std::vector<float> positions, output;
		std::vector<I> weights;
		std::vector<batch::LaneStatus> status;
		explicit Mesh(std::size_t n) : vertices(n), positions(3 * n), output(3 * n), weights(n), status(n)
		{
			for (std::size_t i = 0; i < n; ++i)
			{
				vertices[i] = Point<float>{linalg::make_vec(1.f, 0.f, static_cast<float>(i))};
				weights[i] = {{0, 1, 2, 3}, {1, 1, 1, 1}};
			}
			convert();
		}
		void convert()
		{
			auto view = channels<float>(positions, vertices.size());
			for (std::size_t i = 0; i < vertices.size(); ++i)
				view.write(i, vertices[i]);
		}
		auto apply(const Palette& palette)
		{
			auto n = vertices.size();
			return batch::dqs4(std::span{palette}, *StridedSpan<const I>::make(std::span<const I>{weights}, n),
			                   channels<const float>(positions, n), channels<float>(output, n), status);
		}
	};
} // namespace almond::math::examples::skin_batches
