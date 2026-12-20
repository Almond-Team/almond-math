#pragma once
#include "almond/math/geometry/section.hpp"
namespace almond::math::tests
{
	template <typename T>
	struct Tesseract
	{
		using Frame = geometry::AffineFrame<T, void, 4>;
		using Position = typename Frame::Position;
		std::array<Position, 16> vertices{};
		std::array<geometry::EdgeIndices, 32> edges{};
		Tesseract()
		{
			std::size_t edge{};
			for (std::size_t i = 0; i < 16; ++i)
			{
				linalg::Vec4<T> p;
				for (std::size_t j = 0; j < 4; ++j)
				{
					const auto bit = std::size_t{1} << j;
					p[j] = (i & bit) ? T{1} : T{-1};
					if (!(i & bit))
						edges[edge++] = {i, i | bit};
				}
				vertices[i] = Position{p};
			}
		}
		static auto slice(T w)
		{
			const auto id = linalg::identity<VectorSpace<4>, T>();
			const auto b = geometry::Subspace<VectorSpace<4>, T, 3>::make(
				{linalg::column(id, 0), linalg::column(id, 1), linalg::column(id, 2)});
			return Frame::make(Position{linalg::column(id, 3) * w}, *b);
		}
	};
} // namespace almond::math::tests
