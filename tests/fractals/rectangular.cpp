#include <vector>

#include "almond/math/batch/rectangular.hpp"
#include "cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		template <class T, std::size_t N, std::size_t K>
		auto rect() -> bool
		{
			using namespace geometry;
			using Frame = RectangularFrame<T, N, K>;
			using X = Point<T, void, N>;
			using Y = Point<T, void, K>;
			using VX = SpatialSetView<const T, void, SpatialRole::point, N>;
			using VY = SpatialSetView<T, void, SpatialRole::point, K>;
			using U = SpatialSetView<const T, void, SpatialRole::point, K>;
			using V = SpatialSetView<T, void, SpatialRole::point, N>;
			using D = SpatialSetView<T, void, SpatialRole::displacement, N>;
			using batch::LaneStatus;
			constexpr std::size_t count = 137;
			std::array<linalg::Vec<T, N>, K> axes{};
			for (std::size_t j = 0; j < K; ++j)
				axes[j][j] = 1;
			auto origin = axes[0] * T{5};
			const auto frame = Frame::make(X{origin}, axes).value();
			std::array<X, count> source{}, restored{};
			std::array<Y, count> projected{};
			std::array<Displacement<T, void, N>, count> residuals{};
			std::array<LaneStatus, count> flags{};
			for (std::size_t i = 0; i < count; ++i)
			{
				auto x = origin;
				for (std::size_t j = 0; j < N; ++j)
					x[j] += static_cast<T>(i + j);
				source[i] = X{x};
			}
			auto residual = D::from_aos(D::AoS::make(std::span{residuals}, count).value());
			if (!batch::project(frame, VX::from_aos(VX::AoS::make(std::span{std::as_const(source)}, count).value()),
			                    VY::from_aos(VY::AoS::make(std::span{projected}, count).value()), flags, &residual) ||
			    !batch::embed(frame, U::from_aos(U::AoS::make(std::span{std::as_const(projected)}, count).value()),
			                  V::from_aos(V::AoS::make(std::span{restored}, count).value()), flags))
				return false;
			for (std::size_t i = 0; i < count; ++i)
				if (flags[i] != LaneStatus::ok || projected[i].coordinates()[0] != T(i) ||
				    linalg::distance((restored[i] + residuals[i]).coordinates(), source[i].coordinates()) != T{})
					return false;
			const auto none = MatrixView<const T>::make(std::span<const T>{}, 0, N, 1, 1).value();
			const auto empty = MatrixView<T>::make(std::span<T>{}, 0, K, 1, 1).value();
			if (!batch::rectangular<SpatialRole::point>(frame, batch::Direction::projection, none, empty, {}))
				return false;
			for (unsigned layout : {0, 1, 2})
			{
				const std::size_t row = layout == 0 ? N :
				                        layout == 1 ? 1 :
				                                      2 * N + 1,
								  col = layout == 0 ? 1 :
								        layout == 1 ? count :
								                      2;
				const auto size = row * (count - 1) + col * (N - 1) + 1;
				std::vector<T> input(size), output(size, T{-77}), back(size, T{-77}), remainder(size, T{-77});
				for (std::size_t i = 0; i < count; ++i)
					for (std::size_t j = 0; j < N; ++j)
						input[i * row + j * col] = source[i].coordinates()[j];
				const auto read = [&](const std::vector<T>& v, std::size_t k)
				{
					return MatrixView<const T>::make(std::span{v}, count, k, row, col).value();
				};
				const auto write = [&](std::vector<T>& v, std::size_t k)
				{
					return MatrixView<T>::make(std::span{v}, count, k, row, col).value();
				};
				const auto transform = [&](auto src, auto dst, auto resid)
				{
					return batch::rectangular<SpatialRole::point>(frame, batch::Direction::projection, src, dst, flags,
					                                              resid);
				};
				std::vector<T> shared(2 * size, T{33});
				auto tail = MatrixView<T>::make(std::span{shared}.subspan(size - 1), count, K, row, col).value();
				if (transform(read(shared, N), tail, write(remainder, N)) || shared[size - 1] != T{33})
					return false;
				if (transform(read(input, N), write(input, K), write(remainder, N)) ||
				    transform(read(input, N), write(output, K - 1), write(remainder, N)) || output.front() != T{-77} ||
				    !transform(read(input, N), write(output, K), write(remainder, N)))
					return false;
				if (!batch::rectangular<SpatialRole::point>(frame, batch::Direction::embedding, read(output, K),
				                                            write(back, N), flags))
					return false;
				for (std::size_t i = 0; i < count; ++i)
				{
					for (std::size_t j = 0; j < N; ++j)
					{
						const auto index = i * row + j * col;
						if (back[index] != restored[i].coordinates()[j] ||
						    remainder[index] != residuals[i].coordinates()[j] ||
						    output[index] != (j < K ? T(i + j) : T{-77}))
							return false;
					}
				}
				if (layout == 2 && output[1] != T{-77})
					return false;
				if (!batch::rectangular<SpatialRole::displacement>(frame, batch::Direction::projection, read(input, N),
				                                                   write(output, K), flags) ||
				    output[0] != 5)
					return false;
			}
			return true;
		}
	} // namespace
	auto fractal_rectangular() -> bool
	{
		return rect<float, 4, 2>() && rect<float, 4, 3>() && rect<float, 8, 2>() && rect<float, 8, 3>() &&
		       rect<double, 4, 2>() && rect<double, 4, 3>() && rect<double, 8, 2>() && rect<double, 8, 3>();
	}
} // namespace almond::math::tests
