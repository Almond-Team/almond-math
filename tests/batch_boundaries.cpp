#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <span>
#include <vector>

#include "almond/math/batch.hpp"
#include "batch_page.hpp"
#include "batch_reference.hpp"
#include "runtime_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		namespace g = geometry;
		template <class T>
		auto dense_map() -> g::Affine<T>
		{
			g::Affine<T> map{};
			for (std::size_t r = 0; r < 3; ++r)
				for (std::size_t c = 0; c < 3; ++c)
					map.linear(r, c) = static_cast<T>(reference::matrix.at(r).at(c));
			map.translation = g::Displacement<T>{linalg::make_vec(T{3}, T{-1}, T{2})};
			return map;
		}
		template <class T>
		auto guarded() -> bool
		{
			EndGuard<T> x, y, z;
			EndGuard<bool> mask;
			const auto map = dense_map<T>();
			for (const auto n : {0U, 1U, 2U, 3U, 4U, 5U, 7U, 8U, 9U, 15U, 16U, 17U, 31U, 32U, 33U, 257U})
			{
				const auto a = x.tail(n), b = y.tail(n), c = z.tail(n);
				const auto bits = mask.tail(n);
				const auto in =
					*g::PointSetView<const T>::from_soa({*StridedSpan<const T>::make(std::span<const T>{a}, n),
					                                     *StridedSpan<const T>::make(std::span<const T>{b}, n),
					                                     *StridedSpan<const T>::make(std::span<const T>{c}, n)});
				const auto out = *g::PointSetView<T>::from_soa(
					{*StridedSpan<T>::make(a, n), *StridedSpan<T>::make(b, n), *StridedSpan<T>::make(c, n)});
				for (std::size_t i = 0; i < n; ++i)
				{
					const auto [u, v, w] = reference::point(i);
					out.write(i,
					          g::Point<T>{linalg::make_vec(static_cast<T>(u), static_cast<T>(v), static_cast<T>(w))});
					bits[i] = (i % 2) == 0;
				}
				if (!batch::transform_points(map, in, out))
					return false;
				for (std::size_t i = 0; i < n; ++i)
					if (!reference::matches<T>(reference::affine(reference::matrix, reference::point(i)),
					                           out.read(i).coordinates()))
						return false;
				std::ranges::fill(a, T{4});
				std::ranges::fill(b, T{9});
				if (!batch::select(*StridedSpan<const bool>::make(std::span<const bool>{bits}, n), in.soa()->front(),
				                   in.soa()->at(1), out.soa()->back()))
					return false;
				if (!batch::rsqrt(in.soa()->back(), out.soa()->back()))
					return false;
				for (std::size_t i = 0; i < n; ++i)
					if (c[i] != (bits[i] ? T{1} / T{2} : T{1} / T{3}))
						return false;
				if constexpr (std::same_as<T, float>)
					if (!batch::rsqrt(in.soa()->front(), out.soa()->front(), numeric::RsqrtPolicy::native_estimate))
						return false;
			}
			return true;
		}
		template <class T>
		auto layouts() -> bool
		{
			constexpr std::size_t n = 33;
			using Read = g::PointSetView<const T>;
			using Write = g::PointSetView<T>;
			using In = StridedSpan<const T>;
			using Out = StridedSpan<T>;
			std::array<T, 12 * n> storage{};
			storage.fill(T{-123});
			const auto buffer = std::span{storage}.subspan(1);
			const auto map = dense_map<T>();
			std::array<g::Point<T>, n> points{}, result{};
			const auto objects = Read::from_aos(*Read::AoS::make(std::span<const g::Point<T>>{points}, n));
			const auto destination = Write::from_aos(*Write::AoS::make(std::span{result}, n));
			for (std::size_t i = 0; i < n; ++i)
			{
				const auto [x, y, z] = reference::point(i);
				points.at(i) = g::Point<T>{linalg::make_vec(static_cast<T>(x), static_cast<T>(y), static_cast<T>(z))};
			}
			const auto channel = [&](std::size_t offset, std::size_t step = 1)
			{
				return *Out::make(buffer.subspan(offset), n, step);
			};
			const auto read = [&](std::size_t offset, std::size_t step = 1)
			{
				return *In::make(std::span<const T>{buffer.subspan(offset)}, n, step);
			};
			for (std::size_t special = 0; special <= 3; ++special)
			{
				const auto sx = special == 0 ? 2U : 1U, sy = special == 1 ? 3U : 1U, sz = special == 2 ? 2U : 1U;
				const auto write = *Write::from_soa({channel(0, sx), channel(3 * n, sy), channel(6 * n, sz)});
				const auto input = *Read::from_soa({read(0, sx), read(3 * n, sy), read(6 * n, sz)});
				storage.fill(T{-123});
				auto expected = storage;
				for (std::size_t i = 0; i < n; ++i)
				{
					const auto p = reference::affine(reference::matrix, reference::point(i));
					expected.at(1 + i * sx) = static_cast<T>(p.front());
					expected.at(1 + 3 * n + i * sy) = static_cast<T>(p.at(1));
					expected.at(1 + 6 * n + i * sz) = static_cast<T>(p.back());
				}
				if (!batch::transform_points(map, objects, write) || storage != expected ||
				    !batch::transform_points(map, input, destination))
					return false;
				if (!batch::transform_points(map, input, write))
					return false;
				for (std::size_t i = 0; i < n; ++i)
				{
					const auto p =
						reference::affine(reference::matrix, reference::affine(reference::matrix, reference::point(i)));
					if (!reference::matches<T>(p, result.at(i).coordinates()) ||
					    !reference::matches<T>(p, input.read(i).coordinates()))
						return false;
				}
			}
			const auto interleaved = *Read::from_soa({read(0, 3), read(1, 3), read(2, 3)});
			const auto packed = *Write::from_soa({channel(0, 3), channel(1, 3), channel(2, 3)});
			for (std::size_t i = 0; i < n; ++i)
				packed.write(i, points.at(i));
			if (!batch::transform_points(map, interleaved, packed))
				return false;
			for (std::size_t i = 0; i < n; ++i)
				if (!reference::matches<T>(reference::affine(reference::matrix, reference::point(i)),
				                           packed.read(i).coordinates()))
					return false;
			const auto shared = *Read::from_soa({read(0), read(0), read(2 * n)});
			const auto separate = *Write::from_soa({channel(4 * n), channel(5 * n), channel(6 * n)});
			if (!batch::transform_points(map, shared, separate))
				return false;
			for (std::size_t i = 0; i < n; ++i)
				if (linalg::distance(g::transform_point(map, shared.read(i)).coordinates(),
				                     separate.read(i).coordinates()) != T{})
					return false;
			const auto src = *Read::from_soa({read(0), read(n), read(2 * n)});
			const auto before = storage;
			for (const auto& bad : {*Write::from_soa({channel(3 * n - 1), channel(5 * n), channel(6 * n)}),
			                        *Write::from_soa({channel(4 * n), channel(4 * n), channel(6 * n)}),
			                        *Write::from_soa({channel(n), channel(0), channel(2 * n)})})
			{
				const auto status = batch::transform_points(map, src, bad);
				if (status || status.error().kind != batch::BatchErrorKind::overlap || storage != before)
					return false;
			}
			using World = g::frame::World;
			const auto moved = *g::PointSetView<T, World>::from_soa({channel(0), channel(n), channel(2 * n)});
			const auto status = batch::transform_points(g::Affine<T, void, World>{}, src, moved);
			return !status && status.error().kind == batch::BatchErrorKind::overlap && storage == before;
		}
		auto regions() -> bool
		{
			using namespace batch::detail;
			for (std::size_t step = 1; step <= 12; ++step)
				for (std::size_t gap = 0; gap <= 36; ++gap)
					for (const std::size_t x : {1, 2, 4, 8})
						for (const std::size_t y : {1, 2, 4, 8})
						{
							const MemoryRegion a{1, step, x, 5}, b{1 + gap, step, y, 4};
							bool collision = false;
							for (std::size_t i = 0; i < a.count; ++i)
								for (std::size_t j = 0; j < b.count; ++j)
								{
									const auto p = a.address + i * a.step, q = b.address + j * b.step;
									collision |= p < q + b.bytes && q < p + a.bytes;
								}
							if (overlaps(a, b) != collision || overlaps(b, a) != collision)
								return false;
						}
			return true;
		}
	} // namespace
	auto batch_boundaries() -> bool
	{
		return regions() && guarded<float>() && guarded<double>() && layouts<float>() && layouts<double>();
	}
} // namespace almond::math::tests
