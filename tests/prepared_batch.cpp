#include "almond/math/batch.hpp"
#include "almond/math/batch/prepared.hpp"
#include "almond/math/batch/skinning.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace geometry;
		using batch::LaneStatus;
		template <typename T, std::size_t N>
		using View = SpatialSetView<T, void, SpatialRole::point, N>;
		template <typename T, std::size_t N>
		auto soa(std::span<T> data, std::size_t n, std::size_t stride = 2)
		{
			return [&]<std::size_t... I>(std::index_sequence<I...>)
			{
				return *View<T, N>::from_soa({*StridedSpan<T>::make(data.subspan(1 + I * 280), n, stride)...});
			}(std::make_index_sequence<N>{});
		}
		template <typename T, std::size_t N, typename Reference>
		auto check_action(const batch::PreparedAction<T, void, void, N>& map, Reference ref) -> bool
		{
			using P = Point<T, void, N>;
			for (std::size_t n : {0, 1, 63, 64, 65, 137})
			{
				std::array<P, 137> a{}, b{};
				std::array<T, N * 280> x{}, y{};
				y.fill(T{-77});
				std::array<LaneStatus, 137> status{};
				auto input = soa<T, N>(x, n);
				for (std::size_t i = 0; i < n; ++i)
				{
					linalg::Vec<T, N> v;
					for (std::size_t j = 0; j < N; ++j)
						v[j] = T(i + j) / T{32};
					a[i] = P{v};
					input.write(i, a[i]);
				}
				auto out = soa<T, N>(y, n);
				auto flags = std::span{status}.first(n);
				if (!map.apply(View<const T, N>::from_aos(*StridedSpan<const P>::make(std::span<const P>{a}, n)),
				               View<T, N>::from_aos(*StridedSpan<P>::make(std::span{b}, n)), flags))
					return false;
				if (!map.apply(soa<const T, N>(x, n), out, flags))
					return false;
				for (std::size_t i = 0; i < n; ++i)
				{
					auto expected = ref(a[i]);
					if (status[i] != LaneStatus::ok ||
					    linalg::distance(b[i].coordinates(), expected) > 128 * std::numeric_limits<T>::epsilon() ||
					    linalg::distance(out.read(i).coordinates(), expected) > 128 * std::numeric_limits<T>::epsilon())
						return false;
				}
				for (std::size_t j = 0; j < y.size(); ++j)
					if ((j % 2 == 0 || j % 280 > 2 * n) && y[j] != T{-77})
						return false;
			}
			return true;
		}
		template <typename T>
		auto actions() -> bool
		{
			using V = VectorSpace<3>;
			using G = linalg::Givens<V, T>;
			auto basis = Subspace<V, T, 1>::make({linalg::make_vec(T{1}, T{2}, T{-1})});
			auto proj = *Projector<V, T>::make(*basis);
			const std::array rotations{*G::make(0, 2, T{0.25}), *G::make(1, 2, T{-0.5})};
			auto q = *linalg::UnitQuat<T>::from_quat(linalg::Quat<T>{1, 1, 1, 2});
			auto spinor = spin::Spin4<T>{q, linalg::inverse(q)};
			auto se = *lie::from_rigid(Rigid<T>{q, Displacement<T>{linalg::make_vec(T{1}, T{-2}, T{3})}});
			auto m = se.matrix();
			for (size_t i = 0; i < 3; ++i)
				for (size_t j = 0; j < 3; ++j)
					m(i, j) *= 2;
			auto sim = *lie::Sim<3, T>::from_matrix(m);
			return check_action(batch::prepare(proj),
			                    [&](auto p)
			                    {
									return proj.project(p.coordinates());
								}) &&
			       check_action(batch::prepare(std::span{rotations}),
			                    [&](auto p)
			                    {
									return rotations[1].apply(rotations[0].apply(p.coordinates()));
								}) &&
			       check_action(batch::prepare(spinor),
			                    [&](auto p)
			                    {
									return spinor.apply(p.coordinates());
								}) &&
			       check_action(batch::prepare(se),
			                    [&](auto p)
			                    {
									return se.apply(p).coordinates();
								}) &&
			       check_action(batch::prepare(sim),
			                    [&](auto p)
			                    {
									return sim.apply(p).coordinates();
								});
		}
		template <typename T>
		auto skin_batches() -> bool
		{
			using B = SkinBone<T, void>;
			using I = batch::Influences<T>;
			auto bone = [](T tx, T z)
			{
				return *B::make(Rigid<T>{*linalg::UnitQuat<T>::from_quat(linalg::Quat<T>{1, 0, 0, z}),
				                         Displacement<T>{linalg::make_vec(tx, T{}, T{})}});
			};
			const std::array palette{bone(1, 1), bone(2, -1), bone(3, 0), bone(-1, 1)};
			std::array<I, 137> items{};
			items.fill(I{{0, 1, 2, 3}, {1, 2, 1, 0}});
			items[64].indices[3] = 4;
			items[135].weights = {};
			auto result = dqs4(palette, items[0].weights);
			std::array<T, 840> x{}, y{};
			std::array<LaneStatus, 137> flags{};
			for (size_t n : {0, 1, 63, 64, 65, 137})
			{
				auto src = soa<T, 3>(x, n);
				for (size_t i = 0; i < n; ++i)
					src.write(i, Point<T>{linalg::make_vec(T(i), T{1}, T{2})});
				auto dest = soa<T, 3>(y, n);
				y.fill(T{-77});
				auto in = soa<const T, 3>(x, n);
				auto weights = *StridedSpan<const I>::make(std::span<const I>{items}, n);
				if (n && batch::dqs4(std::span{palette}, weights, in, dest, std::span{flags}.first(n - 1)))
					return false;
				if (!std::ranges::all_of(y,
				                         [](T value)
				                         {
											 return value == -77;
										 }))
					return false;
				if (!batch::dqs4(std::span{palette}, weights, in, dest, std::span{flags}.first(n)))
					return false;
				for (size_t i = 0; i < n; ++i)
				{
					if (i == 64 || i == 135)
					{
						if (flags[i] != (i == 64 ? LaneStatus::invalid_index : LaneStatus::invalid_weight) ||
						    dest.read(i).coordinates()[0] != -77)
							return false;
					}
					else if (flags[i] != LaneStatus::ok ||
					         linalg::distance(dest.read(i).coordinates(),
					                          transform_point(*result, src.read(i)).coordinates()) >
					             32 * std::numeric_limits<T>::epsilon())
						return false;
				}
				for (size_t j = 0; j < y.size(); ++j)
					if ((j % 2 == 0 || j % 280 > 2 * n) && y[j] != T{-77})
						return false;
			}
			return true;
		}
		template <typename T>
		auto aliasing() -> bool
		{
			using P = Point<T>;
			using I = batch::Influences<T>;
			auto bone = *SkinBone<T, void>::make(
				Rigid<T>{linalg::UnitQuat<T>::identity(), Displacement<T>{linalg::make_vec(T{1}, T{2}, T{3})}});
			const std::array palette{bone};
			std::array<P, 67> data{};
			std::array<I, 65> influences{};
			influences.fill({{0, 0, 0, 0}, {1, 0, 0, 0}});
			auto items = *StridedSpan<const I>::make(std::span<const I>{influences}, 65);
			std::array<LaneStatus, 67> status{};
			status.fill(LaneStatus::invalid_weight);
			auto states = std::span{status}.subspan(1, 65);
			auto input =
				PointSetView<const T>::from_aos(*StridedSpan<const P>::make(std::span<const P>{data}.subspan(1), 65));
			auto output = [&](size_t k)
			{
				return PointSetView<T>::from_aos(*StridedSpan<P>::make(std::span{data}.subspan(k), 65));
			};
			auto shift = batch::prepare(*lie::from_rigid(bone.rigid()));
			if (shift.apply(input, output(2), states) ||
			    batch::dqs4(std::span{palette}, items, input, output(2), states))
				return false;
			// Exercise rejected byte ranges without constructing an invalid alias of a live object.
			auto out = output(1);
			auto r = batch::detail::prepare_input(input);
			auto w = batch::detail::prepare_output(out);
			batch::detail::Palette<T> fake{w.memory[0], nullptr, nullptr};
			auto err = batch::detail::skin(fake, items, r, w, states, true, true);
			if (err || err.error().kind != batch::BatchErrorKind::overlap)
				return false;
			w.memory[0] = batch::detail::address_region(*StridedSpan<LaneStatus>::make(states, 65));
			if (batch::detail::skin(fake, items, r, w, states, true, true))
				return false;
			if (!std::ranges::all_of(status,
			                         [](auto x)
			                         {
										 return x == LaneStatus::invalid_weight;
									 }) ||
			    !std::ranges::all_of(data,
			                         [](auto p)
			                         {
										 return p.coordinates()[0] == 0;
									 }))
				return false;
			if (!shift.apply(input, out, states) || !batch::dqs4(std::span{palette}, items, input, out, states))
				return false;
			for (size_t i = 1; i <= 65; ++i)
				if (data[i].coordinates()[2] != 6 || status[i] != LaneStatus::ok)
					return false;
			using Norm = SpatialSetView<T, void, SpatialRole::normal>;
			using Src = SpatialSetView<const T, void, SpatialRole::normal>;
			std::array<Normal<T>, 65> normals{};
			normals.fill(Normal<T>{linalg::make_vec(T{1}, T{}, T{})});
			auto a = Src::from_aos(*StridedSpan<const Normal<T>>::make(std::span<const Normal<T>>{normals}, 65));
			auto b = Norm::from_aos(*StridedSpan<Normal<T>>::make(std::span{normals}, 65));
			if (!batch::dqs4(std::span{palette}, items, a, b, states) || normals.back().coordinates()[2] != 0)
				return false;
			std::array<T, 840> buffer{};
			auto src = soa<const T, 3>(buffer, 65);
			auto dst = soa<T, 3>(buffer, 65);
			auto channels = *dst.soa();
			channels[1] = *StridedSpan<T>::make(std::span{buffer}.subspan(3), 65, 2);
			auto overlap = *PointSetView<T>::from_soa(channels);
			if (shift.apply(src, overlap, states) || batch::dqs4(std::span{palette}, items, src, overlap, states))
				return false;
			if (!batch::dqs4(std::span{palette}, items, src, dst, states) || buffer[1] != 1 || buffer[2] != 0)
				return false;
			return status.front() == LaneStatus::invalid_weight && status.back() == LaneStatus::invalid_weight &&
			       data.front().coordinates()[0] == 0 && data.back().coordinates()[0] == 0;
		}
	} // namespace
	auto prepared_batch() -> bool
	{
		return aliasing<float>() && aliasing<double>() && skin_batches<float>() && skin_batches<double>() &&
		       actions<float>() && actions<double>();
	}
} // namespace almond::math::tests
