#pragma once
#include <stdexcept>

#include "../../tests/batch_page.hpp"
#include "almond/math/batch/ga.hpp"
#include "almond/math/ga/cga3.hpp"
#include "fixtures.hpp"
namespace batch_lab
{
	// All reads, including temporary mask expansion, end against an inaccessible page on Windows.
	template <class T>
	void guarded_call(Path path, Job job, Fixture<T>& fixture)
	{
		using am::tests::EndGuard;
		std::array<EndGuard<T>, 4> input;
		std::array<EndGuard<T>, 3> output;
		EndGuard<bool> mask;
		EndGuard<std::uint32_t> words;
		auto work = fixture.w;
		auto n = work.count;
		auto flags = mask.tail(n);
		std::copy_n(work.mask, n, flags.data());
		work.mask = flags.data();
		work.words = words.tail(n).data();
		std::copy_n(fixture.w.words, n, work.words);
		for (std::size_t k = 0; k < 4; ++k)
		{
			auto channel = input[k].tail(n);
			std::copy_n(work.input[k], n, channel.data());
			work.input[k] = channel.data();
			if (k < 3)
			{
				work.output[k] = output[k].tail(n).data();
				std::copy_n(fixture.w.output[k], n, work.output[k]);
			}
		}
		kernel<T>(path)(job, work);
		for (std::size_t k = 0; k < 3; ++k)
			std::copy_n(work.output[k], n, fixture.w.output[k]);
		std::copy_n(work.words, n, fixture.w.words);
	}
	template <class T>
	void check_actions(Path path)
	{
		namespace l = am::linalg;
		namespace ga = am::ga;
		namespace b = am::batch;
		const auto q = *l::UnitQuat<T>::from_axis_angle(l::make_vec(T{}, T{}, T{1}), T{0.5});
		const g::Rigid<T> rigid{q, g::Displacement<T>{l::make_vec(T{1}, T{2}, T{3})}};
		const ga::ega3::Rotor<T> rotor{q};
		const auto motor = *ga::pga3::Motor<T>::make(rigid);
		const auto similarity = *g::Similarity<T>::make(rigid, T{2});
		const auto conformal = *ga::cga3::ConformalMap<T>::from_similarity(similarity);
		const auto affine = Fixture<T>(1).map();
		for (const auto count : {0U, 1U, 2U, 3U, 4U, 5U, 7U, 8U, 9U, 15U, 16U, 17U, 257U})
		{
			const auto check = [&](const g::Affine<T>& map, auto single)
			{
				for (bool inplace : {false, true})
				{
					Fixture<T> f(count + 1);
					auto w = f.w;
					w.count = count;
					for (std::size_t k = 0; k < 3; ++k)
					{
						++w.input[k];
						w.output[k] = (inplace ? f.input[k].data() : f.output[k].data()) + 1;
						for (std::size_t j = 0; j < 3; ++j)
							w.rows[k][j] = map.linear(k, j);
						w.rows[k][3] = map.translation.coordinates()[k];
					}
					kernel<T>(path)(Job::xyz, w);
					for (std::size_t i = 0; i < count; ++i)
					{
						const auto [a, b, c] = ref::point(i + 1);
						const auto v = l::make_vec(static_cast<T>(a), static_cast<T>(b), static_cast<T>(c));
						const auto expected = single(v);
						const auto actual = l::make_vec(w.output[0][i], w.output[1][i], w.output[2][i]);
						if (!(l::distance(expected, actual) <= T{128} * std::numeric_limits<T>::epsilon()))
							throw std::runtime_error(std::string(path.name) + " XYZ mismatch at " + std::to_string(i));
					}
				}
			};
			check(affine,
			      [&](auto v)
			      {
					  return g::transform_point(affine, g::Point<T>{v}).coordinates();
				  });
			check(g::Affine<T>{*g::normal_matrix(affine), {}},
			      [&](auto v)
			      {
					  return g::transform_normal(affine, g::Normal<T>{v})->coordinates();
				  });
			check(g::Affine<T>{l::to_matrix(rotor.to_quaternion()), {}},
			      [&](auto v)
			      {
					  return apply(rotor, g::Direction<T>{v}).coordinates();
				  });
			check(g::to_affine(motor.to_rigid()),
			      [&](auto v)
			      {
					  return apply(motor, *ga::pga3::Point<T>::make(v))->cartesian()->coordinates();
				  });
			check(g::to_affine(similarity),
			      [&](auto v)
			      {
					  return std::get<ga::cga3::Point<T>>(*apply(conformal, *ga::cga3::Point<T>::make(g::Point<T>{v})))
					      .cartesian()
					      .coordinates();
				  });
		}
	}
} // namespace batch_lab
