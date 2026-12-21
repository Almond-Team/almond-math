#pragma once
#include "almond/math/gp/regression.hpp"
#include "almond/math/wavelet/sphere.hpp"
namespace almond::math::examples
{
	struct FieldRegression
	{
		static constexpr std::size_t test = 16;
		gp::Revision rev{1, 1, 1};
		gp::Vector train, cross, target, obs, baseline, noise, zero, test_noise, truth;
		gp::Model model;
		FieldRegression(bool depth, std::size_t count, std::size_t bands)
			: train(count * count), cross(count * test), target(test * test), obs(count), baseline(count),
			  noise(count, .01), zero(test), test_noise(test, .01), truth(test)
		{
			auto grid = wavelet::Sphere::make(3).value();
			std::vector<geometry::Direction<double>> dirs;
			for (std::size_t i = 0; i < count + test; i++)
			{
				auto d = grid.direction((i * 197 + 11) % grid.size());
				dirs.push_back(d);
				const auto& p = d.coordinates();
				// The depth prior is supplied by the low-order reconstruction.
				double prior = depth ? 4. + p[2] : 0.;
				double residual = depth ? .4 * p[0] * p[1] + (p[0] > .37 ? .25 : 0.) :
				                          .7 + .3 * p[2] + 2 * std::pow(std::max(p[0], 0.), 16);
				if (i < count)
				{
					baseline[i] = prior;
					obs[i] = prior + residual;
				}
				else
				{
					zero[i - count] = prior;
					truth[i - count] = prior + residual;
				}
			}
			gp::Vector weights(bands);
			for (std::size_t l = 0; l < bands; l++)
				weights[l] = 1. / double((l + 1) * (l + 1));
			auto f = gp::Features::spherical(dirs, weights, rev.kernel).value();
			for (std::size_t i = 0; i < count; i++)
			{
				for (std::size_t j = 0; j < count; j++)
					train[i * count + j] = f.covariance(i, j).value();
				for (std::size_t j = 0; j < test; j++)
					cross[i * test + j] = f.covariance(i, j + count).value();
			}
			for (std::size_t i = 0; i < test; i++)
				for (std::size_t j = 0; j < test; j++)
					target[i * test + j] = f.covariance(i + count, j + count).value();
		}
		auto fit(gp::Model& m) const -> bool
		{
			return m.prepare(train, noise, 0, rev) && m.update(obs, baseline, rev);
		}
		auto predict() const
		{
			return model.predict(cross, target, zero, test_noise, rev);
		}
	};
} // namespace almond::math::examples
