#pragma once
#include "../../examples/camera_loss.hpp"
namespace almond::math::tests::providers
{
	auto camera_gradient(const examples::camera_loss::Inputs& inputs) -> examples::camera_loss::Result;
}
