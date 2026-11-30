#pragma once

// Every shader the plugin compiles, with the exact source it compiles (FogRenderer's Compile puts kCommon in front of
// each raymarch body): the background job uses it, and tools/offline/ShaderPack.cpp writes the shipped shader files
// from it, so the two cannot drift apart. No game dependency.

#include "RaymarchShaders.h"
#include "ShaderCache.h"
#include "WindSim.h"

#include <string>
#include <vector>

namespace ShaderJobs
{
	inline std::vector<ShaderCache::Job> Raymarch()
	{
		std::vector<ShaderCache::Job> jobs;
		auto add = [&](const char* a_body, const char* a_target) {
			jobs.push_back({ std::string(RaymarchShaders::kCommon) + a_body, "main", a_target, "GroundFogRay" });
		};
		add(RaymarchShaders::kVS, "vs_5_0");
		add(RaymarchShaders::kMarchPS, "ps_5_0");
		add(RaymarchShaders::kCompositePS, "ps_5_0");
		add(RaymarchShaders::kCompositeSplitAPS, "ps_5_0");
		add(RaymarchShaders::kCompositeSplitAFarPS, "ps_5_0");
		add(RaymarchShaders::kCompositeSplitBPS, "ps_5_0");
		add(RaymarchShaders::kProbeCS, "cs_5_0");
		add(RaymarchShaders::kCoverPS, "ps_5_0");
		add(RaymarchShaders::kCoverFlagPS, "ps_5_0");
		add(RaymarchShaders::kBlurPS, "ps_5_0");
		add(RaymarchShaders::kGlowPS, "ps_5_0");
		add(RaymarchShaders::kFarFogPS, "ps_5_0");
		add(RaymarchShaders::kNoMatchPS, "ps_5_0");
		add(RaymarchShaders::kTemporalPS, "ps_5_0");
		add(RaymarchShaders::kSunColsCS, "cs_5_0");
		return jobs;
	}

	// what one start compiles: the wind kernels of its FogSampling variant and every raymarch shader
	inline std::vector<ShaderCache::Job> ForStart(int a_fogSampling)
	{
		auto jobs = WindSim::ShaderJobs(a_fogSampling);
		for (auto& j : Raymarch()) jobs.push_back(std::move(j));
		return jobs;
	}

	// what is shipped: both FogSampling variants' wind kernels and every raymarch shader
	inline std::vector<ShaderCache::Job> Shipped()
	{
		auto jobs = WindSim::ShaderJobs(0);
		for (auto& j : WindSim::ShaderJobs(1)) jobs.push_back(std::move(j));
		for (auto& j : Raymarch()) jobs.push_back(std::move(j));
		return jobs;
	}
}
