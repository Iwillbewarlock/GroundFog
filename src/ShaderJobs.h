#pragma once

// Every shader the plugin compiles, with the exact source assembled by RaymarchSource.
// The renderer, background job and tools/offline/ShaderPack.cpp share that construction,
// including GF_INDOOR variants and cache keys, so they cannot drift apart. No game dependency.

#include "RaymarchShaders.h"
#include "ShaderCache.h"
#include "WindSim.h"

#include <string>
#include <vector>

namespace ShaderJobs
{
	// The define is part of the source and therefore of ShaderCache's memory/disk key.
	// Renderer and ShaderPack must use this exact construction; -1 is the offline runtime variant.
	inline std::string RaymarchSource(const char* a_body, int a_indoor = -1)
	{
		std::string source;
		if (a_indoor >= 0) source = a_indoor ? "#define GF_INDOOR 1\n" : "#define GF_INDOOR 0\n";
		source += RaymarchShaders::kCommon;
		source += a_body;
		return source;
	}

	inline std::vector<ShaderCache::Job> Raymarch()
	{
		std::vector<ShaderCache::Job> jobs;
		auto add = [&](const char* a_body, const char* a_target, int a_indoor = -1) {
			jobs.push_back({ RaymarchSource(a_body, a_indoor), "main", a_target, "GroundFogRay" });
		};
		add(RaymarchShaders::kVS, "vs_5_0");
		for (int indoor = 0; indoor < 2; ++indoor) {
			add(RaymarchShaders::kMarchPS, "ps_5_0", indoor);
			add(RaymarchShaders::kCompositePS, "ps_5_0", indoor);
			add(RaymarchShaders::kCompositeSplitAPS, "ps_5_0", indoor);
			add(RaymarchShaders::kCompositeSplitAFarPS, "ps_5_0", indoor);
			add(RaymarchShaders::kCompositeSplitBPS, "ps_5_0", indoor);
			add(RaymarchShaders::kGlowPS, "ps_5_0", indoor);
		}
		add(RaymarchShaders::kProbeCS, "cs_5_0");
		add(RaymarchShaders::kCoverPS, "ps_5_0");
		add(RaymarchShaders::kCoverFlagPS, "ps_5_0");
		add(RaymarchShaders::kBlurPS, "ps_5_0");
		add(RaymarchShaders::kFarFogPS, "ps_5_0", 0);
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
