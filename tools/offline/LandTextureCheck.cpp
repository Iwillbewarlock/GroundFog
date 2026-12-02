// Offline unit, boundary, seam, and CPU performance checks for src/LandTextureRules.h and PlacementRules::Build
// surface-blend integration. Registered in FogShaderCheck.cpp (also runnable alone via `--ltex-only`).

#include "LandTextureRules.h"
#include "PlacementRules.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace
{
	int g_ltFail = 0;

	void LtCheck(bool a_ok, const char* a_name, const std::string& a_detail)
	{
		std::printf("%s [ltex] %s : %s\n", a_ok ? "PASS" : "FAIL", a_name, a_detail.c_str());
		if (!a_ok) {
			++g_ltFail;
		}
	}

	void TestClassifyAndFallbacks()
	{
		using F = LandTextureRules::SurfaceFamily;
		struct Case
		{
			const char* edid;
			const char* tx00;
			const char* mat;
			F           want;
		};
		const Case cases[] = {
			// Vanilla & DLC critical edge cases
			{ "LFrozenMarshGrass01", "Landscape\\FrozenMarshGrass01.dds", "MaterialGrass", F::kMarsh },
			{ "LFrozenMarshIce01", "Landscape\\FrozenMarshIce01.dds", "MaterialIce", F::kMarsh },
			{ "LFrozenMarshLichen01NoGrass", "Landscape\\FrozenMarshLichen01.dds", "MaterialDirt", F::kMarsh },
			{ "LFrozenMarshDirtSlopes01", "Landscape\\FrozenMarshDirtSlopes01.dds", "MaterialDirt", F::kMarsh },
			{ "LVolcanicAsh01", "Landscape\\DLC02\\VolcanicAsh01.dds", "MaterialDirt", F::kAsh },
			{ "LVolcanicAshTundra04", "Landscape\\DLC02\\VolcanicAshTundra04.dds", "MaterialDirt", F::kAsh },
			{ "LVolcanicAshRocks01_NoRocks", "Landscape\\DLC02\\VolcanicAshRocks01.dds", "MaterialBrokenStone", F::kAsh },
			{ "LVolcanicTundraMineralPool01", "Landscape\\VolcanicTundraMineralPool01.dds", "MaterialMud", F::kVolcanic },
			{ "LVolcanicTundraDirt01", "Landscape\\VolcanicTundraDirt01.dds", "MaterialDirt", F::kVolcanic },
			{ "LRiverMud01", "Landscape\\RiverMud01.dds", "MaterialMud", F::kRiverbed },
			{ "LRiverBottom01NoGrass", "Landscape\\RiverBottom01.dds", "MaterialMud", F::kRiverbed },
			{ "LCoastOceanFloor01", "Landscape\\CoastOceanFloor01.dds", "MaterialMud", F::kRiverbed },
			{ "LDirtPath01", "Landscape\\DirtPath01.dds", "MaterialDirt", F::kRoad },
			{ "LSnowCobble01", "Landscape\\SnowStone01.dds", "MaterialStone", F::kRoad },
			{ "LReachMossyRocks01", "Landscape\\ReachMossyRocks01.dds", "MaterialBrokenStone", F::kDefault },
			{ "LFallForestRocks01NoRocks", "Landscape\\FallForestRocks01.dds", "MaterialGravel", F::kRock },
			{ "LRocks01NoRocks", "Landscape\\Rocks01.dds", "MaterialBrokenStone", F::kRock },
			{ "LDLC01SoulCairnBones01", "Landscape\\DLC01\\SoulCairnBones01.dds", "MaterialBrokenStone", F::kRock },
			{ "LSnow01", "Landscape\\Snow01.dds", "MaterialSnow", F::kSnow },
			{ "LGrassSnow01", "Landscape\\GrassSnow01.dds", "MaterialSnow", F::kSnow },
			{ "LPineForest03", "Landscape\\PineForest03.dds", "MaterialGrass", F::kForest },
			{ "LFallForestLeaves01", "Landscape\\FallForestLeaves01.dds", "MaterialGrass", F::kForest },
			{ "LWinterForestLeaves01", "Landscape\\DLC01\\WinterForestLeaves01.dds", "MaterialGrass", F::kForest },
			{ "LReachMoss01", "Landscape\\ReachMoss01.dds", "MaterialGrass", F::kForest },
			{ "LTundra02", "Landscape\\Tundra02.dds", "MaterialGrass", F::kGrass },
			{ "LFieldGrass01", "Landscape\\FieldGrass01.dds", "MaterialGrass", F::kGrass },
			{ "LCoastBeach01", "Landscape\\CoastBeach01.dds", "MaterialSand", F::kDirt },
			{ "LDirt02", "Landscape\\Dirt02.dds", "MaterialDirt", F::kDirt },
			// No-po3-Tweaks fallback (empty EditorID -> TX00 -> MNAM)
			{ "", "Landscape\\PineForest02.dds", "MaterialGrass", F::kForest },
			{ "", "Landscape\\FrozenMarshGrass01.dds", "MaterialGrass", F::kMarsh },
			{ "", "Landscape\\DLC02\\VolcanicAsh02.dds", "MaterialDirt", F::kAsh },
			{ "", "Landscape\\CaveBaseGround01.dds", "MaterialDirt", F::kDirt },
			{ "", "", "MaterialSnow", F::kSnow },
			{ "", "", "MaterialBrokenStone", F::kRock },
			{ "", "", "MaterialGrass", F::kGrass },
			// False-positive substring guards (Claude D2)
			{ "LDefenseFloor01", "", "", F::kDefault },
			{ "LWashBasin01", "", "", F::kDefault },
			{ "LDeviceFloor01", "", "", F::kDefault },
			{ "LStonehillsField01", "", "", F::kDefault },
			{ "LCustomAsh01", "", "", F::kAsh },
			{ "LGlacial_Ice_01", "", "", F::kSnow },
		};
		int         wrong = 0;
		std::string firstBad;
		for (const auto& c : cases) {
			const auto got = LandTextureRules::Classify(c.edid, c.tx00, c.mat);
			if (got != c.want) {
				++wrong;
				if (firstBad.empty()) {
					firstBad = std::string(c.edid) + "/" + c.tx00 + " got " + LandTextureRules::FamilyName(got) + " want " +
					           LandTextureRules::FamilyName(c.want);
				}
			}
		}
		const bool marshMatch = PlacementRules::IsMarshLand("LFrozenMarshIce01") && !PlacementRules::IsMarshLand("LRiverMud01") &&
		                        !PlacementRules::IsMarshLand("LDefenseFloor01");
		LtCheck(wrong == 0 && marshMatch, "classify vanilla/DLC, TX00/MNAM fallbacks, and substring guards",
			wrong == 0 ? (std::to_string(std::size(cases)) + "/" + std::to_string(std::size(cases)) + " exact") : firstBad);
	}

	void TestSignedBytesAndEngineLayers()
	{
		// Verify uint8_t interpretation of int8_t percents (-1 == 255, -128 == 128), EngineLayers = 6 (overlay[0..4]
		// rendered, percents[5] counted in sumAll6 for w0 only), and sum > 255 normalization.
		std::vector<std::int8_t> percents(4 * LandTextureRules::kQuadVerts * LandTextureRules::kOverlayBytes, 0);
		LandTextureRules::QuadSlots slots{};
		slots.base[0] = 1;       // grass
		slots.overlay[0][0] = 2; // marsh
		slots.overlay[0][1] = 3; // rock
		slots.overlay[0][2] = LandTextureRules::kInvalidSlot;
		slots.overlay[0][3] = 0; // FormID 0 -> default land texture (idx 0)
		slots.overlay[0][4] = LandTextureRules::kInvalidSlot;
		slots.percents = percents.data();

		// Case A: vertex (0,0) in Q0 has percents[0] = -1 (255 as uint8_t) -> 100% overlay[0] (idx 2)
		percents[0] = static_cast<std::int8_t>(255);
		auto cFull = LandTextureRules::SampleQuadBlend(slots, 0.0f, 0.0f, false);
		const bool ok255 = cFull.valid == 1 && cFull.texIdx[0] == 2 && cFull.weight[0] == 255;

		// Case B: sum > 255 (1.30x = 332): ov0=200 (-56), ov1=100, ov3(FormID0)=32 -> w0=0, normalized 200:100:32
		std::fill(percents.begin(), percents.end(), 0);
		percents[0] = static_cast<std::int8_t>(200);
		percents[1] = static_cast<std::int8_t>(100);
		percents[3] = static_cast<std::int8_t>(32);
		auto cOver = LandTextureRules::SampleQuadBlend(slots, 0.0f, 0.0f, false);
		int  wSum = 0, w2 = 0, w3 = 0, w0Idx = 0;
		for (int k = 0; k < 4; ++k) {
			wSum += cOver.weight[k];
			if (cOver.texIdx[k] == 2) w2 += cOver.weight[k];
			if (cOver.texIdx[k] == 3) w3 += cOver.weight[k];
			if (cOver.texIdx[k] == 0) w0Idx += cOver.weight[k];
		}
		const bool okOver = cOver.valid == 1 && wSum == 255 && std::abs(w2 - 154) <= 1 && std::abs(w3 - 77) <= 1 && std::abs(w0Idx - 25) <= 1;

		// Case C: 6th byte percents[5] = 145 with ov0 = 55 gives sumAll6 = 200 -> base w0 = 55, ov0 = 55 (50/50); 6th slot itself not added
		std::fill(percents.begin(), percents.end(), 0);
		percents[0] = static_cast<std::int8_t>(55);
		percents[5] = static_cast<std::int8_t>(145);
		auto cSix = LandTextureRules::SampleQuadBlend(slots, 0.0f, 0.0f, false);
		int  wBase = 0, wOv0 = 0;
		for (int k = 0; k < 4; ++k) {
			if (cSix.texIdx[k] == 1) wBase += cSix.weight[k];
			if (cSix.texIdx[k] == 2) wOv0 += cSix.weight[k];
		}
		const bool okSix = cSix.valid == 1 && std::abs(wBase - 128) <= 1 && std::abs(wOv0 - 127) <= 1;

		// Case D: default-only quadrant (base=0, all overlays kInvalidSlot) must still sample valid=1 (Claude review #1).
		std::fill(percents.begin(), percents.end(), 0);
		LandTextureRules::QuadSlots defOnly{};
		defOnly.percents = percents.data();
		const auto cDef = LandTextureRules::SampleQuadBlend(defOnly, 512.0f, 512.0f, true);
		const bool okDef = cDef.valid == 1 && cDef.texIdx[0] == 0 && cDef.weight[0] == 255;

		LtCheck(ok255 && okOver && okSix && okDef, "int8->uint8 percents, sum>255, FormID0, EngineLayers=6, default-only quad",
			"full255=" + std::to_string(cFull.weight[0]) + " over(2/3/0)=" + std::to_string(w2) + "/" + std::to_string(w3) + "/" + std::to_string(w0Idx) +
				" sixth(base/ov0)=" + std::to_string(wBase) + "/" + std::to_string(wOv0) + " defOnly=" + std::to_string(cDef.valid));
	}

	void TestInternalQuadSeamAveraging()
	{
		// Extreme mismatch across internal quadrant borders: Q0 = marsh (2.0), Q1 = rock (0.616), Q2 = forest (0.882), Q3 = snow (0.651).
		std::vector<std::int8_t> percents(4 * LandTextureRules::kQuadVerts * LandTextureRules::kOverlayBytes, 0);
		LandTextureRules::QuadSlots slots{};
		slots.base[0] = 1; // marsh
		slots.base[1] = 2; // rock
		slots.base[2] = 3; // forest
		slots.base[3] = 4; // snow
		slots.percents = percents.data();

		const std::vector<float>        texMult = { 0.70f, 2.00f, 0.616f, 0.882f, 0.651f };
		const std::vector<std::uint8_t> texMarsh = { 0, 1, 0, 0, 0 };
		auto evalAt = [&](float a_x, float a_y, bool a_avg) {
			const auto         c = LandTextureRules::SampleQuadBlend(slots, a_x, a_y, a_avg);
			std::vector<float> m;
			LandTextureRules::EvaluateSurfaceGrid(std::span{ &c, 1 }, texMult, texMarsh, m);
			return m[0];
		};

		// X seam (Q0 vs Q1) at lx = 2048 +- 0.05, ly = 1024
		const float rawXDiff = std::fabs(evalAt(2047.95f, 1024.0f, false) - evalAt(2048.05f, 1024.0f, false));
		const float avgXDiff = std::fabs(evalAt(2047.95f, 1024.0f, true) - evalAt(2048.05f, 1024.0f, true));

		// Centre corner (all 4 quads meet at 2048, 2048)
		const float c0 = evalAt(2047.95f, 2047.95f, true);
		const float c1 = evalAt(2048.05f, 2047.95f, true);
		const float c2 = evalAt(2047.95f, 2048.05f, true);
		const float c3 = evalAt(2048.05f, 2048.05f, true);
		const float centerSpread = std::max({ c0, c1, c2, c3 }) - std::min({ c0, c1, c2, c3 });

		LtCheck(rawXDiff > 1.3f && avgXDiff < 0.02f && centerSpread < 0.02f, "internal quadrant seam averaging eliminates X/Y/centre jump",
			"rawXDiff=" + std::to_string(rawXDiff) + " -> avgXDiff=" + std::to_string(avgXDiff) + ", centreSpread=" + std::to_string(centerSpread));
	}

	void TestSettingsReloadAndOverridesZeroRequery()
	{
		// Same settings-free SurfaceCell grid evaluated under different Settings / [LandTextureOverrides] without re-sampling.
		std::vector<LandTextureRules::SurfaceCell> cells(2);
		cells[0].valid = 1;
		cells[0].texIdx[0] = 1; // LTundra02 (grass)
		cells[0].weight[0] = 255;
		cells[1].valid = 1;
		cells[1].texIdx[0] = 2; // LPineForest03 (forest)
		cells[1].weight[0] = 128;
		cells[1].texIdx[1] = 3; // LFrozenMarshGrass01 (marsh)
		cells[1].weight[1] = 127;

		const auto overrides = LandTextureRules::ParseOverrides({
			{ "LTundra02", "1.25" },
			{ "pineforest03", "0.50" }, // matched via TX00 stem
			{ "bad", "not_a_number" }
		});
		float      ov1 = 0.0f, ov2 = 0.0f;
		const bool hit1 = LandTextureRules::LookupOverride(overrides, "LTundra02", "Landscape\\Tundra02.dds", ov1);
		const bool hit2 = LandTextureRules::LookupOverride(overrides, "", "Landscape\\PineForest03.dds", ov2);

		// First evaluation: defaults (no overrides, land=0.7, marsh=2.0, strength=1.0)
		const std::vector<float>        mDefault = {
            0.70f,
            LandTextureRules::EffectiveMultiplier(LandTextureRules::SurfaceFamily::kGrass, 0.70f, 2.0f, 1.0f),
            LandTextureRules::EffectiveMultiplier(LandTextureRules::SurfaceFamily::kForest, 0.70f, 2.0f, 1.0f),
            LandTextureRules::EffectiveMultiplier(LandTextureRules::SurfaceFamily::kMarsh, 0.70f, 2.0f, 1.0f),
        };
		const std::vector<std::uint8_t> isMarsh = { 0, 0, 0, 1 };
		std::vector<float>              out1, out2, marshShare;
		LandTextureRules::EvaluateSurfaceGrid(cells, mDefault, isMarsh, out1, &marshShare);

		// Second evaluation: reloaded INI with overrides + marsh=1.5 (zero terrain re-query)
		const std::vector<float> mReloaded = {
			0.70f,
			LandTextureRules::EffectiveMultiplier(LandTextureRules::SurfaceFamily::kGrass, 0.70f, 1.5f, 1.0f, hit1, ov1),
			LandTextureRules::EffectiveMultiplier(LandTextureRules::SurfaceFamily::kForest, 0.70f, 1.5f, 1.0f, hit2, ov2),
			LandTextureRules::EffectiveMultiplier(LandTextureRules::SurfaceFamily::kMarsh, 0.70f, 1.5f, 1.0f),
		};
		LandTextureRules::EvaluateSurfaceGrid(cells, mReloaded, isMarsh, out2);

		const float expectMix2 = (128.0f * 0.50f + 127.0f * 1.50f) / 255.0f;
		// Verify marshShare 0.5 threshold flips diagnostic Kind::kMarshLand cleanly (Claude review #4: 127/255 < 0.5 vs 128/255 >= 0.5).
		std::vector<LandTextureRules::SurfaceCell> threshCells(2);
		threshCells[0].valid = 1;
		threshCells[0].texIdx[0] = 2; threshCells[0].weight[0] = 128;
		threshCells[0].texIdx[1] = 3; threshCells[0].weight[1] = 127; // marsh 49.8%
		threshCells[1].valid = 1;
		threshCells[1].texIdx[0] = 2; threshCells[1].weight[0] = 127;
		threshCells[1].texIdx[1] = 3; threshCells[1].weight[1] = 128; // marsh 50.2%
		std::vector<float> threshM, threshShare;
		LandTextureRules::EvaluateSurfaceGrid(threshCells, mDefault, isMarsh, threshM, &threshShare);
		const bool okThresh = threshShare[0] < 0.5f && threshShare[1] >= 0.5f;

		const bool  ok = hit1 && hit2 && okThresh && std::fabs(out1[0] - 0.70f * 1.07f) < 1e-4f && std::fabs(out2[0] - 1.25f) < 1e-4f &&
		                 std::fabs(out2[1] - expectMix2) < 1e-4f && std::fabs(marshShare[1] - 127.0f / 255.0f) < 1e-3f;
		LtCheck(ok, "INI reload, [LandTextureOverrides], and marshShare 0.5 threshold with zero terrain re-query",
			"tundra " + std::to_string(out1[0]) + "->" + std::to_string(out2[0]) + ", mix " + std::to_string(out1[1]) + "->" + std::to_string(out2[1]) +
				", marshThresh " + std::to_string(threshShare[0]) + "/" + std::to_string(threshShare[1]));
	}

	void TestZeroLandSentinelAndFallbackContinuity()
	{
		using PlacementRules::Kind;
		constexpr int   n = 33;
		constexpr float cell = 64.0f;
		// 1) GPT #3: Land = 0.0f must be treated as a valid multiplier (NOT as fallback pulling marsh blur in).
		{
			std::vector<float> g(n * n, 0.0f);
			std::vector<Kind>  k(n * n, Kind::kLand);
			std::vector<float> surf(n * n, 0.0f); // valid 0.0f land
			for (int y = 0; y < n; ++y)
				for (int x = 0; x < n / 2; ++x) {
					k[y * n + x] = Kind::kMarshLand;
					surf[y * n + x] = 2.0f;
				}
			PlacementRules::Params pp;
			pp.land = 0.0f;
			pp.marshLand = 2.0f;
			pp.poolRadius = 0.0f;
			const auto out = PlacementRules::Build(g, k, surf, n, cell, pp);
			const float dryBesideMarsh = out[(n / 2) * n + (n / 2 + 1)][0];
			LtCheck(std::fabs(dryBesideMarsh) < 1e-6f, "Land=0.0 valid multiplier does not fall back to marsh blur (GPT #3)",
				"dry beside marsh=" + std::to_string(dryBesideMarsh) + " (expected 0.0)");
		}

		// 2) Claude E + GPT #2: 49% marsh / 51% grass (surface=1.337, Kind=kLand) next to unloaded fallback (kNoSurface).
		// Without sumS/sumSC the border jumped 1.337 -> 0.700 (step 0.637). With sumS/sumSC it blends continuously.
		{
			std::vector<float> g(n * n, 0.0f);
			std::vector<Kind>  k(n * n, Kind::kLand);
			std::vector<float> surf(n * n, LandTextureRules::kNoSurface);
			for (int y = 0; y < n; ++y)
				for (int x = 0; x < 16; ++x) surf[y * n + x] = 1.337f;
			PlacementRules::Params pp;
			pp.land = 0.70f;
			pp.marshLand = 2.00f;
			pp.poolRadius = 0.0f;
			const auto  out = PlacementRules::Build(g, k, surf, n, cell, pp);
			const int   row = n / 2;
			const float loadedEdge = out[row * n + 15][0];
			const float fbFirst = out[row * n + 16][0];
			const float fbMid = out[row * n + 20][0];
			const float fbFar = out[row * n + 32][0];
			float       maxStep = 0.0f;
			for (int x = 15; x < 32; ++x) {
				maxStep = std::max(maxStep, std::fabs(out[row * n + x][0] - out[row * n + x + 1][0]));
			}
			const bool ok = std::fabs(loadedEdge - 1.337f) < 1e-4f && fbFirst > 0.95f && fbFirst > fbMid && fbMid > fbFar &&
			                std::fabs(fbFar - 0.70f) < 1e-4f && maxStep < 0.36f;
			LtCheck(ok, "fallback boundary sumS/sumSC blends smoothly instead of 0.637 jump (Claude E / GPT #2)",
				"loaded=" + std::to_string(loadedEdge) + " fb0=" + std::to_string(fbFirst) + " fb4=" + std::to_string(fbMid) +
					" fbFar=" + std::to_string(fbFar) + " maxStep=" + std::to_string(maxStep));
		}

		// 3) Legacy bit-identical when surface span is empty (TextureBlend = 0) + strength = 0 keeps dry uniform.
		{
			std::vector<float> g(n * n, 0.0f);
			std::vector<Kind>  k(n * n, Kind::kLand);
			for (int y = 0; y < n; ++y)
				for (int x = 0; x < 10; ++x) k[y * n + x] = Kind::kMarshLand;
			PlacementRules::Params pp;
			pp.poolRadius = 0.0f;
			const auto a = PlacementRules::Build(g, k, n, cell, pp);
			const auto b = PlacementRules::Build(g, k, std::span<const float>{}, n, cell, pp);
			const bool bitSame = a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0;
			const float fZero = LandTextureRules::EffectiveMultiplier(LandTextureRules::SurfaceFamily::kForest, 0.70f, 2.0f, 0.0f);
			const float rZero = LandTextureRules::EffectiveMultiplier(LandTextureRules::SurfaceFamily::kRock, 0.70f, 2.0f, 0.0f);
			LtCheck(bitSame && std::fabs(fZero - 0.70f) < 1e-6f && std::fabs(rZero - 0.70f) < 1e-6f,
				"TextureBlend=0 bit-identical to legacy & TextureBlendStrength=0 keeps dry land uniform",
				std::string(bitSame ? "bit-identical" : "DIFF") + ", strength0 forest=" + std::to_string(fZero) + " rock=" + std::to_string(rZero));
		}
	}

	void TestNormalizationOrderAndCpuBenchmark()
	{
		// 1) GPT #6: measure difference between per-vertex normalization + bilinear vs raw-weight bilinear + normalization
		// on a realistic >255 sum boundary (vertex0: marsh=255 sum=255; vertex1: grass=200 + dirt=132 sum=332).
		std::vector<std::int8_t> percents(4 * LandTextureRules::kQuadVerts * LandTextureRules::kOverlayBytes, 0);
		LandTextureRules::QuadSlots slots{};
		slots.base[0] = 1;       // grass
		slots.overlay[0][0] = 2; // marsh
		slots.overlay[0][1] = 3; // dirt
		slots.percents = percents.data();
		// v0 = (0,0): marsh = 255
		percents[0] = static_cast<std::int8_t>(255);
		// v1 = (1,0): base=0, marsh=0, dirt=132, plus ov2(grass)=200 -> sum=332
		slots.overlay[0][2] = 1;
		percents[1 * 6 + 1] = static_cast<std::int8_t>(132);
		percents[1 * 6 + 2] = static_cast<std::int8_t>(200);

		const std::vector<float>        texMult = { 0.70f, 0.749f, 2.00f, 0.693f };
		const std::vector<std::uint8_t> texMarsh = { 0, 0, 1, 0 };
		float                           maxNormDiff = 0.0f;
		for (int i = 0; i <= 16; ++i) {
			const float        x = static_cast<float>(i) * 8.0f;
			const auto         cVert = LandTextureRules::SampleQuadBlend(slots, x, 0.0f, false);
			const auto         cRaw = LandTextureRules::SampleQuadBlendRawFirst(slots, x, 0.0f);
			std::vector<float> mV, mR;
			LandTextureRules::EvaluateSurfaceGrid(std::span{ &cVert, 1 }, texMult, texMarsh, mV);
			LandTextureRules::EvaluateSurfaceGrid(std::span{ &cRaw, 1 }, texMult, texMarsh, mR);
			maxNormDiff = std::max(maxNormDiff, std::fabs(mV[0] - mR[0]));
		}
		LtCheck(maxNormDiff < 0.15f && maxNormDiff > 0.01f, "normalization-order diff measured on sum=332 marsh edge (GPT #6)",
			"max |vertNorm - rawNorm| = " + std::to_string(maxNormDiff) + " (documented bilinear fog approx)");

		// 2) CPU performance measurement at production 193x193 grid size.
		constexpr int   N = 193;
		constexpr float cell = 64.0f;
		using Clock = std::chrono::steady_clock;

		// Measure 1,024 SampleQuadBlend calls (full 1-frame kFillBudgetPerFrame)
		const auto tSample0 = Clock::now();
		volatile std::uint32_t sink = 0;
		for (int i = 0; i < 1024; ++i) {
			const float x = static_cast<float>((i * 73) % 4096);
			const float y = static_cast<float>((i * 137) % 4096);
			const auto  c = LandTextureRules::SampleQuadBlend(slots, x, y, true);
			sink += c.weight[0];
		}
		const double sample1024Us = std::chrono::duration<double, std::micro>(Clock::now() - tSample0).count();

		// Measure 193x193 EvaluateSurfaceGrid + PlacementRules::Build (legacy vs surface)
		std::vector<float> g(N * N, 0.0f);
		std::vector<PlacementRules::Kind> k(N * N, PlacementRules::Kind::kLand);
		std::vector<LandTextureRules::SurfaceCell> sc(N * N);
		for (int y = 0; y < N; ++y) {
			for (int x = 0; x < N; ++x) {
				const std::size_t idx = static_cast<std::size_t>(y) * N + x;
				g[idx] = 200.0f * std::sin(static_cast<float>(x) * 0.08f) * std::cos(static_cast<float>(y) * 0.08f);
				sc[idx].valid = (x < N - 8) ? 1 : 0; // include unloaded border band
				sc[idx].texIdx[0] = static_cast<std::uint16_t>((x + y) % 3 + 1);
				sc[idx].weight[0] = 180;
				sc[idx].texIdx[1] = 1;
				sc[idx].weight[1] = 75;
			}
		}
		std::vector<float> surfF, marshShare;
		const auto         tEval0 = Clock::now();
		for (int it = 0; it < 10; ++it) {
			LandTextureRules::EvaluateSurfaceGrid(sc, texMult, texMarsh, surfF, &marshShare);
		}
		const double eval193Us = std::chrono::duration<double, std::micro>(Clock::now() - tEval0).count() / 10.0;

		PlacementRules::Params pp;
		const auto             tLeg0 = Clock::now();
		for (int it = 0; it < 5; ++it) {
			const auto o = PlacementRules::Build(g, k, N, cell, pp);
			sink += static_cast<std::uint32_t>(o[0][0] * 100.0f);
		}
		const double buildLegacyMs = std::chrono::duration<double, std::milli>(Clock::now() - tLeg0).count() / 5.0;

		const auto tNew0 = Clock::now();
		for (int it = 0; it < 5; ++it) {
			const auto o = PlacementRules::Build(g, k, surfF, N, cell, pp);
			sink += static_cast<std::uint32_t>(o[0][0] * 100.0f);
		}
		const double buildNewMs = std::chrono::duration<double, std::milli>(Clock::now() - tNew0).count() / 5.0;
		(void)sink;

		const double deltaMs = buildNewMs - buildLegacyMs;
		LtCheck(sample1024Us < 5000.0 && eval193Us < 5000.0 && deltaMs < 3.0, "CPU budget @ 193x193 (1024 samples, EvalGrid, Build delta)",
			"sample1024=" + std::to_string(sample1024Us) + "us, eval193x193=" + std::to_string(eval193Us) + "us, Build legacy=" +
				std::to_string(buildLegacyMs) + "ms new=" + std::to_string(buildNewMs) + "ms (delta=" + std::to_string(deltaMs) + "ms)");
	}

	void TestWaterAndMarshOnly()
	{
		constexpr int   n = 19;
		constexpr float cell = 64.0f;
		std::vector<float>                g(n * n, 100.0f);
		std::vector<PlacementRules::Kind> k(n * n, PlacementRules::Kind::kLand);
		std::vector<float>                surf(n * n, 0.7f);
		std::vector<float>                marsh(n * n, 0.0f);
		// Lake at (4,9), marsh patch with continuous share at (14,9) and (15,9), unknown cell at (9,2), dry bowl at (9,15).
		k[9 * n + 4] = PlacementRules::Kind::kLake;
		g[9 * n + 4] = 90.0f;
		surf[9 * n + 14] = 1.35f;
		marsh[9 * n + 14] = 0.5f;
		surf[9 * n + 15] = 2.0f;
		marsh[9 * n + 15] = 1.0f;
		g[2 * n + 9] = -1.0e30f;   // unknown cell
		g[15 * n + 9] = 40.0f;     // deep dry hollow (would pool in normal mode)

		PlacementRules::Params ppOff;
		ppOff.shoreDistance = 256.0f;   // band = 4 cells
		ppOff.waterAndMarshOnly = false;
		const auto outOffNoMarsh = PlacementRules::Build(g, k, surf, n, cell, ppOff);
		const auto outOffWithMarsh = PlacementRules::Build(g, k, surf, n, cell, ppOff, marsh);
		bool       bitIdentical = (outOffNoMarsh == outOffWithMarsh);

		PlacementRules::Params ppOn = ppOff;
		ppOn.waterAndMarshOnly = true;
		const auto outOn = PlacementRules::Build(g, k, surf, n, cell, ppOn, marsh);

		const float vLake = outOn[9 * n + 4][0];
		const float vShore1 = outOn[9 * n + 5][0];
		const float vShore2 = outOn[9 * n + 6][0];
		const float vShore3 = outOn[9 * n + 7][0];
		const float vShore4 = outOn[9 * n + 8][0];
		const float vDryBeyond = outOn[9 * n + 10][0];
		const float vMarshHalf = outOn[9 * n + 14][0];
		const float vMarshFull = outOn[9 * n + 15][0];
		const float vUnknown = outOn[2 * n + 9][0];
		const float vDryPool = outOn[15 * n + 9][3];
		bool        borderAllZero = true;
		for (int i = 0; i < n; ++i) {
			if (outOn[i][0] != 0.0f || outOn[(n - 1) * n + i][0] != 0.0f || outOn[i * n][0] != 0.0f || outOn[i * n + (n - 1)][0] != 0.0f) {
				borderAllZero = false;
			}
		}
		const bool ok = bitIdentical && vLake > 1.5f && vShore1 > vShore2 && vShore2 > vShore3 && vShore3 > 0.0f && vShore4 == 0.0f &&
		                vDryBeyond == 0.0f && vMarshHalf > 0.1f && vMarshFull > vMarshHalf &&
		                vUnknown == 0.0f && vDryPool == 0.0f && borderAllZero;
		LtCheck(ok, "WaterAndMarshOnly keeps water/marsh/fading shore, zeroes dry land/unknown/pools/border",
			"lake=" + std::to_string(vLake) + " shore1/2/3/4=" + std::to_string(vShore1) + "/" + std::to_string(vShore2) + "/" +
				std::to_string(vShore3) + "/" + std::to_string(vShore4) + " dry=" + std::to_string(vDryBeyond) + " marsh0.5/1=" + std::to_string(vMarshHalf) + "/" +
				std::to_string(vMarshFull) + " unk=" + std::to_string(vUnknown) + " pool=" + std::to_string(vDryPool) +
				" border0=" + std::to_string(borderAllZero));
	}
}

int RunLandTextureChecks()
{
	g_ltFail = 0;
	TestClassifyAndFallbacks();
	TestSignedBytesAndEngineLayers();
	TestInternalQuadSeamAveraging();
	TestSettingsReloadAndOverridesZeroRequery();
	TestZeroLandSentinelAndFallbackContinuity();
	TestNormalizationOrderAndCpuBenchmark();
	TestWaterAndMarshOnly();
	return g_ltFail;
}
