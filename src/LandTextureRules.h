#pragma once

// Outdoor ground fog surface multipliers from Skyrim landscape texture blends (TESObjectLAND::LoadedLandData).
// Pure header (no game types): Terrain.cpp extracts the 128-unit vertex weights and LTEX metadata into settings-free
// SurfaceCell records; FogRenderer maps the LTEX table through current Settings on every build; PlacementRules::Build
// consumes the evaluated per-cell multiplier with continuous fallback blending. Offline tests: LandTextureCheck.cpp.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace LandTextureRules
{
	inline constexpr std::uint16_t kInvalidSlot = 0xFFFFu;
	inline constexpr int           kQuadGrid = 17;
	inline constexpr int           kQuadVerts = kQuadGrid * kQuadGrid;   // 289
	inline constexpr int           kOverlayBytes = 6;                    // LoadedLandData::percents[4][289][6]
	inline constexpr int           kRenderedOverlays = 5;                // EngineLayers = 6: base + quadTextures[q][0..4]
	inline constexpr float         kCellUnits = 4096.0f;
	inline constexpr float         kQuadUnits = 2048.0f;
	inline constexpr float         kVertexUnits = 128.0f;
	inline constexpr float         kNoSurface = -1.0f;   // sentinel for PlacementRules::Build (0.0f is a valid multiplier)

	enum class SurfaceFamily : std::uint8_t
	{
		kDefault = 0,
		kMarsh,
		kAsh,
		kVolcanic,
		kRiverbed,
		kRoad,
		kRock,
		kSnow,
		kForest,
		kGrass,
		kDirt,
		kCount
	};

	inline const char* FamilyName(SurfaceFamily a_f)
	{
		constexpr const char* names[] = { "default", "marsh", "ash", "volcanic", "riverbed", "road", "rock", "snow", "forest", "grass", "dirt" };
		const auto            i = static_cast<std::size_t>(a_f);
		return i < std::size(names) ? names[i] : "?";
	}

	inline std::string LowerAscii(std::string_view a_s)
	{
		std::string out(a_s);
		for (auto& c : out) {
			c = static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c);
		}
		return out;
	}

	inline std::string_view TrimAscii(std::string_view a_s)
	{
		constexpr std::string_view kWs = " \t\r\n";
		const auto                 a = a_s.find_first_not_of(kWs);
		if (a == std::string_view::npos) return {};
		return a_s.substr(a, a_s.find_last_not_of(kWs) - a + 1);
	}

	// File stem of a diffuse path (e.g. "Landscape\\PineForest02.dds" -> "pineforest02"), lower case.
	inline std::string PathStemLower(std::string_view a_path)
	{
		std::string s = LowerAscii(a_path);
		for (auto& c : s) {
			if (c == '\\') c = '/';
		}
		if (const auto slash = s.find_last_of('/'); slash != std::string::npos) {
			s.erase(0, slash + 1);
		}
		if (const auto dot = s.find_last_of('.'); dot != std::string::npos) {
			s.resize(dot);
		}
		return s;
	}

	inline bool ContainsAny(std::string_view a_lower, std::initializer_list<std::string_view> a_words)
	{
		for (const auto w : a_words) {
			if (a_lower.find(w) != std::string_view::npos) return true;
		}
		return false;
	}

	// Token-safe match for short words ("ash", "ice") so "wash"/"lash"/"device"/"slice" do not false-match,
	// while CamelCase boundaries ("LCustomAsh01", "LGlacialIce01") and non-letter/digit boundaries ("_ash", "ash01") match.
	inline bool HasBoundedWord(std::string_view a_original, std::string_view a_lower, std::string_view a_word)
	{
		auto isLower = [](char c) { return c >= 'a' && c <= 'z'; };
		auto isUpper = [](char c) { return c >= 'A' && c <= 'Z'; };
		auto isLetter = [&](char c) { return isLower(c) || isUpper(c); };
		for (std::size_t pos = a_lower.find(a_word); pos != std::string_view::npos; pos = a_lower.find(a_word, pos + 1)) {
			const bool leftOk = (pos == 0) || !isLetter(a_original[pos - 1]) || (isLower(a_original[pos - 1]) && isUpper(a_original[pos]));
			const std::size_t end = pos + a_word.size();
			const bool rightOk = (end == a_lower.size()) || !isLetter(a_original[end]) || isUpper(a_original[end]);
			if (leftOk && rightOk) return true;
		}
		return false;
	}

	// Unified marsh-land predicate shared with PlacementRules::IsMarshLand.
	inline bool IsMarshName(std::string_view a_text)
	{
		return ContainsAny(LowerAscii(a_text), { "marsh", "swamp", "bog" });
	}

	// Classifies an LTEX EditorID or diffuse texture path (TX00). Returns std::nullopt when no rule matched
	// (so Classify can fall back to TX00 / MNAM), and std::optional{kDefault} when intentionally neutral (e.g. moss+rock).
	// Priority separates:
	//  - LFrozenMarsh* -> kMarsh (before snow/ice; Hjaalmarch uses LFrozenMarsh* as its only marsh textures)
	//  - LVolcanicAsh* -> kAsh (before volcanic; Solstheim ash is dry, unlike Eastmarch volcanic tundra)
	//  - LRiverMud01 / LRiverBottom01 -> kRiverbed (scale 1.00 to avoid quadrant squares like LAND 00AC5F Q3)
	//  - LReachMossyRocks01 -> kDefault (explicit moss + rock compromise; must not fall through to MNAM rock)
	inline std::optional<SurfaceFamily> ClassifyTextOptional(std::string_view a_text)
	{
		if (a_text.empty()) return std::nullopt;
		const std::string s = LowerAscii(a_text);
		if (ContainsAny(s, { "marsh", "swamp", "bog" })) return SurfaceFamily::kMarsh;
		if (ContainsAny(s, { "volcanicash", "solstheimash", "ashland", "ashwaste" }) || HasBoundedWord(a_text, s, "ash")) return SurfaceFamily::kAsh;
		if (ContainsAny(s, { "mineralpool", "minerals" })) return SurfaceFamily::kVolcanic;
		if (ContainsAny(s, { "rivermud", "riverbottom", "riverbed", "oceanfloor" })) return SurfaceFamily::kRiverbed;
		if (ContainsAny(s, { "cobble", "path", "road" })) return SurfaceFamily::kRoad;
		const bool hasMoss = ContainsAny(s, { "moss", "lichen" });
		const bool hasRock = ContainsAny(s, { "rock", "cliff", "gravel", "boulder", "scree", "bones" });
		if (hasMoss && hasRock) return SurfaceFamily::kDefault;
		if (hasRock) return SurfaceFamily::kRock;
		if (ContainsAny(s, { "snow", "glacier", "frost" }) || HasBoundedWord(a_text, s, "ice")) return SurfaceFamily::kSnow;
		if (ContainsAny(s, { "pineforest", "fallforest", "winterforest", "glowingforest", "forest", "leaves", "fern", "undergrowth" }) || hasMoss) {
			return SurfaceFamily::kForest;
		}
		if (ContainsAny(s, { "volcanic" })) return SurfaceFamily::kVolcanic;
		if (ContainsAny(s, { "grass", "tundra", "meadow", "scrub" })) return SurfaceFamily::kGrass;
		if (ContainsAny(s, { "dirt", "beach", "sand", "coast", "mud" })) return SurfaceFamily::kDirt;
		return std::nullopt;
	}

	inline SurfaceFamily ClassifyText(std::string_view a_text)
	{
		return ClassifyTextOptional(a_text).value_or(SurfaceFamily::kDefault);
	}

	// Fallback when EditorID and TX00 diffuse path give no specific family (e.g. vanilla without po3 Tweaks, or LScrub01).
	inline SurfaceFamily ClassifyMaterial(std::string_view a_materialName)
	{
		if (a_materialName.empty()) return SurfaceFamily::kDefault;
		const std::string s = LowerAscii(a_materialName);
		if (ContainsAny(s, { "snow", "ice" })) return SurfaceFamily::kSnow;
		if (ContainsAny(s, { "stone", "rock", "gravel" })) return SurfaceFamily::kRock;
		if (ContainsAny(s, { "grass", "organic" })) return SurfaceFamily::kGrass;
		if (ContainsAny(s, { "dirt", "sand", "mud" })) return SurfaceFamily::kDirt;
		return SurfaceFamily::kDefault;
	}

	// Three-stage classifier: EditorID -> diffuse texture path (TX00) -> material type (MNAM).
	inline SurfaceFamily Classify(std::string_view a_editorId, std::string_view a_diffusePath, std::string_view a_materialName)
	{
		if (const auto f = ClassifyTextOptional(a_editorId)) return *f;
		if (const auto f = ClassifyTextOptional(a_diffusePath)) return *f;
		return ClassifyMaterial(a_materialName);
	}

	// Relative scale on [Placement] Land, calibrated against all 11,186 Tamriel LAND cells (12.8M dry vertices)
	// so the Tamriel-wide dry mean stays ~1.00 and [Regions] regional baselines remain unbiased.
	inline float FamilyScale(SurfaceFamily a_f)
	{
		switch (a_f) {
		case SurfaceFamily::kForest:   return 1.26f;
		case SurfaceFamily::kVolcanic: return 1.20f;
		case SurfaceFamily::kGrass:    return 1.07f;
		case SurfaceFamily::kRiverbed: return 1.00f;
		case SurfaceFamily::kDefault:  return 1.00f;
		case SurfaceFamily::kDirt:     return 0.99f;
		case SurfaceFamily::kSnow:     return 0.93f;
		case SurfaceFamily::kAsh:      return 0.92f;
		case SurfaceFamily::kRoad:     return 0.90f;
		case SurfaceFamily::kRock:     return 0.88f;
		case SurfaceFamily::kMarsh:    return 1.00f;   // unused: kMarsh uses a_marshLand directly
		default:                       return 1.00f;
		}
	}

	// Effective ground fog multiplier for one LTEX table entry given current Settings.
	inline float EffectiveMultiplier(SurfaceFamily a_f, float a_land, float a_marshLand, float a_strength, bool a_hasOverride = false,
		float a_overrideValue = 0.0f)
	{
		if (a_hasOverride) {
			return std::clamp(a_overrideValue, 0.0f, 10.0f);
		}
		if (a_f == SurfaceFamily::kMarsh) {
			return std::max(0.0f, a_marshLand);
		}
		const float s = std::clamp(a_strength, 0.0f, 2.0f);
		return std::max(0.0f, a_land * (1.0f + s * (FamilyScale(a_f) - 1.0f)));
	}

	// Parse [LandTextureOverrides] key=value pairs (keys already lower-case from Settings::Section).
	// Values: float in [0, 10]; invalid/non-finite entries are skipped.
	inline std::unordered_map<std::string, float> ParseOverrides(const std::vector<std::pair<std::string, std::string>>& a_entries)
	{
		std::unordered_map<std::string, float> out;
		for (const auto& [k, v] : a_entries) {
			const auto key = LowerAscii(TrimAscii(k));
			const auto val = TrimAscii(v);
			if (key.empty() || val.empty()) continue;
			std::string buf(val);
			char*       end = nullptr;
			const float num = std::strtof(buf.c_str(), &end);
			if (end == buf.c_str() || !std::isfinite(num)) continue;
			out[key] = std::clamp(num, 0.0f, 10.0f);
		}
		return out;
	}

	inline bool LookupOverride(const std::unordered_map<std::string, float>& a_overrides, std::string_view a_editorId, std::string_view a_diffusePath,
		float& a_out)
	{
		if (a_overrides.empty()) return false;
		if (!a_editorId.empty()) {
			if (const auto it = a_overrides.find(LowerAscii(a_editorId)); it != a_overrides.end()) {
				a_out = it->second;
				return true;
			}
		}
		if (!a_diffusePath.empty()) {
			if (const auto it = a_overrides.find(PathStemLower(a_diffusePath)); it != a_overrides.end()) {
				a_out = it->second;
				return true;
			}
		}
		return false;
	}

	// Settings-independent per-cell surface blend (16 bytes): top 4 LTEX table indices and normalized weights (sum 255).
	// Storing table indices instead of baked multipliers lets INI reloads (Land, MarshLand, TextureBlendStrength,
	// [LandTextureOverrides]) take effect immediately with zero terrain re-queries.
	struct SurfaceCell
	{
		std::uint16_t texIdx[4]{ 0, 0, 0, 0 };
		std::uint8_t  weight[4]{ 0, 0, 0, 0 };
		std::uint8_t  valid{ 0 };        // 0 = pending/fallback, 1 = sampled from LoadedLandData
		std::uint8_t  retryCount{ 0 };   // failed slow-retry attempts while valid == 0 (capped to stop infinite retries on unloaded cells)
		std::uint8_t  pad[2]{ 0, 0 };
	};
	static_assert(sizeof(SurfaceCell) == 16);

	// Compact view of one cell's LoadedLandData textures and percents (pure POD, testable offline).
	struct QuadSlots
	{
		std::uint16_t base[4]{ 0, 0, 0, 0 };                                               // defQuadTextures[q] (0 = default land texture)
		std::uint16_t overlay[4][kRenderedOverlays]{
			{ kInvalidSlot, kInvalidSlot, kInvalidSlot, kInvalidSlot, kInvalidSlot },
			{ kInvalidSlot, kInvalidSlot, kInvalidSlot, kInvalidSlot, kInvalidSlot },
			{ kInvalidSlot, kInvalidSlot, kInvalidSlot, kInvalidSlot, kInvalidSlot },
			{ kInvalidSlot, kInvalidSlot, kInvalidSlot, kInvalidSlot, kInvalidSlot }
		};
		const std::int8_t* percents{ nullptr };   // [4][289][6] flat array (4 * 289 * 6 = 6936 bytes)
	};

	namespace detail
	{
		struct Accum
		{
			static constexpr int kMax = 24;   // 4 quads x 6 rendered layers at a shared cell-centre vertex (Claude review #3)
			std::uint16_t        idx[kMax]{};
			float                w[kMax]{};
			int                  count{ 0 };

			void Add(std::uint16_t a_idx, float a_weight)
			{
				if (!(a_weight > 0.0f)) return;
				for (int i = 0; i < count; ++i) {
					if (idx[i] == a_idx) {
						w[i] += a_weight;
						return;
					}
				}
				if (count < kMax) {
					idx[count] = a_idx;
					w[count] = a_weight;
					++count;
				} else {
					// Replace smallest entry if the incoming weight is larger.
					int smallest = 0;
					for (int i = 1; i < count; ++i) {
						if (w[i] < w[smallest]) smallest = i;
					}
					if (a_weight > w[smallest]) {
						idx[smallest] = a_idx;
						w[smallest] = a_weight;
					}
				}
			}
		};

		// Accumulate one vertex (a_quad, a_col, a_row) normalized weights multiplied by a_scale into a_out.
		// EngineLayers = 6: w0 = clamp(255 - sum_{l=0..5} uint8(percents[q][v][l]), 0, 255), overlays l = 0..4.
		inline void AddSingleQuadVertex(const QuadSlots& a_slots, int a_quad, int a_col, int a_row, float a_scale, Accum& a_out)
		{
			const int          v = a_row * kQuadGrid + a_col;
			const std::size_t  off = (static_cast<std::size_t>(a_quad) * kQuadVerts + static_cast<std::size_t>(v)) * kOverlayBytes;
			const std::int8_t* p = a_slots.percents + off;
			int                sumAll6 = 0;
			for (int l = 0; l < kOverlayBytes; ++l) {
				sumAll6 += static_cast<int>(static_cast<std::uint8_t>(p[l]));
			}
			const int w0 = std::clamp(255 - sumAll6, 0, 255);
			int       ovW[kRenderedOverlays]{};
			int       totalValid = w0;
			for (int l = 0; l < kRenderedOverlays; ++l) {
				if (a_slots.overlay[a_quad][l] != kInvalidSlot) {
					ovW[l] = static_cast<int>(static_cast<std::uint8_t>(p[l]));
					totalValid += ovW[l];
				}
			}
			if (totalValid <= 0) {
				a_out.Add(a_slots.base[a_quad], a_scale);
				return;
			}
			const float inv = a_scale / static_cast<float>(totalValid);
			if (w0 > 0) {
				a_out.Add(a_slots.base[a_quad], static_cast<float>(w0) * inv);
			}
			for (int l = 0; l < kRenderedOverlays; ++l) {
				if (ovW[l] > 0) {
					a_out.Add(a_slots.overlay[a_quad][l], static_cast<float>(ovW[l]) * inv);
				}
			}
		}

		// Accumulate vertex (a_quad, a_col, a_row), averaging across all quadrants of the SAME cell that share an
		// internal seam vertex (col 16 <-> col 0, row 16 <-> row 0, or cell centre shared by all 4 quads).
		// Removes internal quadrant seam discontinuities without touching neighbouring cells.
		inline void AddSeamAveragedVertex(const QuadSlots& a_slots, int a_quad, int a_col, int a_row, float a_scale, Accum& a_out)
		{
			const bool xSeam = ((a_quad & 1) == 0 && a_col == kQuadGrid - 1) || ((a_quad & 1) == 1 && a_col == 0);
			const bool ySeam = ((a_quad & 2) == 0 && a_row == kQuadGrid - 1) || ((a_quad & 2) == 2 && a_row == 0);
			if (!xSeam && !ySeam) {
				AddSingleQuadVertex(a_slots, a_quad, a_col, a_row, a_scale, a_out);
				return;
			}
			const int otherXQuad = a_quad ^ 1;
			const int otherXCol = (a_col == 0) ? (kQuadGrid - 1) : 0;
			const int otherYQuad = a_quad ^ 2;
			const int otherYRow = (a_row == 0) ? (kQuadGrid - 1) : 0;
			if (xSeam && ySeam) {
				const float s = a_scale * 0.25f;
				AddSingleQuadVertex(a_slots, a_quad, a_col, a_row, s, a_out);
				AddSingleQuadVertex(a_slots, otherXQuad, otherXCol, a_row, s, a_out);
				AddSingleQuadVertex(a_slots, otherYQuad, a_col, otherYRow, s, a_out);
				AddSingleQuadVertex(a_slots, a_quad ^ 3, otherXCol, otherYRow, s, a_out);
			} else if (xSeam) {
				const float s = a_scale * 0.5f;
				AddSingleQuadVertex(a_slots, a_quad, a_col, a_row, s, a_out);
				AddSingleQuadVertex(a_slots, otherXQuad, otherXCol, a_row, s, a_out);
			} else {
				const float s = a_scale * 0.5f;
				AddSingleQuadVertex(a_slots, a_quad, a_col, a_row, s, a_out);
				AddSingleQuadVertex(a_slots, otherYQuad, a_col, otherYRow, s, a_out);
			}
		}

		inline SurfaceCell PackTop4(const Accum& a_acc, std::uint16_t a_fallbackIdx)
		{
			SurfaceCell out{};
			out.valid = 1;
			if (a_acc.count <= 0) {
				out.texIdx[0] = a_fallbackIdx;
				out.weight[0] = 255;
				return out;
			}
			int order[Accum::kMax];
			for (int i = 0; i < a_acc.count; ++i) order[i] = i;
			const int keep = std::min(a_acc.count, 4);
			std::partial_sort(order, order + keep, order + a_acc.count, [&](int a, int b) { return a_acc.w[a] > a_acc.w[b]; });
			float sum = 0.0f;
			for (int i = 0; i < keep; ++i) sum += a_acc.w[order[i]];
			if (!(sum > 0.0f)) {
				out.texIdx[0] = a_fallbackIdx;
				out.weight[0] = 255;
				return out;
			}
			int totalInt = 0;
			for (int i = 0; i < keep; ++i) {
				out.texIdx[i] = a_acc.idx[order[i]];
				const int wi = std::clamp(static_cast<int>(std::lround((a_acc.w[order[i]] / sum) * 255.0f)), 0, 255);
				out.weight[i] = static_cast<std::uint8_t>(wi);
				totalInt += wi;
			}
			// Adjust largest entry so weights sum to exactly 255.
			const int diff = 255 - totalInt;
			out.weight[0] = static_cast<std::uint8_t>(std::clamp(static_cast<int>(out.weight[0]) + diff, 0, 255));
			return out;
		}
	}

	// Bilinear sample of one cell's LoadedLandData at cell-local coordinates (a_localX, a_localY) in [0, 4096].
	// Limitation: uses per-vertex normalized weights + bilinear interpolation (fast fog approximation rather than
	// per-triangle interpolation + pixel normalization; measured against raw-weight interpolation in LandTextureCheck).
	inline SurfaceCell SampleQuadBlend(const QuadSlots& a_slots, float a_localX, float a_localY, bool a_averageInternalSeams = true)
	{
		SurfaceCell empty{};
		if (!a_slots.percents || !std::isfinite(a_localX) || !std::isfinite(a_localY)) {
			return empty;
		}
		const float lx = std::clamp(a_localX, 0.0f, kCellUnits);
		const float ly = std::clamp(a_localY, 0.0f, kCellUnits);
		const int   quad = (lx >= kQuadUnits ? 1 : 0) + (ly >= kQuadUnits ? 2 : 0);
		const float qx = std::clamp(lx - static_cast<float>(quad & 1) * kQuadUnits, 0.0f, kQuadUnits);
		const float qy = std::clamp(ly - static_cast<float>(quad >> 1) * kQuadUnits, 0.0f, kQuadUnits);

		const float gx = qx / kVertexUnits;
		const float gy = qy / kVertexUnits;
		const int   c0 = std::clamp(static_cast<int>(std::floor(gx)), 0, kQuadGrid - 2);
		const int   r0 = std::clamp(static_cast<int>(std::floor(gy)), 0, kQuadGrid - 2);
		const float fx = std::clamp(gx - static_cast<float>(c0), 0.0f, 1.0f);
		const float fy = std::clamp(gy - static_cast<float>(r0), 0.0f, 1.0f);

		const float w00 = (1.0f - fx) * (1.0f - fy);
		const float w10 = fx * (1.0f - fy);
		const float w01 = (1.0f - fx) * fy;
		const float w11 = fx * fy;

		detail::Accum acc;
		auto          addV = [&](int c, int r, float w) {
            if (a_averageInternalSeams) {
                detail::AddSeamAveragedVertex(a_slots, quad, c, r, w, acc);
            } else {
                detail::AddSingleQuadVertex(a_slots, quad, c, r, w, acc);
            }
		};
		addV(c0, r0, w00);
		addV(c0 + 1, r0, w10);
		addV(c0, r0 + 1, w01);
		addV(c0 + 1, r0 + 1, w11);
		return detail::PackTop4(acc, a_slots.base[quad]);
	}

	// Alternative reference sampler: interpolates raw layer weights across the 4 corners BEFORE normalizing (GPT review
	// 2026-12-01 #6 comparison against per-vertex normalization). Kept in the header so LandTextureCheck measures the diff.
	inline SurfaceCell SampleQuadBlendRawFirst(const QuadSlots& a_slots, float a_localX, float a_localY)
	{
		SurfaceCell empty{};
		if (!a_slots.percents || !std::isfinite(a_localX) || !std::isfinite(a_localY)) {
			return empty;
		}
		const float lx = std::clamp(a_localX, 0.0f, kCellUnits);
		const float ly = std::clamp(a_localY, 0.0f, kCellUnits);
		const int   quad = (lx >= kQuadUnits ? 1 : 0) + (ly >= kQuadUnits ? 2 : 0);
		const float qx = std::clamp(lx - static_cast<float>(quad & 1) * kQuadUnits, 0.0f, kQuadUnits);
		const float qy = std::clamp(ly - static_cast<float>(quad >> 1) * kQuadUnits, 0.0f, kQuadUnits);
		const float gx = qx / kVertexUnits;
		const float gy = qy / kVertexUnits;
		const int   c0 = std::clamp(static_cast<int>(std::floor(gx)), 0, kQuadGrid - 2);
		const int   r0 = std::clamp(static_cast<int>(std::floor(gy)), 0, kQuadGrid - 2);
		const float fx = std::clamp(gx - static_cast<float>(c0), 0.0f, 1.0f);
		const float fy = std::clamp(gy - static_cast<float>(r0), 0.0f, 1.0f);
		const float cw[4] = { (1.0f - fx) * (1.0f - fy), fx * (1.0f - fy), (1.0f - fx) * fy, fx * fy };
		const int   cc[4] = { c0, c0 + 1, c0, c0 + 1 };
		const int   cr[4] = { r0, r0, r0 + 1, r0 + 1 };

		float slotW[1 + kRenderedOverlays]{};
		for (int k = 0; k < 4; ++k) {
			const int          v = cr[k] * kQuadGrid + cc[k];
			const std::int8_t* p = a_slots.percents + (static_cast<std::size_t>(quad) * kQuadVerts + static_cast<std::size_t>(v)) * kOverlayBytes;
			int                sumAll6 = 0;
			for (int l = 0; l < kOverlayBytes; ++l) sumAll6 += static_cast<int>(static_cast<std::uint8_t>(p[l]));
			slotW[0] += cw[k] * static_cast<float>(std::clamp(255 - sumAll6, 0, 255));
			for (int l = 0; l < kRenderedOverlays; ++l) {
				if (a_slots.overlay[quad][l] != kInvalidSlot) {
					slotW[1 + l] += cw[k] * static_cast<float>(static_cast<std::uint8_t>(p[l]));
				}
			}
		}
		detail::Accum acc;
		acc.Add(a_slots.base[quad], slotW[0]);
		for (int l = 0; l < kRenderedOverlays; ++l) {
			if (a_slots.overlay[quad][l] != kInvalidSlot) acc.Add(a_slots.overlay[quad][l], slotW[1 + l]);
		}
		return detail::PackTop4(acc, a_slots.base[quad]);
	}

	// Evaluates a grid of settings-free SurfaceCells into per-cell float multipliers (kNoSurface where invalid).
	// Also optionally writes the per-cell marsh share [0..1] (for diagnostic Kind::kMarshLand updates).
	inline void EvaluateSurfaceGrid(std::span<const SurfaceCell> a_cells, std::span<const float> a_texMult, std::span<const std::uint8_t> a_texMarsh,
		std::vector<float>& a_outMult, std::vector<float>* a_outMarshShare = nullptr)
	{
		const std::size_t n = a_cells.size();
		a_outMult.assign(n, kNoSurface);
		if (a_outMarshShare) a_outMarshShare->assign(n, 0.0f);
		if (a_texMult.empty()) return;
		const float fallbackMult = a_texMult[0];
		for (std::size_t i = 0; i < n; ++i) {
			const auto& c = a_cells[i];
			if (!c.valid) continue;
			float sumW = 0.0f;
			float sumM = 0.0f;
			float sumMarsh = 0.0f;
			for (int k = 0; k < 4; ++k) {
				if (c.weight[k] == 0) continue;
				const float         w = static_cast<float>(c.weight[k]);
				const std::uint16_t ti = c.texIdx[k];
				const float         m = ti < a_texMult.size() ? a_texMult[ti] : fallbackMult;
				sumW += w;
				sumM += w * m;
				if (a_outMarshShare && ti < a_texMarsh.size() && a_texMarsh[ti] != 0) {
					sumMarsh += w;
				}
			}
			if (sumW > 0.0f) {
				a_outMult[i] = sumM / sumW;
				if (a_outMarshShare) (*a_outMarshShare)[i] = sumMarsh / sumW;
			} else {
				a_outMult[i] = fallbackMult;
			}
		}
	}
}
