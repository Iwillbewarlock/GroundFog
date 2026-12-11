#pragma once

// Tiling 3D value-noise volume for ground fog clumps and fine wisps (32^3 R8G8_UNORM, ~64 KB).
// Channel R: 4-cell periodic smooth value noise (clumps, ~1.1 m cells at NOISE_SPAN 320).
// Channel G: 8-cell periodic smooth value noise (fine detail / wisps).
// Shared by the plugin (FogRenderer.cpp) and the offline WARP check (RaymarchCheck.cpp).
// Inspired by roxorvic's Community Shaders fluid-field/fog-v3 (GroundFogCS.hlsl, GPL-3.0, used with permission).
// [Render] NoiseType 1 (2026-11-27): BuildPerlinWorley, a 64^3 volume after roxorvic (Victor), skyrim-community-shaders
// fluid-field/fog-v3, GPL-3.0, src/Features/FluidFieldGroundFog.cpp EnsureNoise (Perlin-Worley clumps after Schneider
// 2015, Worley detail), used with permission. Measure: what FluffNoise's flow noise and TopClumps need to know of a volume.

#include <d3d11.h>

#include <algorithm>
#include <cmath>
#include <array>
#include <cstdint>
#include <random>
#include <vector>

namespace NoiseVolume
{
	inline constexpr UINT kSize = 32;

	inline float Hash3(int a_x, int a_y, int a_z, std::uint32_t a_seed)
	{
		std::uint32_t h = static_cast<std::uint32_t>(a_x) * 0x8da6b343u ^
		                  static_cast<std::uint32_t>(a_y) * 0xd8163841u ^
		                  static_cast<std::uint32_t>(a_z) * 0xcb1ab31fu ^
		                  a_seed;
		h ^= h >> 16;
		h *= 0x7feb352du;
		h ^= h >> 15;
		h *= 0x846ca68bu;
		h ^= h >> 16;
		return static_cast<float>(h) / 4294967295.0f;
	}

	inline float PeriodicValueNoise(float a_u, float a_v, float a_w, int a_period, std::uint32_t a_seed)
	{
		const float px = a_u * static_cast<float>(a_period);
		const float py = a_v * static_cast<float>(a_period);
		const float pz = a_w * static_cast<float>(a_period);
		const int   ix = static_cast<int>(std::floor(px));
		const int   iy = static_cast<int>(std::floor(py));
		const int   iz = static_cast<int>(std::floor(pz));
		const float fx = px - static_cast<float>(ix);
		const float fy = py - static_cast<float>(iy);
		const float fz = pz - static_cast<float>(iz);
		const float ux = fx * fx * (3.0f - 2.0f * fx);
		const float uy = fy * fy * (3.0f - 2.0f * fy);
		const float uz = fz * fz * (3.0f - 2.0f * fz);

		auto wrap = [&](int a_c) {
			const int m = a_c % a_period;
			return m < 0 ? m + a_period : m;
		};
		const int x0 = wrap(ix), x1 = wrap(ix + 1);
		const int y0 = wrap(iy), y1 = wrap(iy + 1);
		const int z0 = wrap(iz), z1 = wrap(iz + 1);

		const float c000 = Hash3(x0, y0, z0, a_seed);
		const float c100 = Hash3(x1, y0, z0, a_seed);
		const float c010 = Hash3(x0, y1, z0, a_seed);
		const float c110 = Hash3(x1, y1, z0, a_seed);
		const float c001 = Hash3(x0, y0, z1, a_seed);
		const float c101 = Hash3(x1, y0, z1, a_seed);
		const float c011 = Hash3(x0, y1, z1, a_seed);
		const float c111 = Hash3(x1, y1, z1, a_seed);

		const float x00 = c000 + (c100 - c000) * ux;
		const float x10 = c010 + (c110 - c010) * ux;
		const float x01 = c001 + (c101 - c001) * ux;
		const float x11 = c011 + (c111 - c011) * ux;
		const float y0v = x00 + (x10 - x00) * uy;
		const float y1v = x01 + (x11 - x01) * uy;
		return y0v + (y1v - y0v) * uz;
	}

	inline std::vector<std::uint8_t> BuildRG8()
	{
		const std::size_t  count = static_cast<std::size_t>(kSize) * kSize * kSize;
		std::vector<float> values(count * 2);
		for (UINT z = 0; z < kSize; ++z) {
			const float w = (static_cast<float>(z) + 0.5f) / static_cast<float>(kSize);
			for (UINT y = 0; y < kSize; ++y) {
				const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(kSize);
				for (UINT x = 0; x < kSize; ++x) {
					const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(kSize);
					// Stretch slightly around 0.5 so value noise covers 0..1 well for clump/wisp thresholds.
					const float clump = std::clamp(0.5f + (PeriodicValueNoise(u, v, w, 4, 0x1a2b3c4du) - 0.5f) * 1.45f, 0.0f, 1.0f);
					const float detail = std::clamp(0.5f + (PeriodicValueNoise(u, v, w, 8, 0x9e3779b9u) - 0.5f) * 1.45f, 0.0f, 1.0f);
					const std::size_t idx = (static_cast<std::size_t>(z) * kSize * kSize + static_cast<std::size_t>(y) * kSize + x) * 2;
					values[idx + 0] = clump;
					values[idx + 1] = detail;
				}
			}
		}
		// Each channel shifted to a mean of 0.5 (FluffClumps' mean 1, the far fade toward 0.5 keeps the mean; the clump
		// channel's 64 lattice values averaged 0.556: reviewer 2026-11-21).
		std::vector<std::uint8_t> data(count * 2);
		for (int c = 0; c < 2; ++c) {
			double sum = 0.0;
			for (std::size_t i = 0; i < count; ++i) sum += values[i * 2 + c];
			const float shift = 0.5f - static_cast<float>(sum / static_cast<double>(count));
			for (std::size_t i = 0; i < count; ++i) {
				data[i * 2 + c] = static_cast<std::uint8_t>(std::lround(std::clamp(values[i * 2 + c] + shift, 0.0f, 1.0f) * 255.0f));
			}
		}
		return data;
	}

	// A volume's texels: R8G8 (channels=2) or R8G8B8A8 (channels=4), x fastest, a_size a side.
	struct Volume
	{
		UINT                      size{ 0 };
		std::vector<std::uint8_t> rg;
		UINT                      channels{ 2 };
	};

	inline Volume BuildValue() { return { kSize, BuildRG8(), 2 }; }

	// Single-fetch value volume (64^3 R8G8): R = 4-cell clumps, G = 12-cell detail shifted by +0.13 so one 3D fetch at p
	// reads both octaves without tile seams (roxorvic NOISE_ONE_FETCH).
	inline Volume BuildValueOneFetch()
	{
		constexpr UINT    kN = 64;
		const std::size_t count = static_cast<std::size_t>(kN) * kN * kN;
		std::vector<float> values(count * 2);
		for (UINT z = 0; z < kN; ++z) {
			const float w = (static_cast<float>(z) + 0.5f) / static_cast<float>(kN);
			for (UINT y = 0; y < kN; ++y) {
				const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(kN);
				for (UINT x = 0; x < kN; ++x) {
					const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(kN);
					const float clump = std::clamp(0.5f + (PeriodicValueNoise(u, v, w, 4, 0x1a2b3c4du) - 0.5f) * 1.45f, 0.0f, 1.0f);
					const float detail = std::clamp(0.5f + (PeriodicValueNoise(u + 0.13f, v + 0.13f, w + 0.13f, 12, 0x9e3779b9u) - 0.5f) * 1.45f, 0.0f, 1.0f);
					const std::size_t idx = (static_cast<std::size_t>(z) * kN * kN + static_cast<std::size_t>(y) * kN + x) * 2;
					values[idx + 0] = clump;
					values[idx + 1] = detail;
				}
			}
		}
		Volume out{ kN, std::vector<std::uint8_t>(count * 2), 2 };
		for (int c = 0; c < 2; ++c) {
			double sum = 0.0;
			for (std::size_t i = 0; i < count; ++i) sum += values[i * 2 + c];
			const float shift = 0.5f - static_cast<float>(sum / static_cast<double>(count));
			for (std::size_t i = 0; i < count; ++i) {
				out.rg[i * 2 + c] = static_cast<std::uint8_t>(std::lround(std::clamp(values[i * 2 + c] + shift, 0.0f, 1.0f) * 255.0f));
			}
		}
		return out;
	}

	// Mean and standard deviation of one channel's texels.
	inline std::array<double, 2> ChannelStats(const Volume& a_v, int a_channel)
	{
		const std::size_t ch = a_v.channels > 0 ? a_v.channels : 2u;
		const std::size_t n = a_v.rg.size() / ch;
		double            sum = 0.0, squares = 0.0;
		for (std::size_t i = 0; i < n; ++i) {
			const double x = a_v.rg[i * ch + a_channel] / 255.0;
			sum += x;
			squares += x * x;
		}
		const double mean = sum / static_cast<double>(n);
		return { mean, std::sqrt(std::max(squares / static_cast<double>(n) - mean * mean, 1e-12)) };
	}

	// NoiseType 1: R = clumps, Perlin-Worley (gradient fbm from 4 cells remapped by inverted Worley fbm from 4 cells, so
	// they bunch into rounded puffs); G = detail, Worley fbm from 8 cells (the octave that frays their edges). roxorvic's
	// recipe as he ships it (FluidFieldGroundFog.cpp EnsureNoise at 05e031c: hash, gradient set, fbm octaves and weights,
	// the remap); each channel then gets the value volume's channel spread and a mean of 0.5 (he matched his old value
	// noise the same way), so FluffNoise's thresholds keep their meaning.
	// Cost: 64^3 texels x (3 + 3) Worley octaves x 27 cells + 3 gradient octaves; built on a worker thread (FogRenderer),
	// timed by the offline check.
	inline Volume BuildPerlinWorley(bool a_oneFetch = false)
	{
		constexpr std::uint32_t kPW = 64;
		const auto hash = [](std::uint32_t a_x, std::uint32_t a_y, std::uint32_t a_z, std::uint32_t a_cells, std::uint32_t a_seed) {
			std::uint32_t h = (a_x % a_cells) * 374761393u + (a_y % a_cells) * 668265263u + (a_z % a_cells) * 2147483647u + a_seed * 2246822519u;
			h = (h ^ (h >> 13)) * 1274126177u;
			return static_cast<float>((h ^ (h >> 16)) & 0xFFFF) / 65535.0f;
		};
		const auto gradient = [&](std::uint32_t a_cells, std::uint32_t a_seed, float a_x, float a_y, float a_z) {
			static constexpr float kGrad[12][3] = { { 1, 1, 0 }, { -1, 1, 0 }, { 1, -1, 0 }, { -1, -1, 0 }, { 1, 0, 1 }, { -1, 0, 1 },
				{ 1, 0, -1 }, { -1, 0, -1 }, { 0, 1, 1 }, { 0, -1, 1 }, { 0, 1, -1 }, { 0, -1, -1 } };
			const auto  ix = static_cast<std::uint32_t>(a_x), iy = static_cast<std::uint32_t>(a_y), iz = static_cast<std::uint32_t>(a_z);
			const float fx = a_x - static_cast<float>(ix), fy = a_y - static_cast<float>(iy), fz = a_z - static_cast<float>(iz);
			const auto  corner = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c) {
				const auto& g = kGrad[static_cast<std::uint32_t>(hash(ix + a, iy + b, iz + c, a_cells, a_seed) * 65535.0f) % 12];
				return g[0] * (fx - static_cast<float>(a)) + g[1] * (fy - static_cast<float>(b)) + g[2] * (fz - static_cast<float>(c));
			};
			const auto  fade = [](float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); };
			const float ux = fade(fx), uy = fade(fy), uz = fade(fz);
			const auto  plane = [&](std::uint32_t c) {
				return std::lerp(std::lerp(corner(0, 0, c), corner(1, 0, c), ux), std::lerp(corner(0, 1, c), corner(1, 1, c), ux), uy);
			};
			return std::lerp(plane(0), plane(1), uz);
		};
		const auto worley = [&](std::uint32_t a_cells, std::uint32_t a_seed, float a_x, float a_y, float a_z) {
			float nearest = 1.0f;
			for (std::uint32_t c = 0; c < 3; ++c) {
				for (std::uint32_t b = 0; b < 3; ++b) {
					for (std::uint32_t a = 0; a < 3; ++a) {
						// offset by a whole period, so the neighbour a cell back wraps without going negative
						const std::uint32_t cx = static_cast<std::uint32_t>(a_x) + a + a_cells - 1;
						const std::uint32_t cy = static_cast<std::uint32_t>(a_y) + b + a_cells - 1;
						const std::uint32_t cz = static_cast<std::uint32_t>(a_z) + c + a_cells - 1;
						const float px = static_cast<float>(cx) - static_cast<float>(a_cells) + hash(cx, cy, cz, a_cells, a_seed) - a_x;
						const float py = static_cast<float>(cy) - static_cast<float>(a_cells) + hash(cx, cy, cz, a_cells, a_seed + 101) - a_y;
						const float pz = static_cast<float>(cz) - static_cast<float>(a_cells) + hash(cx, cy, cz, a_cells, a_seed + 202) - a_z;
						nearest = std::min(nearest, std::sqrt(px * px + py * py + pz * pz));
					}
				}
			}
			return 1.0f - nearest;
		};
		const Volume          value = BuildValue();
		const auto            target = std::array{ ChannelStats(value, 0), ChannelStats(value, 1) };
		constexpr std::size_t kCount = static_cast<std::size_t>(kPW) * kPW * kPW;
		const int             numCh = a_oneFetch ? 4 : 2;
		std::vector<float>    noise[4];
		for (int c = 0; c < numCh; ++c) noise[c].resize(kCount);
		for (std::uint32_t z = 0; z < kPW; ++z) {
			for (std::uint32_t y = 0; y < kPW; ++y) {
				for (std::uint32_t x = 0; x < kPW; ++x) {
					const std::size_t i = (static_cast<std::size_t>(z) * kPW + y) * kPW + x;
					// lattice units at the base octave (4 cells across the texture)
					const float u = (x + 0.5f) / kPW, v = (y + 0.5f) / kPW, w = (z + 0.5f) / kPW;
					const float px = u * 4.0f, py = v * 4.0f, pz = w * 4.0f;
					const auto  fbm = [&](auto&& a_noise, std::uint32_t a_octave0, std::uint32_t a_seed, const std::array<float, 3>& a_weights) {
						float sum = 0.0f;
						for (std::uint32_t o = 0; o < 3; ++o) {
							const float scale = static_cast<float>((a_octave0 << o) / 4);
							sum += a_noise(a_octave0 << o, a_seed + o, px * scale, py * scale, pz * scale) * a_weights[o];
						}
						return sum;
					};
					if (a_oneFetch) {
						// One-fetch detail (roxorvic NOISE_ONE_FETCH): 2-octave Worley at 12 & 24 cells/tile (5.3 & 2.7 texels/cell
						// on 64^3, safely above Nyquist; Claude review 2026-12-01), shifted by +0.13 to decorrelate from channel R.
						const float du = std::fmod(u + 0.13f, 1.0f);
						const float dv = std::fmod(v + 0.13f, 1.0f);
						const float dw = std::fmod(w + 0.13f, 1.0f);
						noise[1][i] = worley(12u, 20u, du * 12.0f, dv * 12.0f, dw * 12.0f) * 0.70f +
						              worley(24u, 21u, du * 24.0f, dv * 24.0f, dw * 24.0f) * 0.30f;
						// Pre-warped band-limited fine wisps packed into B & A (2026-12-07; Codex design review):
						// smooth 4-cell gradient warp baked at build time -> 0 extra runtime 3D texture fetches,
						// 16-cell (4.0 texels/cell) & 12-cell (5.3 texels/cell) strictly above Nyquist on 64^3.
						const float wx = gradient(4u, 31u, px, py, pz) * 0.032f;
						const float wy = gradient(4u, 37u, px, py, pz) * 0.032f;
						const float wz = gradient(4u, 41u, px, py, pz) * 0.032f;
						auto wrap01 = [](float a_t) {
							float r = std::fmod(a_t, 1.0f);
							return r < 0.0f ? r + 1.0f : r;
						};
						const float bu = wrap01(u + wx + 0.27f), bv = wrap01(v + wy + 0.53f), bw = wrap01(w + wz + 0.71f);
						const float au = wrap01(u - wx * 0.8f + 0.61f), av = wrap01(v + wz * 0.8f + 0.19f), aw = wrap01(w - wy * 0.8f + 0.37f);
						noise[2][i] = worley(16u, 53u, bu * 16.0f, bv * 16.0f, bw * 16.0f);
						noise[3][i] = worley(12u, 67u, au * 12.0f, av * 12.0f, aw * 12.0f);
					} else {
						noise[1][i] = fbm(worley, 8u, 20u, { 0.625f, 0.25f, 0.125f });   // detail
					}
					const float cells = fbm(worley, 4u, 10u, { 0.625f, 0.25f, 0.125f });
					const float perlin = fbm(gradient, 4u, 5u, { 1.0f / 1.75f, 0.5f / 1.75f, 0.25f / 1.75f }) * 0.5f + 0.5f;
					noise[0][i] = (perlin - (cells - 1.0f)) / std::max(2.0f - cells, 1e-3f);   // remap(perlin, cells - 1, 1, 0, 1)
				}
			}
		}
		Volume out{ kPW, std::vector<std::uint8_t>(kCount * static_cast<std::size_t>(numCh)), static_cast<UINT>(numCh) };
		for (int c = 0; c < numCh; ++c) {
			double sum = 0.0, squares = 0.0;
			for (const float v : noise[c]) {
				sum += v;
				squares += static_cast<double>(v) * v;
			}
			const double       mean = sum / static_cast<double>(kCount);
			const double       spread = std::sqrt(std::max(squares / static_cast<double>(kCount) - mean * mean, 1e-12));
			const double       targetSpread = (c < 2) ? target[c][1] : 0.18;
			std::vector<float> matched(kCount);
			for (std::size_t i = 0; i < kCount; ++i) {
				matched[i] = static_cast<float>((noise[c][i] - mean) / spread * targetSpread + 0.5);
			}
			// the clamp to 0 - 1 moves the mean of a skewed channel: a few rounds of shifting it back (Neon plan review)
			float shift = 0.0f;
			for (int round = 0; round < 4; ++round) {
				double clampedSum = 0.0;
				for (const float m : matched) clampedSum += std::clamp(m + shift, 0.0f, 1.0f);
				shift += 0.5f - static_cast<float>(clampedSum / static_cast<double>(kCount));
			}
			for (std::size_t i = 0; i < kCount; ++i) {
				out.rg[i * static_cast<std::size_t>(numCh) + c] = static_cast<std::uint8_t>(std::lround(std::clamp(matched[i] + shift, 0.0f, 1.0f) * 255.0f));
			}
		}
		return out;
	}

	// FluffNoise's sampling (RaymarchShaders.h kFluffSpanXY, kFluffSpanZ, the detail read at p x 2.3 + 0.13): keep equal.
	inline constexpr float kSpanXY = 320.0f;
	inline constexpr float kSpanZ = 160.0f;
	inline constexpr float kDetailScale = 2.3f;
	inline constexpr float kDetailOffset = 0.13f;
	inline constexpr UINT  kCorrSize = 32;   // correlation table texels a side (NoiseCorr; RaymarchShaders kCorrTexels)

	// Trilinear, wrapping, texel centres at (i + 0.5) / size: as LinearWrap samples the volume (8-bit texels).
	inline float Sample(const Volume& a_vol, int a_channel, float a_u, float a_v, float a_w)
	{
		const int   n = static_cast<int>(a_vol.size);
		const float cu = a_u * n - 0.5f, cv = a_v * n - 0.5f, cw = a_w * n - 0.5f;
		const float fu = std::floor(cu), fv = std::floor(cv), fw = std::floor(cw);
		const int   iu = static_cast<int>(fu), iv = static_cast<int>(fv), iw = static_cast<int>(fw);
		const float tu = cu - fu, tv = cv - fv, tw = cw - fw;
		const auto  wrap = [n](int a) { const int m = a % n; return m < 0 ? m + n : m; };
		const std::size_t ch = a_vol.channels > 0 ? a_vol.channels : 2u;
		float             r = 0.0f;
		for (int k = 0; k < 8; ++k) {
			const int         dx = k & 1, dy = (k >> 1) & 1, dz = k >> 2;
			const float       w = (dx ? tu : 1.0f - tu) * (dy ? tv : 1.0f - tv) * (dz ? tw : 1.0f - tw);
			const std::size_t idx = (static_cast<std::size_t>(wrap(iw + dz)) * n + wrap(iv + dy)) * n + wrap(iu + dx);
			r += w * (a_vol.rg[idx * ch + a_channel] / 255.0f);
		}
		return r;
	}

	// What FluffNoise needs to know about the bound volume (full fades: short march steps):
	// - var: each channel's variance as sampled; the flow noise weighs the two channels' correlations by 0.36 var.x fadeC^2
	//   and 0.16 var.y fadeD^2 (the mix 0.6 c + 0.4 d, each faded toward 0.5);
	// - corr: per channel, the correlation of the read with itself shifted horizontally by (i, j) / kCorrSize of its period
	//   (the clump read tiles every kSpanXY units, the detail read every kSpanXY / kDetailScale), averaged over position.
	//   The flow noise's two phases are the pattern shifted by half the flow; with the value volume's 4 x 4 x 4 clump
	//   lattice that correlation depends on the shift's direction as much as on its length (-0.45 to +0.31 at 150-250
	//   units: GPT plan review 2026-11-27, checked), so no single correlation length fits: the table keeps it per shift;
	// - q10, q90: the mix's 10th and 90th percentile (TopClumps); overWisp: its share above FluffWisp's onset 0.65.
	// Monte Carlo on a fixed stratified point set (deterministic), 1024 points per shift, each channel over its own tile (the
	// detail read at p x 2.3 + 0.13 covers its tile unevenly over one clump tile: Neon code review 2026-11-27), the mix with
	// the two reads at independent points (over the world the two tiles do not line up).
	struct Stats
	{
		float              mean{ 0.5f };
		float              spread{ 0.0f };
		float              q10{ 0.25f };
		float              q90{ 0.75f };
		float              overWisp{ 0.0f };
		float              var[2]{};
		std::vector<float> corr;   // kCorrSize^2 x 2 (R = clumps, G = detail), row-major, shift (i, j) at texel (i, j)
	};

	// a_corr = false skips the 32^2 x 1024 correlation table when only the mix distribution and channel variances are needed
	// (TopClumps without FlowNoise); the table can be computed later if FlowNoise turns on.
	// a_oneFetch = true measures the mixed distribution at the SAME point p (matching single-fetch RG sampling; Claude + Codex #8).
	inline Stats Measure(const Volume& a_vol, bool a_corr = true, bool a_oneFetch = false)
	{
		Stats                                 s;
		std::mt19937                          rng(0x5eed1234u);
		std::uniform_real_distribution<float> u01(0.0f, 1.0f);
		// points in volume uv (one clump tile), stratified 16 x 16 x 4 with jitter
		std::vector<std::array<float, 3>> pts;
		for (int z = 0; z < 4; ++z) {
			for (int y = 0; y < 16; ++y) {
				for (int x = 0; x < 16; ++x) {
					pts.push_back({ (x + u01(rng)) / 16.0f, (y + u01(rng)) / 16.0f, (z + u01(rng)) / 4.0f });
				}
			}
		}
		// each read at uv p of its own tile, shifted by (du, dv) of that tile
		const auto clumpAt = [&](const std::array<float, 3>& p, float du, float dv) { return Sample(a_vol, 0, p[0] + du, p[1] + dv, p[2]); };
		const auto detailAt = [&](const std::array<float, 3>& p, float du, float dv) { return Sample(a_vol, 1, p[0] + du, p[1] + dv, p[2]); };
		std::vector<float> c0(pts.size()), d0(pts.size());
		double             mc = 0.0, md = 0.0;
		for (std::size_t i = 0; i < pts.size(); ++i) {
			c0[i] = clumpAt(pts[i], 0.0f, 0.0f);
			d0[i] = detailAt(pts[i], 0.0f, 0.0f);
			mc += c0[i];
			md += d0[i];
		}
		mc /= static_cast<double>(pts.size());
		md /= static_cast<double>(pts.size());
		double vc = 0.0, vd = 0.0;
		for (std::size_t i = 0; i < pts.size(); ++i) {
			vc += (c0[i] - mc) * (c0[i] - mc);
			vd += (d0[i] - md) * (d0[i] - md);
		}
		vc /= static_cast<double>(pts.size());
		vd /= static_cast<double>(pts.size());
		s.var[0] = static_cast<float>(vc);
		s.var[1] = static_cast<float>(vd);
		if (a_corr) {
			s.corr.assign(static_cast<std::size_t>(kCorrSize) * kCorrSize * 2, 0.0f);
			for (UINT j = 0; j < kCorrSize; ++j) {
				for (UINT i = 0; i < kCorrSize; ++i) {
					// the shift as a share of the read's own tile (the detail read's tile is 1 / kDetailScale of the clump tile in the world)
					const float su = static_cast<float>(i) / kCorrSize, sv = static_cast<float>(j) / kCorrSize;
					double      cc = 0.0, cd = 0.0;
					for (std::size_t k = 0; k < pts.size(); ++k) {
						cc += (clumpAt(pts[k], su, sv) - mc) * (c0[k] - mc);
						cd += (detailAt(pts[k], su, sv) - md) * (d0[k] - md);
					}
					// clamped: a finite sample can stray past +-1 (Neon code review)
					const std::size_t t = (static_cast<std::size_t>(j) * kCorrSize + i) * 2;
					s.corr[t + 0] = std::clamp(static_cast<float>(cc / static_cast<double>(pts.size()) / std::max(vc, 1e-12)), -1.0f, 1.0f);
					s.corr[t + 1] = std::clamp(static_cast<float>(cd / static_cast<double>(pts.size()) / std::max(vd, 1e-12)), -1.0f, 1.0f);
				}
			}
		}
		// the mix's distribution, on a larger random set
		std::vector<float> many(8192);
		double             sum = 0.0, squares = 0.0;
		int                over = 0;
		for (float& m : many) {
			const std::array<float, 3> p{ u01(rng), u01(rng), u01(rng) };
			const std::array<float, 3> q = a_oneFetch ? p : std::array<float, 3>{ u01(rng), u01(rng), u01(rng) };
			m = 0.6f * clumpAt(p, 0.0f, 0.0f) + 0.4f * detailAt(q, 0.0f, 0.0f);
			sum += m;
			squares += static_cast<double>(m) * m;
			over += m > 0.65f ? 1 : 0;
		}
		s.mean = static_cast<float>(sum / static_cast<double>(many.size()));
		s.spread = static_cast<float>(std::sqrt(std::max(squares / static_cast<double>(many.size()) - static_cast<double>(s.mean) * s.mean, 0.0)));
		s.overWisp = static_cast<float>(over) / static_cast<float>(many.size());
		std::sort(many.begin(), many.end());
		s.q10 = many[many.size() / 10];
		s.q90 = many[many.size() * 9 / 10];
		return s;
	}

	// The texture for a built volume (immutable; RG8 for 2-channel, RGBA8 for 4-channel pre-warped one-fetch PW).
	inline bool CreateTexture(ID3D11Device* a_device, const Volume& a_vol, ID3D11Texture3D*& a_tex, ID3D11ShaderResourceView*& a_srv)
	{
		const UINT ch = (a_vol.channels == 4u) ? 4u : 2u;
		D3D11_TEXTURE3D_DESC td{};
		td.Width = td.Height = td.Depth = a_vol.size;
		td.MipLevels = 1;
		td.Format = (ch == 4u) ? DXGI_FORMAT_R8G8B8A8_UNORM : DXGI_FORMAT_R8G8_UNORM;
		td.Usage = D3D11_USAGE_IMMUTABLE;
		td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
		D3D11_SUBRESOURCE_DATA init{};
		init.pSysMem = a_vol.rg.data();
		init.SysMemPitch = a_vol.size * ch;
		init.SysMemSlicePitch = a_vol.size * a_vol.size * ch;
		if (FAILED(a_device->CreateTexture3D(&td, &init, &a_tex)) || FAILED(a_device->CreateShaderResourceView(a_tex, nullptr, &a_srv))) {
			if (a_srv) { a_srv->Release(); a_srv = nullptr; }
			if (a_tex) { a_tex->Release(); a_tex = nullptr; }
			return false;
		}
		return true;
	}

	// The correlation table (Stats::corr) as an immutable R32G32 2D texture, kCorrSize a side (NoiseCorr, t18).
	inline bool CreateCorrTexture(ID3D11Device* a_device, const Stats& a_s, ID3D11Texture2D*& a_tex, ID3D11ShaderResourceView*& a_srv)
	{
		if (a_s.corr.size() != static_cast<std::size_t>(kCorrSize) * kCorrSize * 2) return false;
		D3D11_TEXTURE2D_DESC td{};
		td.Width = td.Height = kCorrSize;
		td.MipLevels = td.ArraySize = 1;
		td.Format = DXGI_FORMAT_R32G32_FLOAT;
		td.SampleDesc.Count = 1;
		td.Usage = D3D11_USAGE_IMMUTABLE;
		td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
		D3D11_SUBRESOURCE_DATA init{ a_s.corr.data(), kCorrSize * 8, 0 };
		if (FAILED(a_device->CreateTexture2D(&td, &init, &a_tex)) || FAILED(a_device->CreateShaderResourceView(a_tex, nullptr, &a_srv))) {
			if (a_srv) { a_srv->Release(); a_srv = nullptr; }
			if (a_tex) { a_tex->Release(); a_tex = nullptr; }
			return false;
		}
		return true;
	}

	inline bool Create(ID3D11Device* a_device, ID3D11Texture3D*& a_tex, ID3D11ShaderResourceView*& a_srv, ID3D11SamplerState*& a_wrap)
	{
		const auto bytes = BuildRG8();
		D3D11_TEXTURE3D_DESC td{};
		td.Width = td.Height = td.Depth = kSize;
		td.MipLevels = 1;
		td.Format = DXGI_FORMAT_R8G8_UNORM;
		td.Usage = D3D11_USAGE_IMMUTABLE;
		td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
		D3D11_SUBRESOURCE_DATA init{};
		init.pSysMem = bytes.data();
		init.SysMemPitch = kSize * 2;
		init.SysMemSlicePitch = kSize * kSize * 2;
		if (FAILED(a_device->CreateTexture3D(&td, &init, &a_tex)) ||
			FAILED(a_device->CreateShaderResourceView(a_tex, nullptr, &a_srv))) {
			if (a_srv) { a_srv->Release(); a_srv = nullptr; }
			if (a_tex) { a_tex->Release(); a_tex = nullptr; }
			return false;
		}
		D3D11_SAMPLER_DESC sd{};
		sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
		sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
		sd.MaxLOD = D3D11_FLOAT32_MAX;
		if (FAILED(a_device->CreateSamplerState(&sd, &a_wrap))) {
			a_srv->Release(); a_srv = nullptr;
			a_tex->Release(); a_tex = nullptr;
			return false;
		}
		return true;
	}
}
