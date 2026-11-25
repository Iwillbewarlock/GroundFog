#pragma once

// Tiling 3D value-noise volume for ground fog clumps and fine wisps (32^3 R8G8_UNORM, ~64 KB).
// Channel R: 4-cell periodic smooth value noise (clumps, ~1.1 m cells at NOISE_SPAN 320).
// Channel G: 8-cell periodic smooth value noise (fine detail / wisps).
// Shared by the plugin (FogRenderer.cpp) and the offline WARP check (RaymarchCheck.cpp).
// Inspired by roxorvic's Community Shaders fluid-field/fog-v3 (GroundFogCS.hlsl, GPL-3.0, used with permission).

#include <d3d11.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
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
