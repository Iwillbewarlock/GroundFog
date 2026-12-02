// Offline check of indoor floor field builder (IndoorFieldMath.h) and indoor 4-bit SideBits wind simulation (WindSim +
// CSIndoorLand on D3D11 WARP; DESIGN-indoor-1a-draw.md section 3 & 6):
//   1. Severio fallback (TriangleNear within 256u), door-portal invalidation, SideBits symmetry, openness, poolFactor
//      (water + local hollow), and rotated MistObb suppression with edge feathering.
//   2. Multi-level FloorSwitchTracker (30-frame hysteresis, 256u immediate jump, 70% overlap partialUpdate vs full reset).
//   3. RecenterGrid integer texel shift + exposed strip rasterisation matching a fresh build.
//   4. 2D SideBits LineVisible (same room open, wall blocked, doorway open, diagonal corner both-blocked vs one-L open).
//   5. GPU WARP WindSim indoor mode:
//      (a) Two rooms sharing a zero-thickness SideBits partition wall: strong blast in room A -> 0.000000 leak into room B.
//      (b) Closed 64x64 room with interior partition + 1 doorway over 300 s (4500 steps @ 1/15 s): finite, 0.000 outside
//          floor, corner density <= 1.5x mean, and CSColumn mistKeep scaling check.

#include "IndoorFieldMath.h"
#include "IndoorPresets.h"
#include "NoiseVolume.h"
#include "RaymarchShaders.h"
#include "WindSim.h"

#include <d3d11.h>
#include <d3dcompiler.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <format>
#include <string>
#include <vector>

namespace
{
	int g_fail = 0;

	void Check(bool a_ok, const char* a_name, const std::string& a_detail)
	{
		std::printf("%s %s : %s\n", a_ok ? "PASS" : "FAIL", a_name, a_detail.c_str());
		if (!a_ok) ++g_fail;
	}

	namespace M = IndoorFieldMath;
	namespace N = IndoorNav;

	// Helper: creates a rectangular flat navmesh quad split into 2 linked triangles on [x0, x1] x [y0, y1] at height z.
	N::Mesh MakeQuadMesh(std::uint32_t a_formId, float a_x0, float a_y0, float a_x1, float a_y1, float a_z, bool a_door = false)
	{
		N::Mesh m;
		m.formId = a_formId;
		m.verts = { { a_x0, a_y0, a_z }, { a_x1, a_y0, a_z }, { a_x1, a_y1, a_z }, { a_x0, a_y1, a_z } };
		N::Tri t0;
		t0.v[0] = 0; t0.v[1] = 1; t0.v[2] = 2;
		t0.adj[0] = N::kNone16; t0.adj[1] = N::kNone16; t0.adj[2] = 1;
		N::Tri t1;
		t1.v[0] = 0; t1.v[1] = 2; t1.v[2] = 3;
		t1.adj[0] = 0; t1.adj[1] = N::kNone16; t1.adj[2] = N::kNone16;
		m.tris = { t0, t1 };
		if (a_door) {
			m.doorTris = { 0, 1 };
		}
		return m;
	}

	// Builds a grid of N x N linked quads (2 triangles each) with optional custom z(i, j) function.
	template <class ZFn>
	N::Mesh MakePatchMesh(std::uint32_t a_formId, int a_nx, int a_ny, float a_x0, float a_y0, float a_step, ZFn a_zFn)
	{
		N::Mesh m;
		m.formId = a_formId;
		const int vx = a_nx + 1, vy = a_ny + 1;
		m.verts.resize(static_cast<std::size_t>(vx * vy));
		for (int j = 0; j < vy; ++j) {
			for (int i = 0; i < vx; ++i) {
				const float x = a_x0 + i * a_step;
				const float y = a_y0 + j * a_step;
				m.verts[static_cast<std::size_t>(j * vx + i)] = { x, y, a_zFn(x, y) };
			}
		}
		m.tris.resize(static_cast<std::size_t>(a_nx * a_ny * 2));
		auto tid = [&](int i, int j, int k) -> std::uint16_t { return static_cast<std::uint16_t>((j * a_nx + i) * 2 + k); };
		auto vid = [&](int i, int j) -> std::uint16_t { return static_cast<std::uint16_t>(j * vx + i); };
		for (int j = 0; j < a_ny; ++j) {
			for (int i = 0; i < a_nx; ++i) {
				// t0: (i,j)-(i+1,j)-(i+1,j+1); edges: 0=south, 1=east, 2=diag(t1)
				N::Tri& t0 = m.tris[tid(i, j, 0)];
				t0.v[0] = vid(i, j); t0.v[1] = vid(i + 1, j); t0.v[2] = vid(i + 1, j + 1);
				t0.adj[0] = j > 0 ? tid(i, j - 1, 1) : N::kNone16;
				t0.adj[1] = i + 1 < a_nx ? tid(i + 1, j, 1) : N::kNone16;
				t0.adj[2] = tid(i, j, 1);
				// t1: (i,j)-(i+1,j+1)-(i,j+1); edges: 0=diag(t0), 1=north, 2=west
				N::Tri& t1 = m.tris[tid(i, j, 1)];
				t1.v[0] = vid(i, j); t1.v[1] = vid(i + 1, j + 1); t1.v[2] = vid(i, j + 1);
				t1.adj[0] = tid(i, j, 0);
				t1.adj[1] = j + 1 < a_ny ? tid(i, j + 1, 0) : N::kNone16;
				t1.adj[2] = i > 0 ? tid(i - 1, j, 0) : N::kNone16;
			}
		}
		return m;
	}

	void TestSeverioDoorMetaAndSymmetry()
	{
		// Floor patch [-256, 256]^2 with a bowl hollow at (0, 0) and a door triangle at the edge
		M::SnapshotInput in;
		in.entryGen = 7;
		in.cellFormId = 0x00012345u;
		in.worldSize = 1024.0f;
		in.resolution = 64;   // 16-unit texels
		in.hasWater = true;
		in.waterHeight = -10.0f;
		in.mistSuppression = 0.6f;

		auto mesh = MakePatchMesh(0x100u, 8, 8, -256.0f, -256.0f, 64.0f, [](float a_x, float a_y) {
			const float r = std::hypot(a_x, a_y);
			return r < 96.0f ? -12.0f : 32.0f;   // centre bowl sits below waterHeight (-10), rim at +32
		});
		// Mark one corner triangle as a door portal
		mesh.doorTris.push_back(0);
		in.nav.meshes.push_back(std::move(mesh));

		// Severio fallback: stand 100 units outside the navmesh edge (within 256u fallback radius)
		in.playerPos = { -340.0f, 0.0f, 32.0f };
		// Add a rotated MistObb covering around (160, 0, 56)
		M::MistObb obb;
		obb.pos[0] = 160.0f; obb.pos[1] = 0.0f; obb.pos[2] = 56.0f;
		obb.rot[2] = 0.785398f;   // 45 deg Z
		obb.bmin[0] = -40.0f; obb.bmin[1] = -40.0f; obb.bmin[2] = -40.0f;
		obb.bmax[0] = 40.0f;  obb.bmax[1] = 40.0f;  obb.bmax[2] = 40.0f;
		obb.scale = 1.0f;
		in.mistObbs.push_back(obb);

		const auto built = M::BuildFromSnapshot(in, 1);

		// Stand far outside (> 256u): must fail to find a start triangle
		in.playerPos = { -700.0f, 0.0f, 32.0f };
		const auto farOut = M::BuildFromSnapshot(in, 2);

		// Verify SideBits symmetry across all valid pairs
		bool sym = true;
		const int n = built.resolution;
		for (int j = 0; j < n; ++j) {
			for (int i = 0; i < n; ++i) {
				const auto t = static_cast<std::size_t>(j * n + i);
				if (!(built.floorZ[t] > -1.0e29f)) continue;
				if (i + 1 < n && built.floorZ[t + 1] > -1.0e29f) {
					const bool e = (built.sideBits[t] & N::kSideE) != 0;
					const bool w = (built.sideBits[t + 1] & N::kSideW) != 0;
					if (e != w) sym = false;
				}
				if (j + 1 < n && built.floorZ[t + n] > -1.0e29f) {
					const bool no = (built.sideBits[t] & N::kSideN) != 0;
					const bool so = (built.sideBits[t + n] & N::kSideS) != 0;
					if (no != so) sym = false;
				}
			}
		}

		// Check centre bowl (water clamped to -10, poolFactor = 1.0), mist OBB centre (~0.6), and door texel invalidated
		auto texAt = [&](float a_wx, float a_wy) -> std::size_t {
			const int i = std::clamp(static_cast<int>(std::floor((a_wx - built.originX) / built.texel)), 0, n - 1);
			const int j = std::clamp(static_cast<int>(std::floor((a_wy - built.originY) / built.texel)), 0, n - 1);
			return static_cast<std::size_t>(j * n + i);
		};
		const auto tBowl = texAt(0.0f, 0.0f);
		const auto tMist = texAt(160.0f, 0.0f);
		const auto tDry = texAt(0.0f, 180.0f);
		const auto tDoor = texAt(-210.0f, -245.0f);   // inside tri 0 (-256,-256)-(-192,-256)-(-192,-192)
		const float poolBowl = static_cast<float>((built.floorMeta[tBowl] >> 16) & 0xFFu) / 255.0f;
		const float mistIn = static_cast<float>((built.floorMeta[tMist] >> 24) & 0xFFu) / 255.0f;
		const float mistOut = static_cast<float>((built.floorMeta[tDry] >> 24) & 0xFFu) / 255.0f;
		const float openDry = static_cast<float>((built.floorMeta[tDry] >> 8) & 0xFFu) / 255.0f;

		const bool ok = built.hasValidFloor && built.startNode >= 0 && !farOut.hasValidFloor && farOut.startNode < 0 && sym &&
		                std::fabs(built.floorZ[tBowl] - (-10.0f)) < 1e-3f && poolBowl > 0.95f && std::fabs(mistIn - 0.6f) < 0.02f &&
		                mistOut < 0.01f && openDry > 0.5f && !(built.floorZ[tDoor] > -1.0e29f) && built.floorMeta[tDoor] == 0u;
		Check(ok, "indoor field: Severio fallback, door invalidation, SideBits symmetry, water/hollow pool, rotated MistObb",
			std::format("start {}, farStart {}, sym {}, bowlZ {:.1f} pool {:.2f}, mist {:.2f}/{:.2f}, open {:.2f}, doorValid {}",
				built.startNode, farOut.startNode, sym, built.floorZ[tBowl], poolBowl, mistIn, mistOut, openDry, built.floorZ[tDoor] > -1.0e29f));

		// Asymmetric elongated OBB rotated +45 deg around Z (checks NiMatrix3::SetEulerAnglesXYZ sign convention)
		M::MistObb obbAsym;
		obbAsym.pos[0] = 0.0f; obbAsym.pos[1] = 0.0f; obbAsym.pos[2] = 0.0f;
		obbAsym.rot[2] = 0.78539816f;
		obbAsym.bmin[0] = -100.0f; obbAsym.bmin[1] = -10.0f; obbAsym.bmin[2] = -10.0f;
		obbAsym.bmax[0] = 100.0f;  obbAsym.bmax[1] = 10.0f;  obbAsym.bmax[2] = 10.0f;
		obbAsym.scale = 1.0f;
		const std::vector<M::MistObb> asymList{ obbAsym };
		const float asymIn = M::MistSuppressAt(42.4264f, -42.4264f, 0.0f, asymList, 0.6f);
		const float asymMirrorOut = M::MistSuppressAt(42.4264f, 42.4264f, 0.0f, asymList, 0.6f);
		Check(std::fabs(asymIn - 0.6f) < 1e-3f && asymMirrorOut == 0.0f,
			"indoor field: asymmetric rotated MistObb matches NiMatrix3::SetEulerAnglesXYZ handedness",
			std::format("inside {:.3f} (~0.600), mirrored outside {:.3f} (0.000)", asymIn, asymMirrorOut));
	}

	void TestMultiLevelAndRecenter()
	{
		// Two disconnected floors stacked at z = 0 and z = 300 (same XY [-192, 192]^2)
		M::SnapshotInput in;
		in.entryGen = 10;
		in.worldSize = 1024.0f;
		in.resolution = 64;
		in.nav.meshes.push_back(MakeQuadMesh(0x201u, -192.0f, -192.0f, 192.0f, 192.0f, 0.0f));
		in.nav.meshes.push_back(MakeQuadMesh(0x202u, -192.0f, -192.0f, 192.0f, 192.0f, 300.0f));
		in.playerPos = { 0.0f, 0.0f, 0.0f };
		const auto f0 = M::BuildFromSnapshot(in, 1);

		// First mismatch observation only arms hysteresis (even with elapsed >= 30); requires 30 elapsed frames after arming
		M::FloorSwitchTracker tr;
		tr.Reset(0.0f, true);
		const int armOnly = tr.Check(f0, 0.0f, 0.0f, 220.0f, 30);
		const int at15 = tr.Check(f0, 0.0f, 0.0f, 220.0f, 15);
		const int at29 = tr.Check(f0, 0.0f, 0.0f, 220.0f, 14);
		const int at30 = tr.Check(f0, 0.0f, 0.0f, 220.0f, 1);

		// Large vertical jump (>= 256u) triggers immediately on 1 frame
		tr.Reset(0.0f, true);
		const int jump = tr.Check(f0, 0.0f, 0.0f, 300.0f, 1);

		// Recovery from initial !hasValidFloor build when player walks back onto the navmesh
		in.playerPos = { -900.0f, 0.0f, 0.0f };
		const auto fMissing = M::BuildFromSnapshot(in, 9);
		tr.Reset(0.0f, false);
		const int recovered = tr.Check(fMissing, 0.0f, 0.0f, 0.0f, 1);

		// Large sloped triangle: standing at low corner (8, 8, 4) where centroid Z is ~85 must NOT trigger false reflood
		M::SnapshotInput slopeIn;
		slopeIn.entryGen = 11;
		slopeIn.worldSize = 1024.0f;
		slopeIn.resolution = 64;
		N::Mesh slopeMesh;
		slopeMesh.formId = 0x203u;
		slopeMesh.verts = { { 0.0f, 0.0f, 0.0f }, { 512.0f, 0.0f, 256.0f }, { 0.0f, 512.0f, 0.0f } };
		N::Tri st;
		st.v[0] = 0; st.v[1] = 1; st.v[2] = 2;
		st.adj[0] = N::kNone16; st.adj[1] = N::kNone16; st.adj[2] = N::kNone16;
		slopeMesh.tris = { st };
		slopeIn.nav.meshes.push_back(std::move(slopeMesh));
		slopeIn.playerPos = { 8.0f, 8.0f, 4.0f };
		const auto fSlope = M::BuildFromSnapshot(slopeIn, 1);
		tr.Reset(4.0f, true);
		const int slope1 = tr.Check(fSlope, 8.0f, 8.0f, 4.0f, 30);
		const int slope2 = tr.Check(fSlope, 8.0f, 8.0f, 4.0f, 30);

		// Re-flood onto upper floor -> 0% height overlap -> partialUpdate == false
		const auto fUpper = M::RefloodFromGraph(f0, jump, false, -1e30f, {}, 0.6f, 2);
		// Re-flood onto same floor -> 100% overlap -> partialUpdate == true
		const auto fSame = M::RefloodFromGraph(f0, f0.startNode, false, -1e30f, {}, 0.6f, 3);

		// Recenter across a wide floor [-600, 600]^2 that crosses grid borders: test small shift, N/2-1 (31), and N/2 (32)
		M::SnapshotInput wideIn;
		wideIn.entryGen = 12;
		wideIn.worldSize = 1024.0f;
		wideIn.resolution = 64;   // texel = 16
		wideIn.nav.meshes.push_back(MakePatchMesh(0x204u, 12, 12, -600.0f, -600.0f, 100.0f, [](float, float) { return 0.0f; }));
		wideIn.playerPos = { 0.0f, 0.0f, 0.0f };
		const auto wideBase = M::BuildFromSnapshot(wideIn, 1);
		auto compareRecenter = [&](float a_wx, float a_wy, int& a_dx, int& a_dy) -> int {
			const auto rec = M::RecenterGrid(wideBase, a_wx, a_wy, false, -1e30f, {}, 0.6f, 2);
			a_dx = rec.shiftDx;
			a_dy = rec.shiftDy;
			wideIn.playerPos = { a_wx, a_wy, 0.0f };
			const auto fresh = M::BuildFromSnapshot(wideIn, 3);
			int        diff = 0;
			for (std::size_t t = 0; t < rec.floorZ.size(); ++t) {
				const bool va = rec.floorZ[t] > -1.0e29f;
				const bool vb = fresh.floorZ[t] > -1.0e29f;
				if (va != vb || (va && std::fabs(rec.floorZ[t] - fresh.floorZ[t]) > 1e-3f) || rec.sideBits[t] != fresh.sideBits[t]) ++diff;
			}
			return diff;
		};
		int        dxSmall = 0, dySmall = 0, dx31 = 0, dy31 = 0, dx32 = 0, dy32 = 0;
		const int  diffSmall = compareRecenter(64.0f, -32.0f, dxSmall, dySmall);
		const int  diff31 = compareRecenter(31.0f * 16.0f, 0.0f, dx31, dy31);
		const int  diff32 = compareRecenter(32.0f * 16.0f, 0.0f, dx32, dy32);

		const bool ok = armOnly < 0 && at15 < 0 && at29 < 0 && at30 >= 0 && jump >= 0 && !fMissing.hasValidFloor && recovered >= 0 &&
		                slope1 < 0 && slope2 < 0 && !fUpper.partialUpdate && fSame.partialUpdate &&
		                dxSmall == 4 && dySmall == -2 && diffSmall == 0 && dx31 == 31 && diff31 == 0 && dx32 == 32 && diff32 == 0;
		Check(ok, "indoor field: hysteresis arm+30, 256u jump, !validFloor recovery, slope stability, exposed-strip recenter (4/31/32)",
			std::format("arm/hyst {}/{}/{}/{}, jump {}, recov {}, slope {}/{}, partial {}/{}, recDiff small/31/32={}/{}/{}",
				armOnly, at15, at29, at30, jump, recovered, slope1, slope2, fUpper.partialUpdate, fSame.partialUpdate, diffSmall, diff31, diff32));
	}

	void TestLineVisible()
	{
		constexpr int n = 16;
		std::vector<std::uint8_t> bits(n * n, 0);
		auto at = [](int x, int y) { return static_cast<std::size_t>(y * n + x); };
		// Vertical partition between x=7 and x=8, with a 1-texel doorway at y=8
		for (int y = 0; y < n; ++y) {
			if (y == 8) continue;
			bits[at(7, y)] |= N::kSideE;
			bits[at(8, y)] |= N::kSideW;
		}
		// Closed diagonal corner at (3,3) -> (4,4): block both L-paths (3,3)->E and (3,3)->N
		bits[at(3, 3)] |= N::kSideE | N::kSideN;
		bits[at(4, 3)] |= N::kSideW;
		bits[at(3, 4)] |= N::kSideS;

		const bool sameRoom = M::LineVisible(bits, n, 5, 2, 6, 12);
		const bool throughObstacle = M::LineVisible(bits, n, 2, 2, 6, 12);
		const bool throughWall = M::LineVisible(bits, n, 5, 4, 10, 4);
		const bool throughDoor = M::LineVisible(bits, n, 5, 8, 10, 8);
		const bool diagBlocked = M::LineVisible(bits, n, 3, 3, 4, 4);
		// Open one L-path (3,3)->N->(3,4)->E->(4,4) by clearing (3,3) N
		bits[at(3, 3)] &= static_cast<std::uint8_t>(~N::kSideN);
		bits[at(3, 4)] &= static_cast<std::uint8_t>(~N::kSideS);
		const bool diagOneL = M::LineVisible(bits, n, 3, 3, 4, 4);

		const bool ok = sameRoom && !throughObstacle && !throughWall && throughDoor && !diagBlocked && diagOneL;
		Check(ok, "indoor field: 2D SideBits LineVisible (same room, obstacle/wall blocked, doorway open, diagonal corner guard)",
			std::format("same {}, obst {}, wall {}, door {}, diagBlocked {}, diagOneL {}", sameRoom, throughObstacle, throughWall, throughDoor, diagBlocked, diagOneL));
	}

	// ---- D3D11 WARP GPU checks for CSIndoorLand + 7 kernels 4-bit SideBits ----

	std::vector<float> ReadFloatTex(ID3D11Device* a_dev, ID3D11DeviceContext* a_ctx, ID3D11Texture2D* a_tex, int a_res, int a_channels, int a_ch)
	{
		D3D11_TEXTURE2D_DESC d{};
		a_tex->GetDesc(&d);
		d.Usage = D3D11_USAGE_STAGING;
		d.BindFlags = 0;
		d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
		ID3D11Texture2D* stage = nullptr;
		std::vector<float> out(static_cast<std::size_t>(a_res * a_res), 0.0f);
		if (FAILED(a_dev->CreateTexture2D(&d, nullptr, &stage))) return out;
		a_ctx->CopyResource(stage, a_tex);
		D3D11_MAPPED_SUBRESOURCE m{};
		if (SUCCEEDED(a_ctx->Map(stage, 0, D3D11_MAP_READ, 0, &m))) {
			const bool isHalf = d.Format == DXGI_FORMAT_R16G16_FLOAT || d.Format == DXGI_FORMAT_R16_FLOAT;
			auto halfToFloat = [](std::uint16_t h) -> float {
				const std::uint32_t s = (h & 0x8000u) << 16;
				const std::uint32_t e = (h >> 10) & 0x1Fu;
				const std::uint32_t f = h & 0x03FFu;
				std::uint32_t       bits = 0;
				if (e == 0) {
					if (f != 0) {
						float v = static_cast<float>(f) / 1024.0f * (1.0f / 16384.0f);
						return s ? -v : v;
					}
					bits = s;
				} else if (e == 31) {
					bits = s | 0x7F800000u | (f << 13);
				} else {
					bits = s | ((e + 112) << 23) | (f << 13);
				}
				float v = 0.0f;
				std::memcpy(&v, &bits, 4);
				return v;
			};
			for (int y = 0; y < a_res; ++y) {
				const auto* row = static_cast<const std::uint8_t*>(m.pData) + static_cast<std::size_t>(y) * m.RowPitch;
				for (int x = 0; x < a_res; ++x) {
					if (isHalf) {
						const auto* p = reinterpret_cast<const std::uint16_t*>(row) + x * a_channels;
						out[static_cast<std::size_t>(y * a_res + x)] = halfToFloat(p[a_ch]);
					} else {
						const auto* p = reinterpret_cast<const float*>(row) + x * a_channels;
						out[static_cast<std::size_t>(y * a_res + x)] = p[a_ch];
					}
				}
			}
			a_ctx->Unmap(stage, 0);
		}
		stage->Release();
		return out;
	}

	struct GpuIndoorInputs
	{
		ID3D11Texture2D*          floorZTex{ nullptr };
		ID3D11ShaderResourceView* floorZSrv{ nullptr };
		ID3D11Texture2D*          metaTex{ nullptr };
		ID3D11ShaderResourceView* metaSrv{ nullptr };
		ID3D11Texture2D*          sideTex{ nullptr };
		ID3D11ShaderResourceView* sideSrv{ nullptr };

		bool Create(ID3D11Device* a_dev, int a_n, const std::vector<float>& a_fz, const std::vector<std::uint32_t>& a_meta,
			const std::vector<std::uint8_t>& a_side)
		{
			auto mk = [&](DXGI_FORMAT a_fmt, const void* a_data, UINT a_pitch, ID3D11Texture2D*& a_t, ID3D11ShaderResourceView*& a_s) {
				D3D11_TEXTURE2D_DESC d{};
				d.Width = d.Height = static_cast<UINT>(a_n);
				d.MipLevels = d.ArraySize = 1;
				d.Format = a_fmt;
				d.SampleDesc.Count = 1;
				d.Usage = D3D11_USAGE_IMMUTABLE;
				d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
				D3D11_SUBRESOURCE_DATA init{ a_data, a_pitch, 0 };
				return SUCCEEDED(a_dev->CreateTexture2D(&d, &init, &a_t)) && SUCCEEDED(a_dev->CreateShaderResourceView(a_t, nullptr, &a_s));
			};
			return mk(DXGI_FORMAT_R32_FLOAT, a_fz.data(), static_cast<UINT>(a_n * sizeof(float)), floorZTex, floorZSrv) &&
			       mk(DXGI_FORMAT_R8G8B8A8_UNORM, a_meta.data(), static_cast<UINT>(a_n * sizeof(std::uint32_t)), metaTex, metaSrv) &&
			       mk(DXGI_FORMAT_R8_UINT, a_side.data(), static_cast<UINT>(a_n * sizeof(std::uint8_t)), sideTex, sideSrv);
		}
		void Release()
		{
			if (floorZSrv) floorZSrv->Release();
			if (floorZTex) floorZTex->Release();
			if (metaSrv) metaSrv->Release();
			if (metaTex) metaTex->Release();
			if (sideSrv) sideSrv->Release();
			if (sideTex) sideTex->Release();
		}
	};

	void TestIndoorWindSimOnWarp(bool a_soak)
	{
		ID3D11Device*        dev = nullptr;
		ID3D11DeviceContext* ctx = nullptr;
		const HRESULT        hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &dev, nullptr, &ctx);
		if (FAILED(hr)) {
			Check(false, "indoor windsim: WARP device creation", "D3D11CreateDevice failed");
			return;
		}

		constexpr int   kN = 64;
		constexpr float kCell = 16.0f;
		WindSim         sim;
		std::string     err;
		if (!sim.Create(dev, kN, err, 0)) {
			Check(false, "indoor windsim: WindSim::Create (12 kernels including CSIndoorLand)", err);
			ctx->Release();
			dev->Release();
			return;
		}

		auto buildRoom = [&](bool a_withDoor) {
			std::vector<float>         fz(kN * kN, M::kInvalidFloorZ);
			std::vector<std::uint32_t> meta(kN * kN, 0u);
			std::vector<std::uint8_t>  side(kN * kN, 0u);
			auto at = [](int x, int y) { return static_cast<std::size_t>(y * kN + x); };
			for (int y = 8; y <= 55; ++y) {
				for (int x = 8; x <= 55; ++x) {
					const auto t = at(x, y);
					fz[t] = 100.0f;
					// Right half x >= 44 has 0.6 mist suppression for CSColumn mistKeep verification
					const float mist = x >= 44 ? 0.6f : 0.0f;
					meta[t] = M::PackRgba8(1.0f, 1.0f, 0.0f, mist);
					std::uint8_t b = 0;
					if (x == 8) b |= N::kSideW;
					if (x == 55) b |= N::kSideE;
					if (y == 8) b |= N::kSideS;
					if (y == 55) b |= N::kSideN;
					// Zero-thickness SideBits partition between x=31 and x=32 (both sides have valid floor!)
					const bool inDoor = a_withDoor && y >= 30 && y <= 33;
					if (!inDoor) {
						if (x == 31) b |= N::kSideE;
						if (x == 32) b |= N::kSideW;
					}
					side[t] = b;
				}
			}
			GpuIndoorInputs gpu;
			gpu.Create(dev, kN, fz, meta, side);
			return gpu;
		};

		// ---- Test A: Zero-thickness SideBits partition (no doorway) -> zero leak across wall ----
		{
			auto gpu = buildRoom(false);
			sim.Reset(ctx);
			WindShaders::SimCB cb{};
			cb.grid[0] = 0.0f; cb.grid[1] = 0.0f; cb.grid[2] = kCell; cb.grid[3] = static_cast<float>(kN);
			cb.time[0] = 1.0f / 30.0f;
			cb.wind[2] = 0.5f; cb.wind[3] = 0.5f;
			cb.gust[0] = 0.0f; cb.gust[1] = 600.0f; cb.gust[2] = 0.06f; cb.gust[3] = 0.2f;
			cb.pushHead[2] = 1.0f;   // indoorMode = 1
			sim.UpdateIndoorLand(ctx, cb, gpu.floorZSrv, gpu.metaSrv);

			// Inject a strong blast + kick inside room A far enough that its Gaussian tail is float-zero at x=32
			// ((248 / 24)^2 = 106.8 -> exp(-106.8) == 0), so any non-zero value in room B is purely a solver/advection leak.
			cb.counts[1] = 1.0f;
			cb.blasts[0][0] = 16.5f * kCell; cb.blasts[0][1] = 32.5f * kCell;
			cb.blasts[0][2] = 1.0f / (24.0f * 24.0f);
			cb.blasts[0][3] = 8.0f;
			cb.blastKicks[0][0] = 900.0f; cb.blastKicks[0][1] = 0.0f;
			for (int s = 0; s < 30; ++s) {
				cb.time[1] = static_cast<float>(s + 1) * cb.time[0];
				if (s >= 6) {
					cb.counts[1] = 0.0f;
				}
				sim.Step(ctx, cb, nullptr, 12, gpu.sideSrv);
			}
			const auto vx = ReadFloatTex(dev, ctx, sim.VelTexture(), kN, 2, 0);
			const auto vy = ReadFloatTex(dev, ctx, sim.VelTexture(), kN, 2, 1);
			const auto rho = ReadFloatTex(dev, ctx, sim.FogTexture(), kN, 2, 0);
			float      roomAMaxV = 0.0f, roomBMaxV = 0.0f, roomBMaxDRho = 0.0f, outMaxV = 0.0f;
			for (int y = 0; y < kN; ++y) {
				for (int x = 0; x < kN; ++x) {
					const auto  t = static_cast<std::size_t>(y * kN + x);
					const float spd = std::hypot(vx[t], vy[t]);
					if (x < 8 || x > 55 || y < 8 || y > 55) {
						outMaxV = std::max(outMaxV, spd);
					} else if (x <= 31) {
						roomAMaxV = std::max(roomAMaxV, spd);
					} else {
						roomBMaxV = std::max(roomBMaxV, spd);
						roomBMaxDRho = std::max(roomBMaxDRho, std::fabs(rho[t] - 1.0f));
					}
				}
			}
			gpu.Release();
			const bool ok = roomAMaxV > 1.0f && roomBMaxV == 0.0f && roomBMaxDRho == 0.0f && outMaxV == 0.0f;
			Check(ok, "indoor windsim: zero-thickness SideBits partition isolates room B completely (0.000 leak)",
				std::format("roomA maxV {:.2f}, roomB maxV {:.6f} max|dRho| {:.6f}, outside maxV {:.6f}", roomAMaxV, roomBMaxV, roomBMaxDRho, outMaxV));
		}

		// ---- Test B: Closed 64x64 room + partition with 1 doorway (10 s default; 300 s / 4500 steps with --indoor-soak) ----
		{
			const int soakSteps = a_soak ? 4500 : 150;
			auto gpu = buildRoom(true);
			sim.Reset(ctx);
			WindShaders::SimCB cb{};
			cb.grid[0] = 0.0f; cb.grid[1] = 0.0f; cb.grid[2] = kCell; cb.grid[3] = static_cast<float>(kN);
			cb.time[0] = 1.0f / 15.0f;   // 150 steps = 10 s (default); 4500 steps = 300 s (--indoor-soak)
			cb.wind[2] = 0.5f; cb.wind[3] = 0.5f;
			cb.gust[0] = 1.5f; cb.gust[1] = 600.0f; cb.gust[2] = 0.06f; cb.gust[3] = 0.2f;
			cb.counts[3] = 0.5f;         // wisp amount
			cb.pushHead[2] = 1.0f;
			sim.UpdateIndoorLand(ctx, cb, gpu.floorZSrv, gpu.metaSrv);

			for (int s = 0; s < soakSteps; ++s) {
				cb.time[1] = static_cast<float>(s + 1) * cb.time[0];
				sim.Step(ctx, cb, nullptr, 8, gpu.sideSrv);
			}
			sim.BuildColumns(ctx, nullptr, 95.0f, static_cast<float>(soakSteps) * cb.time[0], 0.0f, 0.0f, nullptr, { 1.15f, 0.0f, 1.0f, 0.0f },
				{ 0.0f, 0.0f, 0.0f, 1.5f }, { 0, 0, 0, 0 }, { 0.5f, 0, 0, 0 }, nullptr, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, 0, true);

			const auto vx = ReadFloatTex(dev, ctx, sim.VelTexture(), kN, 2, 0);
			const auto vy = ReadFloatTex(dev, ctx, sim.VelTexture(), kN, 2, 1);
			const auto rho = ReadFloatTex(dev, ctx, sim.FogTexture(), kN, 2, 0);
			const auto colW = ReadFloatTex(dev, ctx, sim.ColumnTexture(), kN, 4, 1);
			const auto colK = ReadFloatTex(dev, ctx, sim.ColumnTexture(), kN, 4, 3);

			bool   finite = true;
			float  outMaxV = 0.0f, outMaxK = 0.0f;
			double rhoSum = 0.0;
			int    rhoCnt = 0;
			float  cornerMaxRho = 0.0f;
			double wUnSup = 0.0, wSup = 0.0;
			int    nUnSup = 0, nSup = 0;

			for (int y = 0; y < kN; ++y) {
				for (int x = 0; x < kN; ++x) {
					const auto t = static_cast<std::size_t>(y * kN + x);
					if (!std::isfinite(vx[t]) || !std::isfinite(vy[t]) || !std::isfinite(rho[t]) || !std::isfinite(colW[t])) finite = false;
					if (x < 8 || x > 55 || y < 8 || y > 55) {
						outMaxV = std::max(outMaxV, std::hypot(vx[t], vy[t]));
						outMaxK = std::max(outMaxK, colK[t]);
					} else {
						rhoSum += rho[t];
						++rhoCnt;
						const bool isCorner = (x <= 10 || x >= 53 || x == 31 || x == 32) && (y <= 10 || y >= 53);
						if (isCorner) cornerMaxRho = std::max(cornerMaxRho, rho[t]);
						if (x >= 16 && x <= 24 && y >= 24 && y <= 40) { wUnSup += colW[t]; ++nUnSup; }
						if (x >= 45 && x <= 51 && y >= 24 && y <= 40) { wSup += colW[t]; ++nSup; }
					}
				}
			}
			const double meanRho = rhoCnt > 0 ? rhoSum / rhoCnt : 0.0;
			const double ratioCorner = meanRho > 1e-6 ? cornerMaxRho / meanRho : 99.0;
			const double mistRatio = (nUnSup > 0 && nSup > 0 && wUnSup > 1e-6) ? (wSup / nSup) / (wUnSup / nUnSup) : 0.0;
			gpu.Release();

			const bool ok = finite && outMaxV == 0.0f && outMaxK == 0.0f && ratioCorner <= 1.5 && mistRatio > 0.25 && mistRatio < 0.55;
			Check(ok, "indoor windsim: closed 64x64 room + doorway: finite, 0 outside, corner <= 1.5x mean, mistKeep scales W",
				std::format("steps {} ({:.0f} s), finite {}, outV {:.6f} outK {:.6f}, meanRho {:.3f} corner/mean {:.3f} (<=1.5), mistSup W ratio {:.3f} (~0.40)",
					soakSteps, static_cast<float>(soakSteps) * cb.time[0], finite, outMaxV, outMaxK, meanRho, ratioCorner, mistRatio));
		}

		// ---- Test C: IndoorLandReady lifecycle + ComputeGuard t10/t11 SRV restoration ----
		{
			auto gpu = buildRoom(false);
			sim.Reset(ctx);
			const bool readyAfterReset = sim.IndoorLandReady();
			WindShaders::SimCB cb{};
			cb.grid[0] = 0.0f; cb.grid[1] = 0.0f; cb.grid[2] = kCell; cb.grid[3] = static_cast<float>(kN);
			cb.time[0] = 1.0f / 30.0f;
			cb.pushHead[2] = 1.0f;
			sim.UpdateIndoorLand(ctx, cb, gpu.floorZSrv, gpu.metaSrv);
			const bool readyAfterUpload = sim.IndoorLandReady();

			// Bind sentinel SRVs to t10 and t11 before Step and verify ComputeGuard restores both
			ID3D11ShaderResourceView* sentinels[2]{ gpu.floorZSrv, gpu.metaSrv };
			ctx->CSSetShaderResources(10, 2, sentinels);
			sim.Step(ctx, cb, nullptr, 4, gpu.sideSrv);
			ID3D11ShaderResourceView* restored[2]{ nullptr, nullptr };
			ctx->CSGetShaderResources(10, 2, restored);
			const bool t10Ok = restored[0] == sentinels[0];
			const bool t11Ok = restored[1] == sentinels[1];
			if (restored[0]) restored[0]->Release();
			if (restored[1]) restored[1]->Release();
			ID3D11ShaderResourceView* nulls[2]{ nullptr, nullptr };
			ctx->CSSetShaderResources(10, 2, nulls);
			gpu.Release();

			Check(!readyAfterReset && readyAfterUpload && t10Ok && t11Ok,
				"indoor windsim: IndoorLandReady resets on Reset() and ComputeGuard restores t10/t11 SRVs",
				std::format("afterReset {}, afterUpload {}, t10Restored {}, t11Restored {}", readyAfterReset, readyAfterUpload, t10Ok, t11Ok));
		}

		sim.Release();
		ctx->Release();
		dev->Release();
	}

	void TestLightMask16()
	{
		// Build a 32x32 synthetic grid with 3 rooms:
		//   Room 0: x in [4, 15], y in [4, 27]
		//   Room 1: x in [16, 27], y in [4, 27] — separated by SideBits wall at x=15|16 with 1-texel doorway at y=16, connected via portal (0,1)
		//   Room 2: x in [16, 27], y in [22, 27] — NOT connected to Room 0 by portal (tests room candidate filter)
		constexpr int   kN = 32;
		constexpr float kTex = 16.0f;
		M::BuiltGrid    g;
		g.floorGen = 42;
		g.resolution = kN;
		g.originX = 0.0f;
		g.originY = 0.0f;
		g.texel = kTex;
		g.worldSize = kN * kTex;
		g.hasValidFloor = true;
		g.floorZ.assign(kN * kN, M::kInvalidFloorZ);
		g.sideBits.assign(kN * kN, 0u);
		g.texelRoom.assign(kN * kN, -1);
		auto adj = std::make_shared<std::vector<std::vector<int>>>(3);
		(*adj)[0] = { 1 };
		(*adj)[1] = { 0 };
		g.roomAdj = adj;
		auto at = [](int x, int y) { return static_cast<std::size_t>(y * kN + x); };

		for (int y = 4; y <= 27; ++y) {
			for (int x = 4; x <= 27; ++x) {
				const auto t = at(x, y);
				g.floorZ[t] = 50.0f;
				g.texelRoom[t] = (x <= 15) ? 0 : (y >= 22 ? 2 : 1);
				std::uint8_t b = 0;
				if (x == 4) b |= N::kSideW;
				if (x == 27) b |= N::kSideE;
				if (y == 4) b |= N::kSideS;
				if (y == 27) b |= N::kSideN;
				if (y != 16) {
					if (x == 15) b |= N::kSideE;
					if (x == 16) b |= N::kSideW;
				}
				g.sideBits[t] = b;
			}
		}

		// Light 0 inside Room 0 at (10, 16)
		M::LightQuery l0;
		l0.lightId = 0x1001u;
		l0.x = 10.5f * kTex; l0.y = 16.5f * kTex; l0.z = 90.0f; l0.radius = 200.0f;
		l0.rooms[0] = 0; l0.roomCount = 1;
		// Light 1: wall-mounted sconce 1 texel outside Room 0 west wall at (3, 10) -> must anchor at (4, 10)
		float gz1 = 0.0f;
		int   ax1 = -1, ay1 = -1;
		const bool anchorOk = M::FindLightAnchorTexel(g, 3.5f * kTex, 10.5f * kTex, 2, gz1, ax1, ay1);
		M::LightQuery l1;
		l1.lightId = 0x1002u;
		l1.x = 3.5f * kTex; l1.y = 10.5f * kTex; l1.z = 100.0f; l1.radius = 180.0f;
		l1.anchorX = ax1; l1.anchorY = ay1;
		l1.rooms[0] = 0; l1.roomCount = 1;

		M::LightMaskCache          cache;
		std::vector<std::uint16_t> r16;
		const bool up1 = cache.Update(g, { l0, l1 }, 1.0f, r16);
		const bool sameRoomVis = (r16[at(12, 16)] & 1u) != 0;
		const bool throughDoorVis = (r16[at(18, 16)] & 1u) != 0;
		const bool behindWallBlk = (r16[at(18, 8)] & 1u) == 0;
		const bool unconnectedRoomBlk = (r16[at(18, 24)] & 1u) == 0;
		const bool sconceVis = (r16[at(6, 10)] & 2u) != 0;

		// Repeat identical call -> 0 uploads
		const bool upSame = cache.Update(g, { l0, l1 }, 1.0f, r16);
		const auto missesBeforeSwap = cache.cacheMisses;
		// Swap slots [l1, l0] -> 0 cache misses, 2 hits, bit 0 and bit 1 swapped!
		const bool upSwap = cache.Update(g, { l1, l0 }, 1.0f, r16);
		const bool swapZeroMiss = (cache.cacheMisses == missesBeforeSwap);
		const bool swappedBits = (r16[at(12, 16)] & 2u) != 0 && (r16[at(6, 10)] & 1u) != 0;

		// Move l0 by 1 texel -> cache miss + recompute
		M::LightQuery l0Moved = l0;
		l0Moved.x += kTex;
		const auto missesBeforeMove = cache.cacheMisses;
		const bool upMove = cache.Update(g, { l1, l0Moved }, 1.0f, r16);
		const bool moveMiss = (cache.cacheMisses == missesBeforeMove + 1);

		const bool ok = anchorOk && ax1 == 4 && ay1 == 10 && up1 && sameRoomVis && throughDoorVis && behindWallBlk && unconnectedRoomBlk &&
		                sconceVis && !upSame && upSwap && swapZeroMiss && swappedBits && upMove && moveMiss;
		Check(ok, "indoor lightmask: room+SideBits dual block, 2-texel sconce anchor, 0-upload idle, slot-swap reuse, 1-texel move invalidation",
			std::format("anchor({},{}) vis same/door/wall/unconn={}/{}/{}/{} sconce {}, up1/same/swap/move={}/{}/{}/{}, swapZeroMiss {} moveMiss {}",
				ax1, ay1, sameRoomVis, throughDoorVis, behindWallBlk, unconnectedRoomBlk, sconceVis, up1, upSame, upSwap, upMove, swapZeroMiss, moveMiss));
	}

	void TestIndoorRaymarchOnWarp()
	{
		ID3D11Device*        dev = nullptr;
		ID3D11DeviceContext* ctx = nullptr;
		if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &dev, nullptr, &ctx))) {
			Check(false, "indoor raymarch: WARP device creation", "D3D11CreateDevice failed");
			return;
		}
		auto compile = [](const std::string& a_src, const char* a_profile) -> ID3DBlob* {
			ID3DBlob* code = nullptr;
			ID3DBlob* err = nullptr;
			const HRESULT hr = D3DCompile(a_src.data(), a_src.size(), "IndoorRayTest", nullptr, nullptr, "main", a_profile,
				D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &err);
			if (FAILED(hr) && err) std::printf("IndoorRayTest compile error: %s\n", static_cast<const char*>(err->GetBufferPointer()));
			if (err) err->Release();
			return SUCCEEDED(hr) ? code : nullptr;
		};
		const std::string vsSrc = std::string(RaymarchShaders::kCommon) + RaymarchShaders::kVS;
		const std::string marchSrc = std::string(RaymarchShaders::kCommon) + RaymarchShaders::kMarchPS;
		const std::string compSrc = std::string(RaymarchShaders::kCommon) + RaymarchShaders::kCompositePS;
		const std::string tempSrc = std::string(RaymarchShaders::kCommon) + RaymarchShaders::kTemporalPS;
		ID3DBlob* vsBlob = compile(vsSrc, "vs_5_0");
		ID3DBlob* mBlob = compile(marchSrc, "ps_5_0");
		ID3DBlob* cBlob = compile(compSrc, "ps_5_0");
		ID3DBlob* tBlob = compile(tempSrc, "ps_5_0");
		ID3D11VertexShader* vs = nullptr;
		ID3D11PixelShader*  marchPs = nullptr;
		ID3D11PixelShader*  compPs = nullptr;
		ID3D11PixelShader*  tempPs = nullptr;
		ID3D11Buffer*       cb = nullptr;
		ID3D11SamplerState* samp = nullptr;
		D3D11_BUFFER_DESC cbd{ sizeof(RaymarchShaders::RayCB), D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0 };
		D3D11_SAMPLER_DESC sd{};
		sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
		sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
		const bool shadersOk = vsBlob && mBlob && cBlob && tBlob &&
		                       SUCCEEDED(dev->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, &vs)) &&
		                       SUCCEEDED(dev->CreatePixelShader(mBlob->GetBufferPointer(), mBlob->GetBufferSize(), nullptr, &marchPs)) &&
		                       SUCCEEDED(dev->CreatePixelShader(cBlob->GetBufferPointer(), cBlob->GetBufferSize(), nullptr, &compPs)) &&
		                       SUCCEEDED(dev->CreatePixelShader(tBlob->GetBufferPointer(), tBlob->GetBufferSize(), nullptr, &tempPs)) &&
		                       SUCCEEDED(dev->CreateBuffer(&cbd, nullptr, &cb)) && SUCCEEDED(dev->CreateSamplerState(&sd, &samp));
		if (vsBlob) vsBlob->Release();
		if (mBlob) mBlob->Release();
		if (cBlob) cBlob->Release();
		if (tBlob) tBlob->Release();
		if (!shadersOk) {
			Check(false, "indoor raymarch: shader compilation", "VS/MarchPS/CompositePS/TemporalPS failed");
			if (samp) samp->Release();
			if (cb) cb->Release();
			if (tempPs) tempPs->Release();
			if (compPs) compPs->Release();
			if (marchPs) marchPs->Release();
			if (vs) vs->Release();
			ctx->Release();
			dev->Release();
			return;
		}

		// 1x1 targets (depth, marchOut, compOut) + 4x4 columns + 4x4 lightMask
		auto mkTex = [&](UINT a_w, UINT a_h, DXGI_FORMAT a_fmt, UINT a_bind, const void* a_init, UINT a_pitch,
						 ID3D11Texture2D*& a_t, ID3D11ShaderResourceView*& a_srv, ID3D11RenderTargetView*& a_rtv) {
			D3D11_TEXTURE2D_DESC d{};
			d.Width = a_w; d.Height = a_h; d.MipLevels = d.ArraySize = 1; d.Format = a_fmt; d.SampleDesc.Count = 1;
			d.Usage = D3D11_USAGE_DEFAULT; d.BindFlags = a_bind;
			D3D11_SUBRESOURCE_DATA init{ a_init, a_pitch, 0 };
			if (FAILED(dev->CreateTexture2D(&d, a_init ? &init : nullptr, &a_t))) return false;
			if ((a_bind & D3D11_BIND_SHADER_RESOURCE) && FAILED(dev->CreateShaderResourceView(a_t, nullptr, &a_srv))) return false;
			if ((a_bind & D3D11_BIND_RENDER_TARGET) && FAILED(dev->CreateRenderTargetView(a_t, nullptr, &a_rtv))) return false;
			return true;
		};
		// Camera looking along +Y, near=10, far=1000, scene depth at y=500 -> d = (500*A + B)/500
		constexpr float kNear = 10.0f, kFar = 1000.0f;
		constexpr float kA = kFar / (kFar - kNear);
		constexpr float kB = -kNear * kFar / (kFar - kNear);
		const float     depthVal = (500.0f * kA + kB) / 500.0f;
		ID3D11Texture2D*          depthTex = nullptr, *marchTex = nullptr, *compTex = nullptr, *colTex = nullptr, *upTex = nullptr, *lmTex = nullptr;
		ID3D11ShaderResourceView* depthSrv = nullptr, *marchSrv = nullptr, *compSrv = nullptr, *colSrv = nullptr, *upSrv = nullptr, *lmSrv = nullptr;
		ID3D11RenderTargetView*   depthRtv = nullptr, *marchRtv = nullptr, *compRtv = nullptr, *colRtv = nullptr, *upRtv = nullptr, *lmRtv = nullptr;
		const float               zeroUp[4 * 4 * 2]{};
		mkTex(1, 1, DXGI_FORMAT_R32_FLOAT, D3D11_BIND_SHADER_RESOURCE, &depthVal, sizeof(float), depthTex, depthSrv, depthRtv);
		mkTex(1, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET, nullptr, 0, marchTex, marchSrv, marchRtv);
		mkTex(1, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET, nullptr, 0, compTex, compSrv, compRtv);
		mkTex(4, 4, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D11_BIND_SHADER_RESOURCE, nullptr, 0, colTex, colSrv, colRtv);
		mkTex(4, 4, DXGI_FORMAT_R32G32_FLOAT, D3D11_BIND_SHADER_RESOURCE, zeroUp, 4 * 2 * sizeof(float), upTex, upSrv, upRtv);
		mkTex(4, 4, DXGI_FORMAT_R16_UINT, D3D11_BIND_SHADER_RESOURCE, nullptr, 0, lmTex, lmSrv, lmRtv);

		auto makeBaseCb = [&](float a_eyeX, float a_eyeY, float a_eyeZ) {
			RaymarchShaders::RayCB rc{};
			// InvViewProj for +Y look, +X right, +Z up
			rc.invViewProj[0] = 1.0f;
			rc.invViewProj[6] = 1.0f;
			rc.invViewProj[11] = 1.0f / kB;
			rc.invViewProj[13] = 1.0f;
			rc.invViewProj[15] = -kA / kB;
			rc.field[0] = -256.0f; rc.field[1] = -256.0f; rc.field[2] = 512.0f; rc.field[3] = 1.0f;
			rc.box[0] = -16.0f; rc.box[1] = 300.0f; rc.box[2] = 512.0f; rc.box[3] = 32.0f;
			rc.fog[0] = 0.8f; rc.fog[1] = 1.5f;
			rc.depth[0] = kA; rc.depth[1] = kB; rc.depth[2] = 1.0f; rc.depth[3] = 1.0f;
			rc.lowRes[0] = 1.0f; rc.lowRes[1] = 1.0f; rc.lowRes[2] = 1.0f;
			rc.posAdjust[0] = a_eyeX; rc.posAdjust[1] = a_eyeY; rc.posAdjust[2] = a_eyeZ;
			rc.distFog[0] = 1e6f; rc.distFog[1] = 2e6f; rc.distFog[2] = 1.0f; rc.distFog[3] = 0.0f;
			rc.body[0] = 2.0f;
			rc.fluff2[3] = 300.0f;
			return rc;
		};
		auto runPass = [&](const RaymarchShaders::RayCB& a_rc, std::array<float, 4>& a_marchOut, std::array<float, 4>& a_compOut) {
			ctx->UpdateSubresource(cb, 0, nullptr, &a_rc, 0, 0);
			const D3D11_VIEWPORT vp{ 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f };
			ctx->RSSetViewports(1, &vp);
			ctx->IASetInputLayout(nullptr);
			ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
			ctx->VSSetShader(vs, nullptr, 0);
			ctx->PSSetConstantBuffers(0, 1, &cb);
			ctx->PSSetSamplers(0, 1, &samp);
			// Pass 1: March
			ctx->OMSetRenderTargets(1, &marchRtv, nullptr);
			ctx->PSSetShader(marchPs, nullptr, 0);
			ID3D11ShaderResourceView* mIn[2]{ depthSrv, colSrv };
			ctx->PSSetShaderResources(0, 2, mIn);
			ctx->PSSetShaderResources(4, 1, &upSrv);
			ctx->Draw(3, 0);
			ID3D11ShaderResourceView* noSrv[3]{};
			ctx->PSSetShaderResources(0, 3, noSrv);
			ctx->PSSetShaderResources(4, 1, noSrv);
			// Pass 2: Composite
			ctx->OMSetRenderTargets(1, &compRtv, nullptr);
			ctx->PSSetShader(compPs, nullptr, 0);
			ID3D11ShaderResourceView* cIn[3]{ depthSrv, colSrv, marchSrv };
			ctx->PSSetShaderResources(0, 3, cIn);
			ctx->PSSetShaderResources(4, 1, &upSrv);
			ctx->PSSetShaderResources(21, 1, &lmSrv);
			ctx->Draw(3, 0);
			ctx->PSSetShaderResources(0, 3, noSrv);
			ctx->PSSetShaderResources(4, 1, noSrv);
			ctx->PSSetShaderResources(21, 1, noSrv);
			ctx->OMSetRenderTargets(0, nullptr, nullptr);
			for (int c = 0; c < 4; ++c) {
				a_marchOut[c] = ReadFloatTex(dev, ctx, marchTex, 1, 4, c)[0];
				a_compOut[c] = ReadFloatTex(dev, ctx, compTex, 1, 4, c)[0];
			}
		};

		// Subtest 1: Point-Load boundary prevents floating ghost floor between two adjacent storeys (z=0 and z=200)
		{
			float cols[4 * 4 * 4]{};
			for (int y = 0; y < 4; ++y) {
				for (int x = 0; x < 4; ++x) {
					float* p = &cols[(y * 4 + x) * 4];
					p[0] = 50.0f; p[1] = 3.0f; p[2] = (x < 2 ? 0.0f : 200.0f); p[3] = 1.0f;
				}
			}
			ctx->UpdateSubresource(colTex, 0, nullptr, cols, 4 * 4 * sizeof(float), 0);
			// Shoot ray right along the x=0 border (u=0.5) at z=110 (mid-air gap between [0..50] and [200..250])
			auto rcOut = makeBaseCb(0.0f, -200.0f, 110.0f);
			rcOut.body[2] = 0.0f;   // outdoor bilinear
			auto rcIn = rcOut;
			rcIn.body[2] = 1.0f; rcIn.body[3] = 0.55f; rcIn.indoor[1] = 4.0f; rcIn.indoor[3] = 1.0f;   // indoor point Load
			std::array<float, 4> mOut{}, cOut{}, mIn{}, cIn{};
			runPass(rcOut, mOut, cOut);
			runPass(rcIn, mIn, cIn);
			Check(mOut[0] > 0.05f && mIn[0] == 0.0f,
				"indoor raymarch: point-loaded Columns eliminate bilinear ghost floor between adjacent storeys",
				std::format("outdoor bilinear ghost fog {:.4f} (>0.05), indoor point-Load fog {:.6f} (0.000000)", mOut[0], mIn[0]));
		}

		// Subtest 2: Dark-room darkAlphaCap (<= 10% black smoke), 300 ms fade linearity, and Style 1/3 linear->sRGB <= 2/255
		{
			auto srgbToLinear = [](float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); };
			auto linearToSrgb = [](float c) { return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f; };
			float cols[4 * 4 * 4]{};
			for (int i = 0; i < 16; ++i) {
				cols[i * 4 + 0] = 100.0f; cols[i * 4 + 1] = 25.0f; cols[i * 4 + 2] = 0.0f; cols[i * 4 + 3] = 1.0f;
			}
			ctx->UpdateSubresource(colTex, 0, nullptr, cols, 4 * 4 * sizeof(float), 0);
			auto rc = makeBaseCb(0.0f, -200.0f, 10.0f);   // ray inside lower 10% of very dense layer
			rc.body[2] = 1.0f;
			rc.body[3] = IndoorPresets::kDarkAlphaFloor;  // 0.10 cap in dark room
			rc.indoor[1] = 4.0f;
			rc.indoor[3] = 1.0f;
			// Style 1: floorFloor = 0
			rc.indoor[0] = 0.0f;
			std::array<float, 4> m1{}, c1{}, mHalf{}, cHalf{}, m3{}, c3{};
			runPass(rc, m1, c1);
			// Half-way fade (150 ms -> indoorFade = 0.5) must produce ~0.05, not early-saturated 0.10 (GPT review #5)
			rc.indoor[3] = 0.5f;
			runPass(rc, mHalf, cHalf);
			rc.indoor[3] = 1.0f;
			// Style 3: linear working-space floorFloor = ToWorking(1.5/255) -> final sRGB on black bg <= 2/255
			rc.indoor[0] = srgbToLinear(IndoorPresets::ForStyle(3).floorFloorSrgb);
			runPass(rc, m3, c3);
			const float liftS3Srgb = linearToSrgb(c3[3] * c3[0]);
			const bool  ok = m1[0] <= 0.1001f && c1[3] <= 0.1001f && c1[0] == 0.0f &&
			                 std::fabs(mHalf[0] - 0.05f) < 0.005f &&
			                 m3[0] <= 0.1001f && c3[3] <= 0.1001f && liftS3Srgb <= (2.0f / 255.0f);
			Check(ok, "indoor raymarch: darkAlphaCap <= 0.10, linear 300ms fade, Style 1 (0/255) & Style 3 linear->sRGB <= 2/255",
				std::format("S1 a={:.4f} rgb={:.6f}, fade0.5 a={:.4f} (~0.05), S3 a={:.4f} sRGB={:.5f} (<= {:.5f})",
					c1[3], c1[0], mHalf[0], c3[3], liftS3Srgb, 2.0f / 255.0f));
		}

		// Subtest 3: Non-uniform LocalGlowFog t21 IndoorLightMask proves per-step (j=0..3) lookup, not single-point lookup
		{
			std::uint16_t maskAll[16];
			std::uint16_t maskSplit[16];
			for (int y = 0; y < 4; ++y) {
				for (int x = 0; x < 4; ++x) {
					maskAll[y * 4 + x] = 0x0001u;                  // bit 0 ON everywhere, bit 1 OFF everywhere
					maskSplit[y * 4 + x] = (y >= 2) ? 0x0001u : 0u; // bit 0 ON only in far half (y >= 0), blocked in near half (y < 0)
				}
			}
			auto rc = makeBaseCb(0.0f, -200.0f, 20.0f);
			rc.body[2] = 1.0f; rc.body[3] = 0.55f;
			rc.indoor[0] = 0.0f; rc.indoor[1] = 4.0f; rc.indoor[2] = 1.0f; rc.indoor[3] = 1.0f;
			rc.lightInfo[0] = 2.0f; rc.lightInfo[1] = 1.0f; rc.lightInfo[2] = 1.0f; rc.lightInfo[3] = 0.0f;
			// Light 0 (red) and Light 1 (green) placed at world y = 0 (midway along ray spanning [-200, +300])
			rc.lightPos[0][0] = 0.0f; rc.lightPos[0][1] = 200.0f; rc.lightPos[0][2] = 10.0f; rc.lightPos[0][3] = 250.0f;
			rc.lightCol[0][0] = 4.0f; rc.lightCol[0][1] = 0.0f;   rc.lightCol[0][2] = 0.0f;  rc.lightCol[0][3] = 0.0f;
			rc.lightPos[1][0] = 0.0f; rc.lightPos[1][1] = 200.0f; rc.lightPos[1][2] = 10.0f; rc.lightPos[1][3] = 250.0f;
			rc.lightCol[1][0] = 0.0f; rc.lightCol[1][1] = 4.0f;   rc.lightCol[1][2] = 0.0f;  rc.lightCol[1][3] = 0.0f;
			ctx->UpdateSubresource(lmTex, 0, nullptr, maskAll, 4 * sizeof(std::uint16_t), 0);
			std::array<float, 4> mAll{}, cAll{}, mSp{}, cSp{};
			runPass(rc, mAll, cAll);
			ctx->UpdateSubresource(lmTex, 0, nullptr, maskSplit, 4 * sizeof(std::uint16_t), 0);
			runPass(rc, mSp, cSp);
			Check(cAll[0] > 0.05f && cAll[1] == 0.0f && cSp[0] > 0.01f && cSp[0] < cAll[0] * 0.85f && cSp[1] == 0.0f,
				"indoor raymarch: LocalGlowFog t21 non-uniform mask blocks per-step (partial ray < full ray, blocked bit = 0.000)",
				std::format("all R={:.3f} G={:.6f}, splitFarOnly R={:.3f} (< {:.3f}) G={:.6f}", cAll[0], cAll[1], cSp[0], cAll[0] * 0.85f, cSp[1]));
		}

		// Subtest 4: kTemporalPS enforces indoor darkAlphaCap even when history held 0.55 and TemporalClamp = 0 (GPT review #2)
		{
			ID3D11Texture2D*          histTex = nullptr, *tempOutTex = nullptr;
			ID3D11ShaderResourceView* histSrv = nullptr, *tempOutSrv = nullptr;
			ID3D11RenderTargetView*   histRtv = nullptr, *tempOutRtv = nullptr;
			const float               histInit[4]{ 0.55f, 0.5f, 250.0f, 500.0f };
			const float               curInit[4]{ 0.10f, 0.5f, 250.0f, 500.0f };
			mkTex(1, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D11_BIND_SHADER_RESOURCE, histInit, 4 * sizeof(float), histTex, histSrv, histRtv);
			mkTex(1, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D11_BIND_RENDER_TARGET, nullptr, 0, tempOutTex, tempOutSrv, tempOutRtv);
			ctx->UpdateSubresource(marchTex, 0, nullptr, curInit, 4 * sizeof(float), 0);
			auto rc = makeBaseCb(0.0f, -200.0f, 20.0f);
			// prevViewProj = inverse of InvViewProj (+Y look: clip = (x, z, y*A + B, y))
			rc.prevViewProj[0] = 1.0f;
			rc.prevViewProj[6] = kA;
			rc.prevViewProj[7] = 1.0f;
			rc.prevViewProj[9] = 1.0f;
			rc.prevViewProj[14] = kB;
			rc.prevPos[3] = 1.0f;
			rc.temporal[0] = 0.1f; rc.temporal[1] = 0.1f; rc.temporal[2] = 0.0f;   // TemporalClamp = 0
			rc.body[2] = 1.0f; rc.body[3] = IndoorPresets::kDarkAlphaFloor;        // cap = 0.10
			rc.indoor[1] = 4.0f; rc.indoor[3] = 1.0f;
			ctx->UpdateSubresource(cb, 0, nullptr, &rc, 0, 0);
			const D3D11_VIEWPORT vp{ 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f };
			ctx->RSSetViewports(1, &vp);
			ctx->OMSetRenderTargets(1, &tempOutRtv, nullptr);
			ctx->VSSetShader(vs, nullptr, 0);
			ctx->PSSetShader(tempPs, nullptr, 0);
			ctx->PSSetConstantBuffers(0, 1, &cb);
			ctx->PSSetShaderResources(0, 1, &depthSrv);
			ID3D11ShaderResourceView* tIn[2]{ marchSrv, histSrv };
			ctx->PSSetShaderResources(2, 2, tIn);
			ctx->Draw(3, 0);
			ID3D11ShaderResourceView* noSrv[4]{};
			ctx->PSSetShaderResources(0, 4, noSrv);
			ctx->OMSetRenderTargets(0, nullptr, nullptr);
			const float tempAlpha = ReadFloatTex(dev, ctx, tempOutTex, 1, 4, 0)[0];
			if (histSrv) histSrv->Release();
			if (histTex) histTex->Release();
			if (tempOutRtv) tempOutRtv->Release();
			if (tempOutTex) tempOutTex->Release();
			Check(tempAlpha <= 0.1001f && tempAlpha >= 0.09f,
				"indoor raymarch: kTemporalPS enforces indoor darkAlphaCap (<= 0.10) even with 0.55 history and TemporalClamp=0",
				std::format("temporal alpha {:.4f} (would be 0.5050 uncapped)", tempAlpha));
		}

		for (auto* p : { depthSrv, marchSrv, compSrv, colSrv, upSrv, lmSrv }) if (p) p->Release();
		for (auto* p : { depthRtv, marchRtv, compRtv, colRtv, upRtv, lmRtv }) if (p) p->Release();
		for (auto* p : { depthTex, marchTex, compTex, colTex, upTex, lmTex }) if (p) p->Release();
		samp->Release();
		cb->Release();
		tempPs->Release();
		compPs->Release();
		marchPs->Release();
		vs->Release();
		ctx->Release();
		dev->Release();
	}
	void TestPhase123Regressions()
	{
		// 1. LightMaskCache flickering radius ceiling (63 -> 50 -> 63 = 0 misses/uploads; 63 -> 65 = recompute + upload; Codex #4)
		{
			M::BuiltGrid g{};
			g.resolution = 16;
			g.texel = 32.0f;
			g.worldSize = 512.0f;
			g.originX = 0.0f;
			g.originY = 0.0f;
			g.floorGen = 1;
			g.hasValidFloor = true;
			g.floorZ.assign(16 * 16, 0.0f);
			g.sideBits.assign(16 * 16, 0u);
			M::LightQuery q{};
			q.lightId = 0x1001;
			q.x = 256.0f; q.y = 256.0f; q.z = 16.0f;
			q.anchorX = 8; q.anchorY = 8;
			q.radius = 63.0f;
			M::LightMaskCache cache;
			std::vector<std::uint16_t> out;
			const bool up0 = cache.Update(g, { q }, 1.0f, out);
			const auto miss0 = cache.cacheMisses;
			q.radius = 50.0f;
			const bool upShrink = cache.Update(g, { q }, 1.0f, out);
			q.radius = 63.0f;
			const bool upBack = cache.Update(g, { q }, 1.0f, out);
			const auto missFlicker = cache.cacheMisses;
			q.radius = 65.0f;
			const bool upExpand = cache.Update(g, { q }, 1.0f, out);
			const auto missExpand = cache.cacheMisses;
			Check(up0 && !upShrink && !upBack && missFlicker == miss0 && upExpand && missExpand == miss0 + 1,
				"phase1b lightmask: flicker 63->50->63 has 0 misses/uploads, expand 63->65 recomputes & uploads",
				std::format("up0/shrink/back/expand={}/{}/{}/{}, misses {}/{}/{}", up0, upShrink, upBack, upExpand, miss0, missFlicker, missExpand));
		}

		// 2. NoiseVolume one-fetch (64^3 Value + Perlin-Worley + same-point Measure stats & corr bounds)
		{
			const auto vVal = NoiseVolume::BuildValueOneFetch();
			const auto sVal = NoiseVolume::Measure(vVal, true, true);
			const auto vPw = NoiseVolume::BuildPerlinWorley(true);
			const auto sPw = NoiseVolume::Measure(vPw, true, true);
			bool corrFinite = !sPw.corr.empty() && !sVal.corr.empty();
			for (float c : sPw.corr) {
				if (!std::isfinite(c) || c < -1.001f || c > 1.001f) { corrFinite = false; break; }
			}
			const bool ok = vVal.size == 64 && vPw.size == 64 &&
			                std::fabs(sVal.mean - 0.5f) < 0.03f && std::fabs(sPw.mean - 0.5f) < 0.03f &&
			                sPw.q10 < sPw.q90 && sPw.var[0] > 0.005f && sPw.var[1] > 0.005f && corrFinite;
			Check(ok, "phase2a noise one-fetch: 64^3 Value & Perlin-Worley mean ~0.5, q10<q90, finite corr",
				std::format("valMean={:.3f} pwMean={:.3f} q10/q90={:.3f}/{:.3f} var={:.4f}/{:.4f} corrOk={}",
					sVal.mean, sPw.mean, sPw.q10, sPw.q90, sPw.var[0], sPw.var[1], corrFinite));
		}

		// 3. WindSim WARP: CSFlowGrad non-null & finite + ActorEddies bounded alternating swirls (0 = still, 2 = bounded curl)
		{
			ID3D11Device*        dev = nullptr;
			ID3D11DeviceContext* ctx = nullptr;
			if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &dev, nullptr, &ctx))) {
				Check(false, "phase2b/3 windsim WARP: device creation", "D3D11CreateDevice failed");
				return;
			}
			WindSim     sim;
			std::string err;
			const bool  created = sim.Create(dev, 64, err, 0);
			if (!created) {
				Check(false, "phase2b/3 windsim WARP: Create", err);
				ctx->Release();
				dev->Release();
				return;
			}
			WindShaders::SimCB cb{};
			cb.grid[0] = 0.0f; cb.grid[1] = 0.0f; cb.grid[2] = 32.0f; cb.grid[3] = 64.0f;
			cb.time[0] = 1.0f / 30.0f;
			cb.wind[2] = 0.5f; cb.wind[3] = 2.0f;
			cb.gust[2] = 0.06f; cb.gust[3] = 0.2f;
			// Case A: 0 eddies in still air -> velocity stays 0.0
			sim.Reset(ctx);
			cb.pushHead[3] = 0.0f;
			sim.Step(ctx, cb, nullptr, 6);
			const auto vx0 = ReadFloatTex(dev, ctx, sim.VelTexture(), 64, 2, 0);
			float maxV0 = 0.0f;
			for (float v : vx0) maxV0 = std::max(maxV0, std::fabs(v));
			// Case B: 2 alternating eddies over 120 steps (4 s) -> nonzero swirl, tightly bounded near 0.429*220 (~94 u/s)
			sim.Reset(ctx);
			cb.pushHead[3] = 2.0f;
			cb.eddies[0][0] = 900.0f;  cb.eddies[0][1] = 1024.0f; cb.eddies[0][2] = 1.0f / (96.0f * 96.0f); cb.eddies[0][3] = +220.0f;
			cb.eddies[1][0] = 1150.0f; cb.eddies[1][1] = 1024.0f; cb.eddies[1][2] = 1.0f / (96.0f * 96.0f); cb.eddies[1][3] = -220.0f;
			for (int s = 0; s < 120; ++s) {
				cb.time[1] = (s + 1) * cb.time[0];
				sim.Step(ctx, cb, nullptr, 6);
			}
			const auto vx2 = ReadFloatTex(dev, ctx, sim.VelTexture(), 64, 2, 0);
			const auto vy2 = ReadFloatTex(dev, ctx, sim.VelTexture(), 64, 2, 1);
			float maxV2 = 0.0f;
			bool  finite = true;
			for (std::size_t i = 0; i < vx2.size(); ++i) {
				if (!std::isfinite(vx2[i]) || !std::isfinite(vy2[i])) { finite = false; break; }
				maxV2 = std::max(maxV2, std::hypot(vx2[i], vy2[i]));
			}
			const bool hasFg = sim.FlowGradSrv() != nullptr;
			Check(hasFg && maxV0 == 0.0f && finite && maxV2 > 5.0f && maxV2 < 160.0f,
				"phase2b/3 windsim WARP: FlowGradSrv valid, eddy=0 still, eddy=2 alternating swirls tightly bounded over 120 steps",
				std::format("flowGrad={} maxV(0)={:.4f} maxV(2)={:.2f} finite={}", hasFg, maxV0, maxV2, finite));

			// Case C: low-strength / fading eddy (w=1.3, ~actorEddies=0.01) must NOT brake ambient wind (Codex + Claude 2026-12-01)
			auto runAmbient = [&](float a_eddyW) {
				sim.Reset(ctx);
				WindShaders::SimCB c2 = cb;
				c2.wind[0] = 100.0f; c2.wind[1] = 0.0f;
				c2.pushHead[3] = a_eddyW > 0.0f ? 1.0f : 0.0f;
				c2.eddies[0][0] = 1024.0f; c2.eddies[0][1] = 1024.0f; c2.eddies[0][2] = 1.0f / (96.0f * 96.0f); c2.eddies[0][3] = a_eddyW;
				for (int s = 0; s < 30; ++s) {
					c2.time[1] = (s + 1) * c2.time[0];
					sim.Step(ctx, c2, nullptr, 6);
				}
				return ReadFloatTex(dev, ctx, sim.VelTexture(), 64, 2, 0);
			};
			const auto vxBase = runAmbient(0.0f);
			const auto vxWeak = runAmbient(1.3f);
			float maxDiff = 0.0f;
			bool  cFinite = vxBase.size() == vxWeak.size() && !vxBase.empty();
			for (std::size_t i = 0; i < vxBase.size() && cFinite; ++i) {
				if (!std::isfinite(vxBase[i]) || !std::isfinite(vxWeak[i])) {
					cFinite = false;
					break;
				}
				maxDiff = std::max(maxDiff, std::fabs(vxWeak[i] - vxBase[i]));
			}
			Check(cFinite && maxDiff < 1.5f,
				"phase3 eddy envelope: low-strength/fading eddy (w=1.3) vanishes continuously without braking 100 u/s ambient wind",
				std::format("finite={} max|vx(w=1.3)-vx(w=0)|={:.4f} u/s (<1.5)", cFinite, maxDiff));
			sim.Release();
			ctx->Release();
			dev->Release();
		}
	}
}

int RunIndoorFieldChecks(bool a_soak)
{
	g_fail = 0;
	TestSeverioDoorMetaAndSymmetry();
	TestMultiLevelAndRecenter();
	TestLineVisible();
	TestLightMask16();
	TestIndoorWindSimOnWarp(a_soak);
	TestIndoorRaymarchOnWarp();
	TestPhase123Regressions();
	return g_fail;
}
