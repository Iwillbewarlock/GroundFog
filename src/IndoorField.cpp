#include "PCH.h"

#include "IndoorField.h"

#include <Windows.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace IndoorField
{
	namespace
	{
		namespace M = IndoorFieldMath;

		constexpr int kObstacleRecheckTicks = 60;
		constexpr int kFloorCheckEvery = 30;

		template <class T>
		void SafeRelease(T*& a_p)
		{
			if (a_p) {
				a_p->Release();
				a_p = nullptr;
			}
		}

		struct Texture
		{
			ID3D11Texture2D*          tex{ nullptr };
			ID3D11ShaderResourceView* srv{ nullptr };
		};

		void ReleaseTex(Texture& a_t)
		{
			SafeRelease(a_t.srv);
			SafeRelease(a_t.tex);
		}

		bool CreateTex(ID3D11Device* a_dev, int a_n, DXGI_FORMAT a_fmt, Texture& a_out)
		{
			ReleaseTex(a_out);
			D3D11_TEXTURE2D_DESC d{};
			d.Width = d.Height = static_cast<UINT>(a_n);
			d.MipLevels = d.ArraySize = 1;
			d.Format = a_fmt;
			d.SampleDesc.Count = 1;
			d.Usage = D3D11_USAGE_DEFAULT;
			d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
			return SUCCEEDED(a_dev->CreateTexture2D(&d, nullptr, &a_out.tex)) &&
			       SUCCEEDED(a_dev->CreateShaderResourceView(a_out.tex, nullptr, &a_out.srv));
		}

		enum class JobKind
		{
			kNone,
			kFullBuild,
			kReflood,
			kRecenter
		};

		struct WorkerJob
		{
			JobKind                             kind{ JobKind::kNone };
			std::uint64_t                       entryGen{ 0 };
			std::uint64_t                       floorGen{ 0 };
			M::SnapshotInput                    snap;
			std::shared_ptr<const M::BuiltGrid> base;
			int                                 newStart{ -1 };
			float                               playerX{ 0.0f };
			float                               playerY{ 0.0f };
			float                               recenterDistance{ 0.0f };
			bool                                hasWater{ false };
			float                               waterHeight{ -1.0e30f };
			std::vector<M::MistObb>             mistObbs;
			M::MistConfig                       mistCfg;
			std::vector<std::uint32_t>          previouslyCulledIds;
		};

		// Shared state between main thread, worker thread, and render thread.
		// Worker thread runs detached and holds a shared_ptr to WorkerState so process exit / DLL unload never triggers
		// std::terminate or loader-lock deadlocks while still shutting down cleanly when Release() signals stop.
		struct WorkerState
		{
			std::mutex              lock;
			std::condition_variable cv;
			bool                    started{ false };
			bool                    stop{ false };
			bool                    busy{ false };
			WorkerJob               pending;
		};

		std::atomic<std::uint64_t>   g_entryGen{ 1 };
		std::atomic<std::uint64_t>   g_nextFloorGen{ 1 };
		std::atomic<bool>            g_drawnReady{ false };
		std::atomic<std::uint64_t>   g_drawnFloorGen{ 0 };
		std::atomic<std::int64_t>    g_lastDrawnMs{ 0 };
		std::atomic<bool>            g_hasCulledMist{ false };
		std::shared_ptr<WorkerState> g_workerState = std::make_shared<WorkerState>();

		std::int64_t SteadyNowMs()
		{
			return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
		}

		std::mutex                          g_resultLock;
		std::shared_ptr<const M::BuiltGrid> g_completedForGpu;    // waiting for FogRenderer::Draw upload
		std::shared_ptr<const M::BuiltGrid> g_latestBuilt;        // kept for main-thread floor-switch & recenter checks

		// Main-thread tracking state (TickMainThread / RestoreCulledMistMainThread only).
		// Stores FormID -> non-owning NiAVObject* identity token (never dereferenced, never NiPointer) so we never extend
		// 3D lifetimes across cell unloads / kPreLoadGame while still detecting replaced 3D roots (Codex R2 #1).
		struct MainTrack
		{
			std::uint64_t              entryGen{ 0 };
			std::uint32_t              cellFormId{ 0 };
			bool                       submitted{ false };
			bool                       obstacleChecked{ false };
			int                        ticksSinceSubmit{ 0 };
			int                        ticksSinceFloorCheck{ 0 };
			int                        ticksSinceCullVerify{ 0 };
			float                      worldSize{ 0.0f };
			int                        resolution{ 0 };
			M::MistConfig              mistCfg;
			bool                       hasWater{ false };
			float                      waterHeight{ -1.0e30f };
			std::vector<M::MistObb>                     mistObbs;
			std::vector<std::pair<std::uint32_t, bool>> allMistStates;   // all mist candidate FormIDs + last active (!Disabled && !Deleted) state
			std::vector<std::uint32_t>                  lastReplaceableIds;
			M::FloorSwitchTracker                       switcher;
		};
		MainTrack                                       g_main;
		std::mutex                                      g_fireLock;
		std::vector<IndoorFire>                         g_indoorFires;
		std::uint64_t                                   g_indoorFiresGen{ 0 };
		std::unordered_map<std::uint32_t, std::uintptr_t> g_culledByUs;
		std::unordered_set<std::uint32_t>                 g_foreignCulled;
		int                                               g_lastLoggedCulled{ -1 };
		int                                               g_lastLoggedEligible{ -1 };
		constexpr std::int64_t                            kRenderStaleRestoreMs = 1500;

		bool OnMainThread()
		{
			auto* main = RE::Main::GetSingleton();
			return main && main->threadID == GetCurrentThreadId();
		}

		// Union of currently culled IDs and previous grid's replaceable IDs so hysteresis also stabilizes pre-cull fades (Claude R2 #5).
		std::vector<std::uint32_t> CopyHysteresisIds()
		{
			std::vector<std::uint32_t> out = g_main.lastReplaceableIds;
			out.reserve(out.size() + g_culledByUs.size());
			for (const auto& [id, ptr] : g_culledByUs) {
				(void)ptr;
				out.push_back(id);
			}
			std::sort(out.begin(), out.end());
			out.erase(std::unique(out.begin(), out.end()), out.end());
			return out;
		}

		// Render-thread GPU state (UploadIfReady / ConsumeState / Release / UpdateLightMask only)
		Texture                             g_floorZ;
		Texture                             g_floorMeta;
		Texture                             g_sideBits;
		Texture                             g_lightMask;   // N x N R16_UINT: per-texel 16-light visibility mask (t21)
		int                                 g_gpuRes{ 0 };
		GridState                           g_gpuState;
		std::shared_ptr<const M::BuiltGrid> g_gpuBuilt;
		M::LightMaskCache                   g_lightCache;
		std::vector<std::uint16_t>          g_lightMaskBuf;
		bool                                g_lightMaskUploaded{ false };
		bool                                g_pendingRebuilt{ false };
		bool                                g_pendingUploaded{ false };
		int                                 g_pendingShiftDx{ 0 };
		int                                 g_pendingShiftDy{ 0 };

		constexpr std::size_t kRoomTestBudget = 500'000;   // conservative cap (< 1 ms on main thread; Claude review #3)

		int FindRoomIndex(const RE::BSPortalGraph* a_graph, const RE::BSMultiBoundRoom* a_room)
		{
			if (!a_graph || !a_room) return -1;
			for (std::size_t i = 0; i < a_graph->rooms.size(); ++i) {
				if (a_graph->rooms[i].get() == a_room) return static_cast<int>(i);
			}
			return -1;
		}

		// Copies portal-graph room assignments (per navmesh triangle centroid +16 z) and room portal adjacency into POD
		// on the main thread (budget-capped at 4M point tests, matching IndoorProbe.cpp).
		void ReadRoomData(RE::TESObjectCELL* a_cell, const IndoorNav::Snapshot& a_nav, M::SnapshotInput& a_out)
		{
			const auto* loaded = a_cell->GetRuntimeData().loadedData;
			auto*       graph = loaded ? loaded->portalGraph.get() : nullptr;
			if (!graph || graph->rooms.empty()) return;

			const std::size_t roomCount = graph->rooms.size();
			std::size_t       totalTris = 0;
			for (const auto& m : a_nav.meshes) totalTris += m.tris.size();
			if (totalTris == 0 || totalTris * roomCount > kRoomTestBudget) return;

			a_out.roomCount = static_cast<int>(roomCount);
			a_out.meshTriRoom.resize(a_nav.meshes.size());
			for (std::size_t mi = 0; mi < a_nav.meshes.size(); ++mi) {
				const auto& mesh = a_nav.meshes[mi];
				auto&       rooms = a_out.meshTriRoom[mi];
				rooms.assign(mesh.tris.size(), -1);
				for (std::size_t ti = 0; ti < mesh.tris.size(); ++ti) {
					const auto& tri = mesh.tris[ti];
					if ((tri.flags & IndoorNav::kDeleted) != 0) continue;
					if (tri.v[0] >= mesh.verts.size() || tri.v[1] >= mesh.verts.size() || tri.v[2] >= mesh.verts.size()) continue;
					const auto& va = mesh.verts[tri.v[0]];
					const auto& vb = mesh.verts[tri.v[1]];
					const auto& vc = mesh.verts[tri.v[2]];
					const RE::NiPoint3 p{ (va.x + vb.x + vc.x) / 3.0f, (va.y + vb.y + vc.y) / 3.0f, (va.z + vb.z + vc.z) / 3.0f + 16.0f };
					for (std::size_t ri = 0; ri < roomCount; ++ri) {
						auto* room = graph->rooms[ri].get();
						if (room && room->parent && room->QPointWithin(p)) {
							rooms[ti] = static_cast<int>(ri);
							break;
						}
					}
				}
			}
			for (std::size_t ri = 0; ri < roomCount; ++ri) {
				const auto* room = graph->rooms[ri].get();
				if (!room || !room->parent) continue;
				for (const auto* portal : room->portalList) {
					if (!portal) continue;
					const int r0 = FindRoomIndex(graph, portal->entranceRoom);
					const int r1 = FindRoomIndex(graph, portal->exitRoom);
					if (r0 >= 0 && r1 >= 0 && r0 != r1) a_out.roomPortals.emplace_back(r0, r1);
				}
			}
		}

		bool IsMistModelName(std::string_view a_path, int a_scope)
		{
			return M::ClassifyMistModel(a_path, a_scope);
		}

		// Copies cell navmeshes into pure POD (main thread only); returns false if any array pointer/size changed during read.
		bool ReadNavmeshesSafe(RE::TESObjectCELL* a_cell, IndoorNav::Snapshot& a_out, std::size_t& a_obstacles)
		{
			a_out.meshes.clear();
			a_obstacles = 0;
			const auto* arr = a_cell->GetRuntimeData().navMeshes;
			if (!arr) return true;
			for (const auto& ptr : arr->navMeshes) {
				const RE::NavMesh* nm = ptr.get();
				if (!nm) continue;
				const auto* triData = nm->triangles.data();
				const auto  triSize = nm->triangles.size();
				const auto* vertData = nm->vertices.data();
				const auto  vertSize = nm->vertices.size();
				const auto* edgeData = nm->extraEdgeInfo.data();
				const auto  edgeSize = nm->extraEdgeInfo.size();
				const auto* doorData = nm->doorPortals.data();
				const auto  doorSize = nm->doorPortals.size();
				const auto* closedData = nm->closedDoors.data();
				const auto  closedSize = nm->closedDoors.size();

				IndoorNav::Mesh m;
				m.formId = nm->GetFormID();
				m.verts.reserve(vertSize);
				for (const auto& v : nm->vertices) m.verts.push_back({ v.location.x, v.location.y, v.location.z });
				m.tris.reserve(triSize);
				for (const auto& t : nm->triangles) {
					IndoorNav::Tri out;
					for (int k = 0; k < 3; ++k) {
						out.v[k] = t.vertices[k];
						out.adj[k] = t.triangles[k];
					}
					out.flags = t.triangleFlags.underlying();
					m.tris.push_back(out);
				}
				for (const auto& e : nm->extraEdgeInfo) {
					m.edges.push_back({ static_cast<std::uint32_t>(e.type.underlying()), e.portal.otherMeshID, e.portal.triangle, e.portal.edgeIndex });
				}
				for (const auto& d : nm->doorPortals) m.doorTris.push_back(d.owningTriangleIndex);
				for (const auto& d : nm->closedDoors) m.closedTris.push_back(d.triangleIndex);
				a_obstacles += nm->obstacles.size();

				if (nm->triangles.data() != triData || nm->triangles.size() != triSize ||
					nm->vertices.data() != vertData || nm->vertices.size() != vertSize ||
					nm->extraEdgeInfo.data() != edgeData || nm->extraEdgeInfo.size() != edgeSize ||
					nm->doorPortals.data() != doorData || nm->doorPortals.size() != doorSize ||
					nm->closedDoors.data() != closedData || nm->closedDoors.size() != closedSize) {
					logger::warn("[Indoor] field navmesh {:08X}: changed during read, retrying next tick", m.formId);
					return false;
				}
				a_out.meshes.push_back(std::move(m));
			}
			return true;
		}

		// Quick NavSummary without full triangle copy, for the 60-tick obstacle re-check.
		M::NavSummary ReadNavSummaryQuick(RE::TESObjectCELL* a_cell)
		{
			M::NavSummary s;
			const auto*   arr = a_cell->GetRuntimeData().navMeshes;
			if (!arr) return s;
			for (const auto& ptr : arr->navMeshes) {
				const RE::NavMesh* nm = ptr.get();
				if (!nm) continue;
				s.tris += nm->triangles.size();
				s.verts += nm->vertices.size();
				s.doorPortals += nm->doorPortals.size();
				s.obstacles += nm->obstacles.size();
			}
			return s;
		}

		// Match fire model keywords on the mesh basename only (avoids matching e.g. Campfire mod's meshes\campfire\tent*.nif,
		// Claude R2) and reject explicitly unlit/extinguished variants.
		bool IsIndoorFireModel(std::string_view a_path)
		{
			const auto sep = a_path.find_last_of("\\/");
			const auto base = sep == std::string_view::npos ? a_path : a_path.substr(sep + 1);
			std::string lower(base);
			std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char a_c) { return static_cast<char>(std::tolower(a_c)); });
			if (lower.find("unlit") != std::string::npos || lower.find("extinguish") != std::string::npos || lower.find("_off") != std::string::npos) {
				return false;
			}
			static constexpr std::array<std::string_view, 9> kFireModels{
				"campfire", "firepit", "fireplace", "brazier", "forge", "smelter", "hearth", "fxfire", "fire0"
			};
			for (const auto part : kFireModels) {
				if (lower.find(part) != std::string::npos) return true;
			}
			return false;
		}

		// Copies active authored mist OBBs, all mist candidate enable states (including initially disabled refs for dynamic
		// Enable/Disable detection), and static interior fire/brazier POD snapshots in ONE main-thread ForEachReference pass.
		std::vector<M::MistObb> ReadMistObbs(RE::TESObjectCELL* a_cell, int a_scope,
			std::vector<std::pair<std::uint32_t, bool>>& a_outMistStates, std::vector<IndoorFire>& a_outFires)
		{
			a_outMistStates.clear();
			a_outFires.clear();
			std::vector<RE::NiPointer<RE::TESObjectREFR>> held;
			held.reserve(2048);
			a_cell->ForEachReference([&held](RE::TESObjectREFR* a_ref) {
				held.emplace_back(a_ref);
				return RE::BSContainer::ForEachResult::kContinue;
			});
			std::vector<M::MistObb> out;
			for (const auto& ptr : held) {
				RE::TESObjectREFR* ref = ptr.get();
				if (!ref) continue;
				auto* base = ref->GetBaseObject();
				if (!base) continue;
				const auto* model = base->As<RE::TESModel>();
				if (!model || !model->GetModel() || !*model->GetModel()) continue;
				const std::string_view modelPath = model->GetModel();
				const bool             active = !ref->IsDisabled() && !ref->IsDeleted();
				if (IsMistModelName(modelPath, a_scope)) {
					const std::uint32_t refId = ref->GetFormID();
					a_outMistStates.emplace_back(refId, active);
					if (!active) continue;
					const auto  oursIt = g_culledByUs.find(refId);
					const auto* node = ref->Get3D();
					const bool  oursSameNode = oursIt != g_culledByUs.end() && node && oursIt->second == reinterpret_cast<std::uintptr_t>(node);
					if (node && node->GetAppCulled() && !oursSameNode) {
						g_foreignCulled.insert(refId);
						continue;
					}
					if (node && !node->GetAppCulled()) {
						g_foreignCulled.erase(refId);   // external mod unculled it: eligible again (Codex R2 #5)
					}
					M::MistObb o;
					o.refFormId = refId;
					const auto pos = ref->GetPosition();
					const auto ang = ref->GetAngle();
					const auto bmin = ref->GetBoundMin();
					const auto bmax = ref->GetBoundMax();
					o.pos[0] = pos.x; o.pos[1] = pos.y; o.pos[2] = pos.z;
					o.rot[0] = ang.x; o.rot[1] = ang.y; o.rot[2] = ang.z;
					o.bmin[0] = bmin.x; o.bmin[1] = bmin.y; o.bmin[2] = bmin.z;
					o.bmax[0] = bmax.x; o.bmax[1] = bmax.y; o.bmax[2] = bmax.z;
					o.scale = ref->GetScale();
					out.push_back(o);
				} else if (active && IsIndoorFireModel(modelPath)) {
					const auto         size = ref->GetBoundMax() - ref->GetBoundMin();
					const float        reach = std::clamp(0.5f * std::max(size.x, size.y) * ref->GetScale() + 24.0f, 40.0f, 400.0f);
					const auto*        node = ref->Get3D();
					const RE::NiPoint3 c = node ? node->worldBound.center : ref->GetPosition();
					if (std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(ref->GetPositionZ())) {
						a_outFires.push_back(IndoorFire{ c.x, c.y, ref->GetPositionZ(), reach });
					}
				}
			}
			return out;
		}

		void SyncCulledMistMainThread(const M::BuiltGrid& a_cur, const M::MistConfig& a_cfg, bool a_verifyReload)
		{
			if (!OnMainThread()) return;
			g_main.lastReplaceableIds = a_cur.replaceableMistIds;
			if (a_cfg.mode != 1) {
				if (!g_culledByUs.empty()) RestoreCulledMistMainThread(false);
				return;
			}

			// Watchdog: if indoor fog stopped rendering while the game is not paused for >1.5s, restore vanilla mist (Claude/Codex R2 #2).
			auto* ui = RE::UI::GetSingleton();
			const bool paused = ui && ui->GameIsPaused();
			if (!g_culledByUs.empty() && !paused) {
				const std::int64_t lastMs = g_lastDrawnMs.load(std::memory_order_acquire);
				if (lastMs == 0 || SteadyNowMs() - lastMs > kRenderStaleRestoreMs) {
					logger::warn("[Indoor] mist replace: indoor fog did not render for >{} ms, restoring vanilla mist", kRenderStaleRestoreMs);
					RestoreCulledMistMainThread(false);
					return;
				}
			}

			const auto& want = a_cur.replaceableMistIds;
			int         restored = 0;

			// 1. Immediate restore: any ref we culled that is no longer replaceable on the current grid comes back right away
			//    (only if its root 3D pointer still matches the node we culled, protecting replaced 3Ds culled externally).
			for (auto it = g_culledByUs.begin(); it != g_culledByUs.end();) {
				const std::uint32_t  id = it->first;
				const std::uintptr_t tok = it->second;
				if (!std::binary_search(want.begin(), want.end(), id)) {
					if (auto* form = RE::TESForm::LookupByID(id)) {
						if (auto* ref = form->As<RE::TESObjectREFR>()) {
							if (auto* node = ref->Get3D(); node && reinterpret_cast<std::uintptr_t>(node) == tok && node->GetAppCulled()) {
								node->SetAppCulled(false);
								++restored;
							}
						}
					}
					it = g_culledByUs.erase(it);
				} else {
					++it;
				}
			}

			// 2. Late cull: hide replaceable vanilla floor mist only after this exact floorGen has actually drawn & faded in.
			const bool canCull = g_drawnReady.load(std::memory_order_acquire) &&
			                     g_drawnFloorGen.load(std::memory_order_acquire) == a_cur.floorGen;
			if (canCull) {
				for (const std::uint32_t id : want) {
					const auto oursIt = g_culledByUs.find(id);
					const bool ours = oursIt != g_culledByUs.end();
					const bool foreign = g_foreignCulled.contains(id);
					if ((ours || foreign) && !a_verifyReload) continue;
					auto* form = RE::TESForm::LookupByID(id);
					auto* ref = form ? form->As<RE::TESObjectREFR>() : nullptr;
					if (!ref || ref->IsDisabled() || ref->IsDeleted()) continue;
					auto* node = ref->Get3D();
					if (!node) continue;
					const auto nodeTok = reinterpret_cast<std::uintptr_t>(node);
					if (foreign) {
						if (node->GetAppCulled()) continue;
						g_foreignCulled.erase(id);   // external mod unculled it: reclaim so boost does not double-stack (Codex R2 #5)
					}
					if (ours) {
						if (oursIt->second == nodeTok) {
							if (!node->GetAppCulled()) node->SetAppCulled(true);
							continue;
						}
						// Root 3D was replaced (reload/stream): re-check ownership before touching new node (Codex R2 #1)
						if (node->GetAppCulled()) {
							g_culledByUs.erase(oursIt);
							g_foreignCulled.insert(id);
							continue;
						}
						node->SetAppCulled(true);
						oursIt->second = nodeTok;
						continue;
					}
					if (node->GetAppCulled()) {
						g_foreignCulled.insert(id);
						continue;
					}
					node->SetAppCulled(true);
					g_culledByUs.emplace(id, nodeTok);
				}
			}
			g_hasCulledMist.store(!g_culledByUs.empty(), std::memory_order_release);

			const int culledNow = static_cast<int>(g_culledByUs.size());
			const int eligibleNow = static_cast<int>(want.size());
			if (culledNow != g_lastLoggedCulled || eligibleNow != g_lastLoggedEligible || restored > 0) {
				logger::info("[Indoor] mist replace: culled {} / {} eligible ({} total, restored {})",
					culledNow, eligibleNow, g_main.mistObbs.size(), restored);
				g_lastLoggedCulled = culledNow;
				g_lastLoggedEligible = eligibleNow;
			}
		}

		void WorkerLoop(std::shared_ptr<WorkerState> a_state)
		{
			for (;;) {
				WorkerJob job;
				{
					std::unique_lock lock(a_state->lock);
					a_state->cv.wait(lock, [&] { return a_state->stop || a_state->pending.kind != JobKind::kNone; });
					if (a_state->stop) break;
					job = std::move(a_state->pending);
					a_state->pending = WorkerJob{};
					a_state->busy = true;
				}

				if (job.entryGen == g_entryGen.load(std::memory_order_acquire)) {
					std::shared_ptr<M::BuiltGrid> built;
					if (job.kind == JobKind::kFullBuild) {
						built = std::make_shared<M::BuiltGrid>(M::BuildFromSnapshot(job.snap, job.floorGen));
					} else if (job.kind == JobKind::kReflood && job.base) {
						built = std::make_shared<M::BuiltGrid>(M::RefloodFromGraph(*job.base, job.newStart, job.hasWater, job.waterHeight,
							job.mistObbs, job.mistCfg, job.previouslyCulledIds, job.floorGen,
							job.playerX, job.playerY, job.recenterDistance));
					} else if (job.kind == JobKind::kRecenter && job.base) {
						built = std::make_shared<M::BuiltGrid>(M::RecenterGrid(*job.base, job.playerX, job.playerY, job.hasWater, job.waterHeight,
							job.mistObbs, job.mistCfg, job.previouslyCulledIds, job.floorGen));
					}
					if (built && built->entryGen == g_entryGen.load(std::memory_order_acquire)) {
						const std::scoped_lock rlock(g_resultLock);
						if (built->entryGen == g_entryGen.load(std::memory_order_acquire)) {
							g_completedForGpu = built;
							g_latestBuilt = built;
						}
					}
				}

				{
					const std::scoped_lock lock(a_state->lock);
					a_state->busy = false;
				}
			}
		}

		void SubmitJob(WorkerJob&& a_job)
		{
			auto state = g_workerState;
			const std::scoped_lock lock(state->lock);
			if (!state->started && !state->stop) {
				state->started = true;
				std::thread(WorkerLoop, state).detach();
			}
			state->pending = std::move(a_job);
			state->cv.notify_one();
		}
	}

	std::uint64_t Invalidate()
	{
		g_drawnReady.store(false, std::memory_order_release);
		g_drawnFloorGen.store(0, std::memory_order_release);
		const auto next = g_entryGen.fetch_add(1, std::memory_order_acq_rel) + 1;
		{
			const std::scoped_lock lock(g_workerState->lock);
			g_workerState->pending = WorkerJob{};
		}
		{
			const std::scoped_lock rlock(g_resultLock);
			g_completedForGpu.reset();
			g_latestBuilt.reset();
		}
		{
			const std::scoped_lock flock(g_fireLock);
			g_indoorFires.clear();
			g_indoorFiresGen = 0;   // 0 = cleared, never collides with the new cell's published entryGen (Claude R2 #3)
		}
		return next;
	}

	std::uint64_t CurrentGen() { return g_entryGen.load(std::memory_order_acquire); }

	void NotifyRendered(std::uint64_t a_floorGen, float a_fade)
	{
		if (a_floorGen != 0) {
			g_lastDrawnMs.store(SteadyNowMs(), std::memory_order_release);
		}
		if (a_floorGen != 0 && a_fade >= 0.85f) {
			g_drawnFloorGen.store(a_floorGen, std::memory_order_release);
			g_drawnReady.store(true, std::memory_order_release);
		} else {
			g_drawnReady.store(false, std::memory_order_release);
		}
	}

	void NotifyNotRendered()
	{
		g_drawnReady.store(false, std::memory_order_release);
	}

	bool HasCulledMist()
	{
		return g_hasCulledMist.load(std::memory_order_acquire);
	}

	void RestoreCulledMistMainThread(bool a_clearForeign)
	{
		if (!OnMainThread()) return;
		int restored = 0;
		for (const auto& [id, tok] : g_culledByUs) {
			if (auto* form = RE::TESForm::LookupByID(id)) {
				if (auto* ref = form->As<RE::TESObjectREFR>()) {
					if (auto* node = ref->Get3D(); node && reinterpret_cast<std::uintptr_t>(node) == tok && node->GetAppCulled()) {
						node->SetAppCulled(false);
						++restored;
					}
				}
			}
		}
		g_culledByUs.clear();
		g_hasCulledMist.store(false, std::memory_order_release);
		if (a_clearForeign) g_foreignCulled.clear();
		if (restored > 0) {
			logger::info("[Indoor] mist replace: restored {} vanilla mist refs", restored);
		}
		g_lastLoggedCulled = -1;
		g_lastLoggedEligible = -1;
	}

	void TickMainThread(RE::TESObjectCELL* a_cell, float a_worldSize, int a_resolution, const M::MistConfig& a_mistCfg, float a_recenterDistance)
	{
		if (!a_cell || !a_cell->IsInteriorCell()) return;
		auto* player = RE::PlayerCharacter::GetSingleton();
		if (!player) return;

		const auto          gen = g_entryGen.load(std::memory_order_acquire);
		const std::uint32_t cid = a_cell->GetFormID();
		const auto          ppos = player->GetPosition();

		// Cell change invalidates regardless of submitted state (Claude review #6); settings change invalidates when active
		const bool cellChanged = g_main.entryGen == gen && g_main.cellFormId != 0 && g_main.cellFormId != cid;
		const bool cfgChanged = g_main.entryGen == gen && g_main.submitted &&
		                        (g_main.worldSize != a_worldSize || g_main.resolution != a_resolution || !(g_main.mistCfg == a_mistCfg));
		if (cellChanged || cfgChanged) {
			RestoreCulledMistMainThread(cellChanged);
			Invalidate();
			g_main = MainTrack{};
			return;
		}

		if (g_main.entryGen != gen || !g_main.submitted) {
			M::SnapshotInput snap;
			snap.entryGen = gen;
			snap.cellFormId = cid;
			snap.worldSize = a_worldSize;
			snap.resolution = a_resolution;
			snap.mistCfg = a_mistCfg;
			snap.previouslyCulledIds = CopyHysteresisIds();
			snap.playerPos = { ppos.x, ppos.y, ppos.z };
			const auto& rt = a_cell->GetRuntimeData();
			snap.hasWater = a_cell->cellFlags.all(RE::TESObjectCELL::Flag::kHasWater);
			snap.waterHeight = rt.waterHeight;
			if (!ReadNavmeshesSafe(a_cell, snap.nav, snap.obstacleCount)) {
				return;   // changedDuringRead: retry next tick
			}
			ReadRoomData(a_cell, snap.nav, snap);
			std::vector<std::pair<std::uint32_t, bool>> allMistStates;
			std::vector<IndoorFire>                     fires;
			snap.mistObbs = ReadMistObbs(a_cell, a_mistCfg.scope, allMistStates, fires);
			{
				const std::scoped_lock flock(g_fireLock);
				g_indoorFires = std::move(fires);
				g_indoorFiresGen = gen;
			}

			// Preserve obstacleChecked across the one-time 60-tick obstacle rebuild for the same cell entry (in-game fix 2026-12-01)
			const bool wasObstacleChecked = (g_main.entryGen == gen && g_main.cellFormId == cid && g_main.obstacleChecked);
			g_main = MainTrack{};
			g_main.entryGen = gen;
			g_main.cellFormId = cid;
			g_main.submitted = true;
			g_main.obstacleChecked = wasObstacleChecked;
			g_main.worldSize = a_worldSize;
			g_main.resolution = a_resolution;
			g_main.mistCfg = a_mistCfg;
			g_main.hasWater = snap.hasWater;
			g_main.waterHeight = snap.waterHeight;
			g_main.mistObbs = snap.mistObbs;
			g_main.allMistStates = std::move(allMistStates);
			g_main.switcher.Reset(ppos.z, true);

			WorkerJob job;
			job.kind = JobKind::kFullBuild;
			job.entryGen = gen;
			job.floorGen = g_nextFloorGen.fetch_add(1, std::memory_order_relaxed);
			job.snap = std::move(snap);
			SubmitJob(std::move(job));
			return;
		}

		++g_main.ticksSinceSubmit;
		++g_main.ticksSinceFloorCheck;
		++g_main.ticksSinceCullVerify;

		std::shared_ptr<const M::BuiltGrid> cur;
		{
			const std::scoped_lock rlock(g_resultLock);
			if (g_latestBuilt && g_latestBuilt->entryGen == gen) cur = g_latestBuilt;
		}
		if (!cur) return;

		const bool verifyReload = g_main.ticksSinceCullVerify >= kFloorCheckEvery;
		if (verifyReload) {
			g_main.ticksSinceCullVerify = 0;
			// Re-check all mist candidates (including initially disabled refs) for dynamic script Enable/Disable (Codex review #9)
			bool mistStateChanged = false;
			for (const auto& [id, wasActive] : g_main.allMistStates) {
				auto*      form = RE::TESForm::LookupByID(id);
				auto*      ref = form ? form->As<RE::TESObjectREFR>() : nullptr;
				const bool nowActive = ref && !ref->IsDisabled() && !ref->IsDeleted();
				if (nowActive != wasActive) {
					mistStateChanged = true;
					break;
				}
			}
			if (mistStateChanged) {
				logger::info("[Indoor] field {:08X}: vanilla mist Enable/Disable state changed, rebuilding floor mist mask", cid);
				RestoreCulledMistMainThread(false);
				g_main.submitted = false;
				return;
			}
		}
		SyncCulledMistMainThread(*cur, a_mistCfg, verifyReload);

		// 60-tick obstacle re-check (once per cell entry, only when obstacles > 0)
		if (!g_main.obstacleChecked && g_main.ticksSinceSubmit >= kObstacleRecheckTicks) {
			g_main.obstacleChecked = true;
			if (cur->navSummary.obstacles > 0) {
				const auto nowSum = ReadNavSummaryQuick(a_cell);
				if (!(nowSum == cur->navSummary)) {
					logger::info("[Indoor] field {:08X}: navmesh obstacle summary changed at 60 ticks (tris {}->{}, obstacles {}->{}), rebuilding once",
						cid, cur->navSummary.tris, nowSum.tris, cur->navSummary.obstacles, nowSum.obstacles);
					g_main.submitted = false;   // next tick re-reads and submits a fresh full build
					return;
				}
			}
		}

		// 30-tick multi-level hysteresis & recenter check (check worker availability before resetting counter)
		if (g_main.ticksSinceFloorCheck < kFloorCheckEvery) return;
		{
			const std::scoped_lock lock(g_workerState->lock);
			if (g_workerState->busy || g_workerState->pending.kind != JobKind::kNone) return;
		}
		const int elapsed = g_main.ticksSinceFloorCheck;
		g_main.ticksSinceFloorCheck = 0;

		const int newStart = g_main.switcher.Check(*cur, ppos.x, ppos.y, ppos.z, elapsed);
		if (newStart >= 0) {
			WorkerJob job;
			job.kind = JobKind::kReflood;
			job.entryGen = gen;
			job.floorGen = g_nextFloorGen.fetch_add(1, std::memory_order_relaxed);
			job.base = cur;
			job.newStart = newStart;
			job.playerX = ppos.x;
			job.playerY = ppos.y;
			job.recenterDistance = a_recenterDistance;
			job.hasWater = g_main.hasWater;
			job.waterHeight = g_main.waterHeight;
			job.mistObbs = g_main.mistObbs;
			job.mistCfg = g_main.mistCfg;
			job.previouslyCulledIds = CopyHysteresisIds();
			SubmitJob(std::move(job));
			return;
		}

		const float cx = cur->originX + 0.5f * cur->worldSize;
		const float cy = cur->originY + 0.5f * cur->worldSize;
		const float recenter = std::max(a_recenterDistance, cur->texel * 2.0f);
		if (std::fabs(ppos.x - cx) >= recenter || std::fabs(ppos.y - cy) >= recenter) {
			WorkerJob job;
			job.kind = JobKind::kRecenter;
			job.entryGen = gen;
			job.floorGen = g_nextFloorGen.fetch_add(1, std::memory_order_relaxed);
			job.base = cur;
			job.playerX = ppos.x;
			job.playerY = ppos.y;
			job.hasWater = g_main.hasWater;
			job.waterHeight = g_main.waterHeight;
			job.mistObbs = g_main.mistObbs;
			job.mistCfg = g_main.mistCfg;
			job.previouslyCulledIds = CopyHysteresisIds();
			SubmitJob(std::move(job));
		}
	}

	bool UploadIfReady(ID3D11Device* a_device, ID3D11DeviceContext* a_ctx, std::uint64_t a_expectedGen)
	{
		if (!a_device || !a_ctx) return false;
		if (a_expectedGen != g_entryGen.load(std::memory_order_acquire)) {
			g_gpuState.ready = false;
			return false;
		}

		std::shared_ptr<const M::BuiltGrid> pending;
		{
			const std::scoped_lock rlock(g_resultLock);
			if (g_completedForGpu && g_completedForGpu->entryGen == a_expectedGen) {
				pending = std::move(g_completedForGpu);
			}
		}

		if (pending) {
			if (!pending->hasValidFloor || pending->resolution <= 0) {
				g_gpuState = GridState{};
				g_gpuState.entryGen = a_expectedGen;
				g_gpuBuilt.reset();
				g_lightCache.Clear();
				g_lightMaskUploaded = false;
				return false;
			}
			const int n = pending->resolution;
			if (g_gpuRes != n || !g_floorZ.tex || !g_floorMeta.tex || !g_sideBits.tex) {
				ReleaseTex(g_lightMask);
				g_lightCache.Clear();
				g_lightMaskBuf.clear();
				g_lightMaskUploaded = false;
				const bool ok = CreateTex(a_device, n, DXGI_FORMAT_R32_FLOAT, g_floorZ) &&
				                CreateTex(a_device, n, DXGI_FORMAT_R8G8B8A8_UNORM, g_floorMeta) &&
				                CreateTex(a_device, n, DXGI_FORMAT_R8_UINT, g_sideBits);
				if (!ok) {
					ReleaseTex(g_floorZ);
					ReleaseTex(g_floorMeta);
					ReleaseTex(g_sideBits);
					g_gpuRes = 0;
					g_gpuState.ready = false;
					g_gpuBuilt.reset();
					logger::warn("[Indoor] field GPU texture creation failed at resolution {}", n);
					return false;
				}
				g_gpuRes = n;
			}
			a_ctx->UpdateSubresource(g_floorZ.tex, 0, nullptr, pending->floorZ.data(), static_cast<UINT>(n * sizeof(float)), 0);
			a_ctx->UpdateSubresource(g_floorMeta.tex, 0, nullptr, pending->floorMeta.data(), static_cast<UINT>(n * sizeof(std::uint32_t)), 0);
			a_ctx->UpdateSubresource(g_sideBits.tex, 0, nullptr, pending->sideBits.data(), static_cast<UINT>(n * sizeof(std::uint8_t)), 0);

			const bool  firstForGen = !g_gpuState.ready || g_gpuState.entryGen != a_expectedGen || g_gpuState.resolution != n ||
			                          g_gpuState.texel != pending->texel;
			const float prevGpuOriginX = g_gpuState.originX;
			const float prevGpuOriginY = g_gpuState.originY;

			g_gpuBuilt = pending;
			g_lightMaskUploaded = false;   // force fresh mask upload for the new floor grid (Claude review #2)
			g_gpuState.ready = true;
			g_gpuState.entryGen = pending->entryGen;
			g_gpuState.floorGen = pending->floorGen;
			g_gpuState.cellFormId = pending->cellFormId;
			g_gpuState.resolution = n;
			g_gpuState.originX = pending->originX;
			g_gpuState.originY = pending->originY;
			g_gpuState.texel = pending->texel;
			g_gpuState.worldSize = pending->worldSize;
			g_gpuState.minZ = pending->minZ;
			g_gpuState.maxZ = pending->maxZ;

			g_pendingUploaded = true;
			if (firstForGen || !pending->partialUpdate) {
				g_pendingRebuilt = true;
				g_pendingShiftDx = 0;
				g_pendingShiftDy = 0;
			} else {
				// Compute shift directly from the last origin actually uploaded to GPU so skipped intermediate CPU
				// recenters never lose texel offset (GPT review #1)
				const int dx = static_cast<int>(std::lround((pending->originX - prevGpuOriginX) / pending->texel));
				const int dy = static_cast<int>(std::lround((pending->originY - prevGpuOriginY) / pending->texel));
				if (std::abs(dx) >= n || std::abs(dy) >= n) {
					g_pendingRebuilt = true;
					g_pendingShiftDx = 0;
					g_pendingShiftDy = 0;
				} else {
					g_pendingShiftDx += dx;
					g_pendingShiftDy += dy;
				}
			}
		}

		return g_gpuState.ready && g_gpuState.entryGen == a_expectedGen;
	}

	GridState PeekState()
	{
		GridState s = g_gpuState;
		s.rebuilt = g_pendingRebuilt;
		s.uploaded = g_pendingUploaded;
		s.shiftDx = g_pendingShiftDx;
		s.shiftDy = g_pendingShiftDy;
		return s;
	}

	void AcknowledgeState()
	{
		g_pendingRebuilt = false;
		g_pendingUploaded = false;
		g_pendingShiftDx = 0;
		g_pendingShiftDy = 0;
	}

	GridState ConsumeState()
	{
		GridState s = PeekState();
		AcknowledgeState();
		return s;
	}

	bool Ready(std::uint64_t a_expectedGen)
	{
		return g_gpuState.ready && g_gpuState.entryGen == a_expectedGen && a_expectedGen == g_entryGen.load(std::memory_order_acquire);
	}

	ID3D11ShaderResourceView* FloorZSrv() { return g_floorZ.srv; }
	ID3D11ShaderResourceView* FloorMetaSrv() { return g_floorMeta.srv; }
	ID3D11ShaderResourceView* SideBitsSrv() { return g_sideBits.srv; }
	ID3D11ShaderResourceView* LightMaskSrv() { return g_lightMask.srv; }

	bool GroundAtNear(float a_wx, float a_wy, int a_maxRadiusTexels, float& a_outZ, int& a_outAx, int& a_outAy, float a_refZ)
	{
		if (!g_gpuBuilt || !g_gpuState.ready) return false;
		if (!std::isfinite(a_refZ)) {
			return M::FindLightAnchorTexel(*g_gpuBuilt, a_wx, a_wy, a_maxRadiusTexels, a_outZ, a_outAx, a_outAy);
		}
		const auto& g = *g_gpuBuilt;
		const int   n = g.resolution;
		if (n <= 0 || !(g.texel > 0.0f) || g.floorZ.size() < static_cast<std::size_t>(n) * static_cast<std::size_t>(n)) {
			return false;
		}
		const int cx = static_cast<int>(std::floor((a_wx - g.originX) / g.texel));
		const int cy = static_cast<int>(std::floor((a_wy - g.originY) / g.texel));
		auto isValid = [&](int x, int y, float& outZ) {
			if (x < 0 || y < 0 || x >= n || y >= n) return false;
			const float z = g.floorZ[static_cast<std::size_t>(y) * static_cast<std::size_t>(n) + static_cast<std::size_t>(x)];
			if (!(z > -1.0e29f)) return false;
			outZ = z;
			return true;
		};
		float rawZ = 0.0f;
		if (isValid(cx, cy, rawZ)) {
			a_outZ = rawZ;
			a_outAx = cx;
			a_outAy = cy;
			return true;
		}
		// Off-navmesh source (e.g. wall brazier/hearth): choose a nearby valid floor texel preferring height match
		// within 128u so it does not snap across a wall onto another floor height (Claude R2 B1).
		const int r = std::clamp(a_maxRadiusTexels, 0, 4);
		float     bestScore = 1.0e30f;
		bool      found = false;
		for (int dy = -r; dy <= r; ++dy) {
			for (int dx = -r; dx <= r; ++dx) {
				if (dx == 0 && dy == 0) continue;
				const int tx = cx + dx, ty = cy + dy;
				float     fz = 0.0f;
				if (!isValid(tx, ty, fz)) continue;
				const float dz = std::fabs(fz - a_refZ);
				if (dz > 128.0f) continue;
				const float distXY = std::hypot(static_cast<float>(dx), static_cast<float>(dy)) * g.texel;
				const float score = dz * 1.5f + distXY;
				if (score < bestScore) {
					bestScore = score;
					a_outZ = fz;
					a_outAx = tx;
					a_outAy = ty;
					found = true;
				}
			}
		}
		return found;
	}

	int LookupLightRooms(const RE::TESObjectCELL* a_cell, const RE::BSLight* a_bs, std::array<int, 4>& a_outRooms)
	{
		a_outRooms = { -1, -1, -1, -1 };
		if (!a_cell || !a_bs) return 0;
		const auto* loaded = a_cell->GetRuntimeData().loadedData;
		const auto* graph = loaded ? loaded->portalGraph.get() : nullptr;
		if (!graph || a_bs->portalGraph != graph) return 0;
		int count = 0;
		for (const auto* room : a_bs->rooms) {
			if (count >= M::LightQuery::kMaxRooms) break;
			const int idx = FindRoomIndex(graph, room);
			if (idx >= 0) a_outRooms[static_cast<std::size_t>(count++)] = idx;
		}
		return count;
	}

	bool UpdateLightMask(ID3D11Device* a_device, ID3D11DeviceContext* a_ctx, const std::vector<IndoorFieldMath::LightQuery>& a_lights, float a_reach)
	{
		if (!a_device || !a_ctx || !g_gpuBuilt || !g_gpuState.ready || g_gpuRes <= 0) return false;
		const int n = g_gpuRes;
		bool      createdNow = false;
		if (!g_lightMask.tex) {
			if (!CreateTex(a_device, n, DXGI_FORMAT_R16_UINT, g_lightMask)) {
				ReleaseTex(g_lightMask);
				g_lightMaskUploaded = false;
				return false;
			}
			createdNow = true;
			g_lightMaskUploaded = false;
		}
		const bool changed = g_lightCache.Update(*g_gpuBuilt, a_lights, a_reach, g_lightMaskBuf);
		if (g_lightMaskBuf.size() != static_cast<std::size_t>(n) * static_cast<std::size_t>(n)) {
			return false;
		}
		if (changed || createdNow || !g_lightMaskUploaded) {
			a_ctx->UpdateSubresource(g_lightMask.tex, 0, nullptr, g_lightMaskBuf.data(), static_cast<UINT>(n * sizeof(std::uint16_t)), 0);
			g_lightMaskUploaded = true;
		}
		return g_lightMask.srv != nullptr && g_lightMaskUploaded;
	}

	LightMaskStats GetLightMaskStats()
	{
		return LightMaskStats{ g_lightCache.cacheHits, g_lightCache.cacheMisses, g_lightCache.repacks, g_lightCache.entries.size() };
	}

	void CopyIndoorFires(std::vector<IndoorFire>& a_out, std::uint64_t& a_outEntryGen)
	{
		const std::scoped_lock flock(g_fireLock);
		a_out = g_indoorFires;
		a_outEntryGen = g_indoorFiresGen;
	}

	void Release()
	{
		Invalidate();
		{
			const std::scoped_lock lock(g_workerState->lock);
			g_workerState->stop = true;
			g_workerState->cv.notify_all();
		}
		g_workerState = std::make_shared<WorkerState>();
		ReleaseTex(g_floorZ);
		ReleaseTex(g_floorMeta);
		ReleaseTex(g_sideBits);
		ReleaseTex(g_lightMask);
		g_gpuBuilt.reset();
		g_lightCache.Clear();
		g_lightMaskBuf.clear();
		g_lightMaskUploaded = false;
		g_gpuRes = 0;
		g_gpuState = GridState{};
		g_pendingRebuilt = false;
		g_pendingUploaded = false;
		g_pendingShiftDx = g_pendingShiftDy = 0;
	}
}
