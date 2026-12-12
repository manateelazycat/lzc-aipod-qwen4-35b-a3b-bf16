package lpk

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"qwen4-bf16-deployer/internal/config"
)

func TestDeploymentDiskUsageEnrichmentAndFallbacks(t *testing.T) {
	mode := "fallback"
	mockHost := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		parts := strings.Split(strings.Trim(r.URL.Path, "/"), "/")
		switch {
		case r.Method == http.MethodGet && len(parts) == 6 && parts[2] == "devices" && parts[4] == "services" && parts[5] == "resources":
			serial := parts[3]
			svcID := ""
			// path is /model-host/v1/devices/:serial/services/:serviceId/resources (7 parts!)
			_ = serial
			_ = svcID
			http.NotFound(w, r)
		case r.Method == http.MethodGet && len(parts) == 7 && parts[2] == "devices" && parts[4] == "services" && parts[6] == "resources":
			serial := parts[3]
			svcID := parts[5]
			switch mode {
			case "fallback":
				http.Error(w, "service directory not found", http.StatusBadRequest)
			case "legacy":
				if serial == "thor-1" && svcID == config.DefaultServiceName {
					writeJSON(w, http.StatusOK, HostServiceResourceUsage{
						DiskUsageBytes:   12 << 30,
						ReclaimableBytes: 12 << 30,
						Estimated:        true,
					})
					return
				}
				if serial == "thor-2" && svcID == config.WorkerServiceName {
					writeJSON(w, http.StatusOK, HostServiceResourceUsage{
						DiskUsageBytes:   15 << 30,
						ReclaimableBytes: 15 << 30,
						Estimated:        true,
					})
					return
				}
				http.Error(w, "unexpected rank serviceId "+svcID+" on "+serial, http.StatusBadRequest)
			case "modern":
				if serial == "thor-1" && svcID == config.DefaultServiceName {
					writeJSON(w, http.StatusOK, HostServiceResourceUsage{
						DiskUsageBytes:     140 << 30,
						ReclaimableBytes:   35 << 30,
						MountBytes:         105 << 30,
						IncludesBindMounts: true,
						Estimated:          true,
					})
					return
				}
				if serial == "thor-2" && svcID == config.WorkerServiceName {
					writeJSON(w, http.StatusOK, HostServiceResourceUsage{
						DiskUsageBytes:     148 << 30,
						ReclaimableBytes:   38 << 30,
						MountBytes:         110 << 30,
						IncludesBindMounts: true,
						Estimated:          true,
					})
					return
				}
				http.Error(w, "unexpected rank serviceId "+svcID+" on "+serial, http.StatusBadRequest)
			}
		case r.Method == http.MethodGet && len(parts) == 6 && parts[2] == "devices" && parts[4] == "process" && parts[5] == "status":
			serial := parts[3]
			if serial == "thor-1" {
				writeJSON(w, http.StatusOK, HostProcessStatus{Services: map[string]HostServiceStatus{
					config.DefaultServiceName: {MemoryUsage: 4 << 30},
				}})
				return
			}
			writeJSON(w, http.StatusOK, HostProcessStatus{Services: map[string]HostServiceStatus{
				config.WorkerServiceName: {MemoryUsage: 6 << 30},
			}})
		case r.Method == http.MethodGet && len(parts) == 5 && parts[2] == "devices" && parts[4] == "resources":
			serial := parts[3]
			if serial == "thor-1" {
				writeJSON(w, http.StatusOK, HostDeviceResources{MemoryUsedBytes: 90 << 30})
				return
			}
			writeJSON(w, http.StatusOK, HostDeviceResources{MemoryUsedBytes: 96 << 30})
		default:
			http.NotFound(w, r)
		}
	}))
	defer mockHost.Close()

	srv, err := NewServer(mockHost.URL, t.TempDir())
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}

	bf16Disk, bf16Reclaim, bf16Model := srv.estimatedNodeDiskUsage(config.TargetThor, config.VariantBF16)
	nvfp4Disk, nvfp4Reclaim, _ := srv.estimatedNodeDiskUsage(config.TargetThor, config.VariantNVFP4Uncensored)
	if bf16Disk <= bf16Model || nvfp4Disk <= 0 || bf16Disk <= nvfp4Disk {
		t.Fatalf("unexpected estimated disk sizes: bf16=(%d,%d,%d) nvfp4=(%d,%d)", bf16Disk, bf16Reclaim, bf16Model, nvfp4Disk, nvfp4Reclaim)
	}

	srv.mu.Lock()
	srv.records["rec-bf16"] = &DeploymentRecord{
		ID:             "rec-bf16",
		UserID:         "u1",
		SerialNumber:   "thor-1",
		SerialNumbers:  []string{"thor-1", "thor-2"},
		RuntimeProfile: config.TargetThor,
		ModelVariant:   config.VariantBF16,
		Status:         "succeeded",
	}
	srv.records["rec-nvfp4-stopped"] = &DeploymentRecord{
		ID:             "rec-nvfp4-stopped",
		UserID:         "u1",
		SerialNumber:   "thor-1",
		SerialNumbers:  []string{"thor-1", "thor-2"},
		RuntimeProfile: config.TargetThor,
		ModelVariant:   config.VariantNVFP4Uncensored,
		Status:         "stopped",
	}
	srv.mu.Unlock()

	getList := func() map[string]DeploymentRecord {
		rec := doAPI(t, srv, http.MethodGet, "/api/v1/deployments", "u1", "")
		if rec.Code != http.StatusOK {
			t.Fatalf("GET /deployments failed: %d %s", rec.Code, rec.Body.String())
		}
		var list []DeploymentRecord
		if err := json.Unmarshal(rec.Body.Bytes(), &list); err != nil {
			t.Fatalf("decode list: %v", err)
		}
		out := make(map[string]DeploymentRecord, len(list))
		for _, item := range list {
			out[item.ID] = item
		}
		return out
	}

	// 1. Host /resources unavailable: must never stay 0 B; falls back to variant manifest sizes.
	mode = "fallback"
	got := getList()
	if got["rec-bf16"].DiskUsageBytes != bf16Disk || got["rec-bf16"].ReclaimableBytes != bf16Reclaim || !got["rec-bf16"].DiskUsageEstimated {
		t.Fatalf("fallback bf16 = %+v, want disk=%d reclaim=%d", got["rec-bf16"], bf16Disk, bf16Reclaim)
	}
	if got["rec-nvfp4-stopped"].DiskUsageBytes != nvfp4Disk || got["rec-nvfp4-stopped"].ReclaimableBytes != nvfp4Reclaim {
		t.Fatalf("fallback nvfp4 = %+v, want disk=%d reclaim=%d", got["rec-nvfp4-stopped"], nvfp4Disk, nvfp4Reclaim)
	}
	if got["rec-bf16"].MemoryUsageBytes != 96<<30 || got["rec-nvfp4-stopped"].MemoryUsageBytes != 0 {
		t.Fatalf("unexpected memory usage: bf16=%d stopped=%d", got["rec-bf16"].MemoryUsageBytes, got["rec-nvfp4-stopped"].MemoryUsageBytes)
	}

	// 2. Legacy agent (IncludesBindMounts=false): adds single-node modelBytes once and takes single-node max across TP=2.
	mode = "legacy"
	itemResp := doAPI(t, srv, http.MethodGet, "/api/v1/deployments/rec-bf16", "u1", "")
	if itemResp.Code != http.StatusOK {
		t.Fatalf("GET /deployments/{id} failed: %d %s", itemResp.Code, itemResp.Body.String())
	}
	var item DeploymentRecord
	if err := json.Unmarshal(itemResp.Body.Bytes(), &item); err != nil {
		t.Fatalf("decode item: %v", err)
	}
	wantLegacyDisk := (15 << 30) + bf16Model
	wantLegacyReclaim := int64(15 << 30)
	if item.DiskUsageBytes != wantLegacyDisk || item.ReclaimableBytes != wantLegacyReclaim || !item.DiskUsageEstimated {
		t.Fatalf("legacy item = %+v, want disk=%d reclaim=%d estimated=true", item, wantLegacyDisk, wantLegacyReclaim)
	}

	// 3. Modern agent (IncludesBindMounts=true): uses reported disk directly without double-counting modelBytes, taking single-node max.
	mode = "modern"
	got = getList()
	if got["rec-bf16"].DiskUsageBytes != 148<<30 || got["rec-bf16"].ReclaimableBytes != 38<<30 {
		t.Fatalf("modern bf16 = %+v, want disk=%d reclaim=%d", got["rec-bf16"], int64(148<<30), int64(38<<30))
	}
}
