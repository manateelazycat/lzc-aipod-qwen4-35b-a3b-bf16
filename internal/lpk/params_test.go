package lpk

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"qwen4-bf16-deployer/internal/config"
)

func TestParameterContractEnforcement(t *testing.T) {
	srv := newTestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, []any{})
	}))

	for _, query := range []string{
		"/api/v1/deployments/requirements?serialNumber=sn-1",
		"/api/v1/deployments/requirements?serialNumber=sn-1&contextLength=3145728&modelProvider=modelscope",
		"/api/v1/deployments/requirements?serialNumber=sn-1&contextLength=131072&modelProvider=modelscope",
		"/api/v1/deployments/requirements?serialNumber=sn-1&contextLength=32768&modelProvider=huggingface&concurrency=2",
	} {
		req := httptest.NewRequest(http.MethodGet, query, nil)
		req.Header.Set("X-HC-User-ID", "u1")
		rec := httptest.NewRecorder()
		srv.Handler().ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("expected 200 for %s, got %d (%s)", query, rec.Code, rec.Body.String())
		}
	}

	for _, query := range []string{
		"/api/v1/deployments/requirements?serialNumber=sn-1&contextLength=8192",
		"/api/v1/deployments/requirements?serialNumber=sn-1&contextLength=131073",
		"/api/v1/deployments/requirements?serialNumber=sn-1&contextLength=262144&maxModelLen=131072",
		"/api/v1/deployments/requirements?serialNumber=sn-1&modelProvider=cdn",
		"/api/v1/deployments/requirements?serialNumber=sn-1&concurrency=0",
		"/api/v1/deployments/requirements?serialNumber=sn-1&concurrency=17",
		"/api/v1/deployments/requirements?serialNumber=sn-1&unknownParam=1",
	} {
		req := httptest.NewRequest(http.MethodGet, query, nil)
		req.Header.Set("X-HC-User-ID", "u1")
		rec := httptest.NewRecorder()
		srv.Handler().ServeHTTP(rec, req)
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("expected 400 for %s, got %d (%s)", query, rec.Code, rec.Body.String())
		}
	}

	badPayloads := []string{
		`{"serialNumbers":["sn-1","sn-2"],"contextLength":131072,"parameters":{"contextLength":65536}}`,
		`{"serialNumbers":["sn-1","sn-2"],"parameters":{"unknownKey":"abc"}}`,
		`{"serialNumbers":["sn-1","sn-2"],"concurrency":17}`,
		`{"serialNumbers":["sn-1"],"concurrency":4}`,
		`{"serialNumbers":["sn-1","sn-2"],"parameters":{"contextLength":131072.5}}`,
		`{"serialNumbers":["sn-1","sn-2"],"parameters":{"contextLength":4195328}}`,
		`{"serialNumbers":["sn-1","sn-2"],"parameters":{"modelProvider":"registry"}}`,
		`{"serialNumbers":["sn-1","sn-2"],"mode":"turbo"}`,
	}
	for _, body := range badPayloads {
		req := httptest.NewRequest(http.MethodPost, "/api/v1/deployments", bytes.NewBufferString(body))
		req.Header.Set("X-HC-User-ID", "u1")
		rec := httptest.NewRecorder()
		srv.Handler().ServeHTTP(rec, req)
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("expected 400 for payload %s, got %d (%s)", body, rec.Code, rec.Body.String())
		}
	}

	okCtx := config.MaxContextLength
	okConc := 8
	s, err := NormalizeDeployRequest(deployRequest{
		Mode:          string(config.ModeFixed),
		ContextLength: &okCtx,
		Concurrency:   &okConc,
		ModelProvider: "huggingface",
		Parameters: map[string]any{
			"contextLength": okCtx,
			"concurrency":   okConc,
			"modelProvider": "huggingface",
		},
	})
	if err != nil || s.ContextLength != config.MaxContextLength || s.ModelProvider != "huggingface" || s.Concurrency != okConc || s.ModelVariant != config.DefaultModelVariant {
		t.Fatalf("unexpected normalized settings: %+v, err=%v", s, err)
	}

	// Variant parameter contract tests
	for _, query := range []string{
		"/api/v1/deployments/requirements?serialNumber=sn-1&modelVariant=bf16",
		"/api/v1/deployments/requirements?serialNumber=sn-1&modelVariant=BF16&maxNumSeqs=8",
		"/api/v1/deployments/requirements?serialNumber=sn-1&modelVariant=NVFP4-UNCENSORED&contextLength=3145728&concurrency=16&maxNumSeqs=16",
		"/api/v1/deployments/requirements?serialNumber=sn-1&modelVariant=NVFP4-UNCENSORED&contextLength=4194304&concurrency=16&maxNumSeqs=16",
	} {
		req := httptest.NewRequest(http.MethodGet, query, nil)
		req.Header.Set("X-HC-User-ID", "u1")
		rec := httptest.NewRecorder()
		srv.Handler().ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("expected 200 for %s, got %d (%s)", query, rec.Code, rec.Body.String())
		}
	}

	for _, query := range []string{
		"/api/v1/deployments/requirements?serialNumber=sn-1&modelVariant=unknown",
		"/api/v1/deployments/requirements?serialNumber=sn-1&modelVariant=int4",
		"/api/v1/deployments/requirements?serialNumber=sn-1&concurrency=4&maxNumSeqs=8",
	} {
		req := httptest.NewRequest(http.MethodGet, query, nil)
		req.Header.Set("X-HC-User-ID", "u1")
		rec := httptest.NewRecorder()
		srv.Handler().ServeHTTP(rec, req)
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("expected 400 for %s, got %d (%s)", query, rec.Code, rec.Body.String())
		}
	}

	for _, body := range []string{
		`{"serialNumbers":["sn-1","sn-2"],"modelVariant":"bf16","parameters":{"modelVariant":"nvfp4-uncensored"}}`,
		`{"serialNumbers":["sn-1","sn-2"],"mode":"bf16","parameters":{"modelVariant":"nvfp4-uncensored"}}`,
		`{"serialNumbers":["sn-1","sn-2"],"parameters":{"modelVariant":"bad-variant"}}`,
		`{"serialNumbers":["sn-1","sn-2"],"parameters":{"modelVariant":123}}`,
	} {
		req := httptest.NewRequest(http.MethodPost, "/api/v1/deployments", bytes.NewBufferString(body))
		req.Header.Set("X-HC-User-ID", "u1")
		rec := httptest.NewRecorder()
		srv.Handler().ServeHTTP(rec, req)
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("expected 400 for variant conflict payload %s, got %d (%s)", body, rec.Code, rec.Body.String())
		}
	}

	sBFC, err := NormalizeDeployRequest(deployRequest{
		Mode:       config.VariantBF16Uncensored,
		Parameters: map[string]any{"modelVariant": " BF16-UNCENSORED "},
	})
	if err != nil || sBFC.ModelVariant != config.VariantBF16Uncensored {
		t.Fatalf("expected modelVariant=%q, got %+v err=%v", config.VariantBF16Uncensored, sBFC, err)
	}
	clonedBFUC := cloneRecord(&DeploymentRecord{Mode: string(config.ModeFixed), ModelVariant: config.VariantBF16Uncensored})
	if clonedBFUC.Mode != config.VariantBF16Uncensored {
		t.Fatalf("expected cloned bf16-uncensored mode=%q, got %q", config.VariantBF16Uncensored, clonedBFUC.Mode)
	}
	sNV, err := NormalizeDeployRequest(deployRequest{
		Mode:       string(config.ModeFixed),
		Parameters: map[string]any{"modelVariant": " NVFP4-UNCENSORED "},
	})
	if err != nil || sNV.ModelVariant != config.VariantNVFP4Uncensored {
		t.Fatalf("expected modelVariant=%q, got %+v err=%v", config.VariantNVFP4Uncensored, sNV, err)
	}
	sModeInferred, err := NormalizeDeployRequest(deployRequest{Mode: config.VariantNVFP4Uncensored})
	if err != nil || sModeInferred.ModelVariant != config.VariantNVFP4Uncensored {
		t.Fatalf("expected mode-inferred modelVariant=%q, got %+v err=%v", config.VariantNVFP4Uncensored, sModeInferred, err)
	}
	cloned := cloneRecord(&DeploymentRecord{Mode: string(config.ModeFixed), ModelVariant: config.VariantNVFP4Uncensored})
	if cloned.Mode != config.VariantNVFP4Uncensored {
		t.Fatalf("expected cloned nvfp4-uncensored mode=%q, got %q", config.VariantNVFP4Uncensored, cloned.Mode)
	}
	legacyCloned := cloneRecord(&DeploymentRecord{Mode: string(config.ModeFixed), Parameters: map[string]any{"contextLength": 131072}})
	if legacyCloned.ModelVariant != config.VariantBF16 || legacyCloned.Mode != string(config.ModeFixed) || legacyCloned.Parameters["modelVariant"] != config.VariantBF16 {
		t.Fatalf("expected legacy bf16 record preserved, got variant=%q mode=%q params=%+v", legacyCloned.ModelVariant, legacyCloned.Mode, legacyCloned.Parameters)
	}

	// Verify /api/v1/deployments/requirements reports variant-specific memory budgets and AI Pod UI contract fields
	var reportedMemTotal int64 = 122 << 30
	var reportedMemAvail int64 = 118 << 30
	reqSrv := newTestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/model-host/v1/devices":
			writeJSON(w, http.StatusOK, []HostDevice{{
				SerialNumber: "thor-1", Name: "Thor 1", Model: "NVIDIA Jetson AGX Thor", L4TVersion: "39.2.0", IP: "192.168.1.141", Online: true,
			}})
		case "/model-host/v1/devices/thor-1/resources":
			writeJSON(w, http.StatusOK, HostDeviceResources{
				MemoryTotalBytes: reportedMemTotal, MemoryAvailableBytes: reportedMemAvail,
				VRAMTotalBytes: reportedMemTotal, VRAMAvailableBytes: reportedMemAvail,
				DiskAvailableBytes: 400 << 30, DiskAvailableKnown: true,
			})
		case "/model-host/v1/devices/thor-1/process/status":
			writeJSON(w, http.StatusOK, HostProcessStatus{Services: map[string]HostServiceStatus{}})
		case "/model-host/v1/devices/thor-1/images/status":
			writeJSON(w, http.StatusOK, ImageStatusResponse{Ready: true})
		case "/model-host/v1/devices/thor-1/artifacts/status":
			writeJSON(w, http.StatusOK, ArtifactStatus{Ready: true})
		default:
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "unhandled " + r.URL.Path})
		}
	}))
	queryReq := func(extraQuery string) map[string]any {
		req := httptest.NewRequest(http.MethodGet, "/api/v1/deployments/requirements?serialNumber=thor-1&contextLength=3145728&"+extraQuery, nil)
		req.Header.Set("X-HC-User-ID", "u1")
		rec := httptest.NewRecorder()
		reqSrv.Handler().ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("requirements(%s) returned %d: %s", extraQuery, rec.Code, rec.Body.String())
		}
		var out map[string]any
		if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
			t.Fatalf("decode requirements(%s): %v", extraQuery, err)
		}
		return out
	}
	bf16Req := queryReq("modelVariant=" + config.VariantBF16 + "&concurrency=8")
	bf16UCReq := queryReq("modelVariant=" + config.VariantBF16Uncensored + "&concurrency=8")
	nvfp4Req := queryReq("modelVariant=" + config.VariantNVFP4Uncensored + "&concurrency=16")
	if bf16Req["modelVariant"] != config.VariantBF16 || bf16UCReq["modelVariant"] != config.VariantBF16Uncensored || nvfp4Req["modelVariant"] != config.VariantNVFP4Uncensored {
		t.Fatalf("unexpected modelVariant echo: bf16=%v bf16uc=%v nvfp4=%v", bf16Req["modelVariant"], bf16UCReq["modelVariant"], nvfp4Req["modelVariant"])
	}
	if bf16UCReq["requiredMemoryBytes"].(float64) != bf16Req["requiredMemoryBytes"].(float64) {
		t.Fatalf("expected bf16-uncensored requiredMemoryBytes (%v) == bf16 (%v)", bf16UCReq["requiredMemoryBytes"], bf16Req["requiredMemoryBytes"])
	}
	if nvfp4Req["requiredMemoryBytes"].(float64) >= bf16Req["requiredMemoryBytes"].(float64) {
		t.Fatalf("expected nvfp4 requiredMemoryBytes (%v) < bf16 (%v)", nvfp4Req["requiredMemoryBytes"], bf16Req["requiredMemoryBytes"])
	}
	if bf16Req["concurrency"].(float64) != 8 || nvfp4Req["concurrency"].(float64) != 16 {
		t.Fatalf("expected concurrency echoed in requirements: bf16=%v nvfp4=%v", bf16Req["concurrency"], nvfp4Req["concurrency"])
	}
	if nvfp4Req["availableMemoryBytes"].(float64) != float64(118<<30) || nvfp4Req["physicalCapacityInsufficient"].(bool) {
		t.Fatalf("unexpected UI memory contract fields on 122GiB Thor: %+v", nvfp4Req)
	}
	resMap, ok := nvfp4Req["resources"].(map[string]any)
	if !ok || resMap["memoryTotalBytes"].(float64) != float64(122<<30) || resMap["memoryAvailableBytes"].(float64) != float64(118<<30) {
		t.Fatalf("expected nested resources block for AI Pod UI memory estimator, got %+v", nvfp4Req["resources"])
	}

	// Verify 64 GiB undersized device sets physicalCapacityInsufficient=true even when autoStart=false
	reportedMemTotal = 64 << 30
	reportedMemAvail = 60 << 30
	smallReq := queryReq("modelVariant=" + config.VariantNVFP4Uncensored + "&autoStart=false")
	if !smallReq["physicalCapacityInsufficient"].(bool) || !smallReq["insufficientMemory"].(bool) {
		t.Fatalf("expected physicalCapacityInsufficient=true and insufficientMemory=true on 64GiB with autoStart=false, got %+v", smallReq)
	}
}
