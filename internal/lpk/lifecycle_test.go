package lpk

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"qwen4-bf16-deployer/internal/config"
)

func setupLifecycleTestFixtures(t *testing.T) (driveBase string, modelContent []byte, imgID string) {
	t.Helper()
	driveBase = t.TempDir()
	t.Setenv("QWEN4_BF16_NETWORK_DRIVE_BASE", driveBase)

	modelContent = []byte("fake-qwen36-nvfp4-weights")
	modelSum := sha256Hex(modelContent)
	rev := strings.Repeat("a", 40)
	rtRev := strings.Repeat("b", 40)
	rtSha := strings.Repeat("c", 64)
	imgID = "sha256:" + strings.Repeat("d", 64)

	modelsManifest := fmt.Sprintf(`{
  "schema": "model-host.runtime-model-manifest.v1",
  "status": "locked",
  "modelId": "qwen3.6-35b-a3b-nvfp4",
  "models": [
    {
      "id": "thor-nvfp4",
      "targets": ["thor"],
      "role": "model",
      "destination": "model",
      "mountTarget": "/model",
      "name": "Qwen 3.6 35B A3B NVFP4",
      "sources": {
        "huggingface": {"repository": "nvidia/Qwen3.6-35B-A3B-NVFP4", "revision": %q},
        "modelscope": {"repository": "manateelazycat/Qwen3.6-35B-A3B-NVFP4", "revision": %q}
      },
      "files": [
        {"path": "model.safetensors", "size": %d, "sha256": %q}
      ],
      "estimatedBytes": 113675729470
    }
  ]
}`, rev, rev, len(modelContent), modelSum)

	runtimesManifest := fmt.Sprintf(`{
  "schema": "model-host.runtime-images.v1",
  "status": "locked",
  "targets": {
    "thor": {
      "target": "thor",
      "displayName": "AGX Thor",
      "image": "local/qwen4-35b-a3b-bf16-thor:0.1.0",
      "imageId": %q,
      "configImageId": %q,
      "runtimeImageSha256": %q,
      "name": "qwen4-35b-a3b-bf16-thor-0.1.0.tar.gz",
      "size": 1024,
      "unpackedSize": 4096,
      "sha256": %q,
      "launchProfile": {
        "engine": "vllm",
        "quantization": "modelopt",
        "kvCacheDtype": "auto",
        "maxNumSeqs": 8,
        "maxNumBatchedTokens": 8192,
        "enablePrefixCaching": true,
        "limitMmPerPrompt": "{\"image\": 4, \"video\": 0}"
      },
      "sources": {
        "huggingface": {"repository": "manateelazycat/Qwen3.6-35B-A3B-NVFP4-Runtime", "revision": %q, "path": "thor/qwen36-thor.tar.gz"},
        "modelscope": {"repository": "manateelazycat/Qwen3.6-35B-A3B-NVFP4-Runtime", "revision": %q, "path": "thor/qwen36-thor.tar.gz"}
      }
    }
  }
}`, imgID, imgID, rtSha, rtSha, rtRev, rtRev)

	tmpManifestDir := t.TempDir()
	modelsPath := filepath.Join(tmpManifestDir, "models.json")
	runtimesPath := filepath.Join(tmpManifestDir, "runtimes.json")
	_ = os.WriteFile(modelsPath, []byte(modelsManifest), 0o600)
	_ = os.WriteFile(runtimesPath, []byte(runtimesManifest), 0o600)
	t.Setenv("QWEN4_BF16_MODELS_MANIFEST", modelsPath)
	t.Setenv("QWEN4_BF16_RUNTIMES_MANIFEST", runtimesPath)
	return driveBase, modelContent, imgID
}

func TestDeferredStopAndPersistentDataLifecycle(t *testing.T) {
	driveBase, modelContent, imgID := setupLifecycleTestFixtures(t)

	var (
		mu              sync.Mutex
		events          []string
		ownedServices   = map[string]bool{}
		oldServiceAlive = map[string]bool{"thor-1": true, "thor-2": false}
		imageLoaded     = map[string]bool{}
		modelUploaded   = map[string]bool{}
		serviceDeployed = map[string]bool{}
		serviceDeleted  = map[string]bool{}
	)

	mockHost := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		uid := strings.TrimSpace(r.Header.Get("X-HC-User-ID"))
		parts := strings.Split(strings.Trim(r.URL.Path, "/"), "/")
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/capabilities":
			writeJSON(w, http.StatusOK, HostCapabilities{
				ProtocolVersion:    "1.0",
				ArtifactDownloader: "aria2",
				Capabilities: map[string]bool{
					"artifactDownload":     true,
					"selectiveProcessStop": true,
					"cacheRestore":         true,
				},
			})
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/devices":
			writeJSON(w, http.StatusOK, []HostDevice{
				{
					SerialNumber: "thor-1",
					Name:         "Thor 1",
					Model:        "NVIDIA Jetson AGX Thor Developer Kit",
					L4TVersion:   "39.2.0",
					IP:           "192.168.1.141",
					Online:       true,
				},
				{
					SerialNumber: "thor-2",
					Name:         "Thor 2",
					Model:        "NVIDIA Jetson AGX Thor Developer Kit",
					L4TVersion:   "39.2.0",
					IP:           "192.168.1.142",
					Online:       true,
				},
			})
		case len(parts) == 5 && parts[2] == "devices" && parts[4] == "resources":
			sn := parts[3]
			avail := int64(118 << 30)
			if oldServiceAlive[sn] {
				avail = int64(10 << 30)
			}
			writeJSON(w, http.StatusOK, HostDeviceResources{
				MemoryTotalBytes:     122 << 30,
				MemoryAvailableBytes: avail,
				VRAMTotalBytes:       122 << 30,
				VRAMAvailableBytes:   avail,
				DiskAvailableBytes:   400 << 30,
				DiskAvailableKnown:   true,
			})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "process" && parts[5] == "status":
			sn := parts[3]
			svcs := map[string]HostServiceStatus{"traefik": {MemoryUsage: 100 << 20}}
			if oldServiceAlive[sn] {
				svcs["vllm-old"] = HostServiceStatus{MemoryUsage: 108 << 30}
			}
			writeJSON(w, http.StatusOK, HostProcessStatus{Services: svcs})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "artifacts" && parts[5] == "status":
			sn := parts[3]
			events = append(events, "artifacts/status:"+sn)
			writeJSON(w, http.StatusOK, ArtifactStatus{
				Root:    "/ssd/lzc-ai-agent/models/qwen36",
				Ready:   modelUploaded[sn],
				Missing: []string{"model/model.safetensors"},
			})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "images" && parts[5] == "status":
			sn := parts[3]
			events = append(events, "images/status:"+sn)
			writeJSON(w, http.StatusOK, ImageStatusResponse{Image: "local/qwen4-35b-a3b-bf16-thor:0.1.0", ImageID: imgID, Ready: imageLoaded[sn]})
		case r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/artifacts/prepare":
			events = append(events, "artifacts/prepare")
			if !oldServiceAlive["thor-1"] {
				t.Errorf("old service was stopped BEFORE artifacts/prepare completed!")
			}
			roleDir := filepath.Join(driveBase, strings.Trim(config.NetworkDriveDisplay, "/"), "model")
			_ = os.MkdirAll(roleDir, 0o755)
			_ = os.WriteFile(filepath.Join(roleDir, "model.safetensors"), modelContent, 0o600)
			writeJSON(w, http.StatusAccepted, ArtifactPrepareResponse{JobID: "prep-1", Status: "succeeded", Progress: 100})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "artifacts" && parts[5] == "upload":
			sn := parts[3]
			events = append(events, "artifacts/upload:"+sn)
			if !oldServiceAlive["thor-1"] {
				t.Errorf("old service was stopped BEFORE artifacts/upload completed!")
			}
			modelUploaded[sn] = true
			writeJSON(w, http.StatusOK, map[string]bool{"reused": false})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "images" && parts[5] == "load":
			sn := parts[3]
			events = append(events, "images/load:"+sn)
			if !oldServiceAlive["thor-1"] {
				t.Errorf("old service was stopped BEFORE images/load completed!")
			}
			imageLoaded[sn] = true
			writeJSON(w, http.StatusOK, ImageLoadResponse{Status: "succeeded", Loaded: true, Progress: 100})
		case r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/optical/prepare":
			events = append(events, "optical/prepare")
			writeJSON(w, http.StatusOK, map[string]any{
				"serialNumbers": []string{"thor-1", "thor-2"},
				"txId":          "tx-1",
				"transport":     "tmr",
				"plans":         mockFourRailPlans(),
			})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "services" && parts[5] == "ownership":
			sn := parts[3]
			var req ServiceOwnershipRequest
			_ = json.NewDecoder(r.Body).Decode(&req)
			if uid == "" {
				t.Errorf("services/ownership missing X-HC-User-ID")
				writeJSON(w, http.StatusBadRequest, map[string]string{"error": "missing user"})
				return
			}
			wantSvc := config.DefaultServiceName
			if sn == "thor-2" {
				wantSvc = config.WorkerServiceName
			}
			if req.PackageID != config.PackageID || req.ServiceID != wantSvc {
				t.Errorf("unexpected ownership request on %s: %+v (want serviceId=%s)", sn, req, wantSvc)
				writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid ownership identity"})
				return
			}
			events = append(events, "services/ownership:"+sn)
			ownedServices[sn+"|"+uid+"|"+req.PackageID+"|"+req.ServiceID] = true
			writeJSON(w, http.StatusOK, ServiceOwnershipResponse{Registered: true})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "process" && parts[5] == "stop":
			sn := parts[3]
			var req ProcessStopRequest
			_ = json.NewDecoder(r.Body).Decode(&req)
			events = append(events, "process/stop:"+sn+":"+strings.Join(req.PackageIDs, ","))
			if len(req.PackageIDs) == 0 {
				t.Errorf("process/stop called with empty packageIds")
			}
			for _, id := range req.PackageIDs {
				if id == "vllm-old" {
					oldServiceAlive[sn] = false
				}
			}
			writeJSON(w, http.StatusOK, map[string]any{"stopped": req.PackageIDs})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "services" && parts[5] == "deploy":
			sn := parts[3]
			var req DeployServiceRequest
			_ = json.NewDecoder(r.Body).Decode(&req)
			if req.OwnerPackageID != "" && !ownedServices[sn+"|"+uid+"|"+req.OwnerPackageID+"|"+req.ServiceID] {
				writeJSON(w, http.StatusConflict, map[string]string{"error": "service ownership is not registered"})
				return
			}
			events = append(events, "services/deploy:"+sn+":"+req.ServiceID)
			serviceDeployed[sn] = true
			writeJSON(w, http.StatusAccepted, map[string]bool{"accepted": true})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "services" && parts[5] == "progress":
			writeJSON(w, http.StatusOK, HostServiceDeployStatus{ServiceID: r.URL.Query().Get("serviceId"), Stage: "health_check", Progress: 98})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "services" && parts[5] == "health":
			writeJSON(w, http.StatusOK, HealthResponse{
				Healthy:    true,
				StatusCode: 200,
				Body:       fmt.Sprintf(`{"data":[{"id":%q}]}`, config.PublicModelID),
			})
		case r.Method == http.MethodDelete && len(parts) == 6 && parts[2] == "devices" && parts[4] == "services":
			serviceDeleted[parts[3]+":"+parts[5]] = true
			writeJSON(w, http.StatusOK, map[string]bool{"deleted": true})
		default:
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "unhandled " + r.URL.Path})
		}
	}))
	defer mockHost.Close()

	dataDir := t.TempDir()
	srv, err := NewServer(mockHost.URL, dataDir)
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}

	rec := doAPI(t, srv, http.MethodPost, "/api/v1/deployments", "u1", `{"serialNumbers":["thor-1","thor-2"],"parameters":{"contextLength":131072,"modelProvider":"modelscope"}}`)
	if rec.Code != http.StatusConflict || !strings.Contains(rec.Body.String(), "vllm-old") {
		t.Fatalf("expected 409 conflict with vllm-old, got %d (%s)", rec.Code, rec.Body.String())
	}

	rec = doAPI(t, srv, http.MethodPost, "/api/v1/deployments", "u1", `{"serialNumbers":["thor-1","thor-2"],"parameters":{"contextLength":131072,"modelProvider":"modelscope"},"stopProtected":true,"protectedProcessIds":["vllm-old"]}`)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("expected 202 accepted, got %d (%s)", rec.Code, rec.Body.String())
	}
	var dep DeploymentRecord
	_ = json.Unmarshal(rec.Body.Bytes(), &dep)

	deadline := time.Now().Add(20 * time.Second)
	for time.Now().Before(deadline) {
		var cur DeploymentRecord
		r2 := doAPI(t, srv, http.MethodGet, "/api/v1/deployments/"+dep.ID, "u1", "")
		_ = json.Unmarshal(r2.Body.Bytes(), &cur)
		dep = cur
		if dep.Status == "succeeded" || dep.Status == "failed" {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	if dep.Status != "succeeded" || !serviceDeployed["thor-1"] || !serviceDeployed["thor-2"] {
		t.Fatalf("deployment failed: status=%s err=%s deployed=%v", dep.Status, dep.Error, serviceDeployed)
	}

	mu.Lock()
	evList := append([]string(nil), events...)
	mu.Unlock()
	idxPrepare := indexOfPrefix(evList, "artifacts/prepare")
	idxUpload := indexOfPrefix(evList, "artifacts/upload")
	idxLoad := indexOfPrefix(evList, "images/load")
	idxOwnership := indexOfPrefix(evList, "services/ownership")
	idxStop := indexOfPrefix(evList, "process/stop:thor-1:vllm-old")
	idxDeploy1 := indexOfPrefix(evList, "services/deploy:thor-2:"+config.WorkerServiceName)
	idxDeploy0 := indexOfPrefix(evList, "services/deploy:thor-1:"+config.DefaultServiceName)
	if !(idxPrepare >= 0 && idxUpload > idxPrepare && idxLoad > idxUpload && idxOwnership > idxLoad && idxStop > idxOwnership && idxDeploy1 > idxStop && idxDeploy0 > idxDeploy1) {
		t.Fatalf("deferred stop, ownership & rank1->rank0 ordering violated! events=%v", evList)
	}

	if otherUser := doAPI(t, srv, http.MethodGet, "/api/v1/deployments/"+dep.ID, "u2", ""); otherUser.Code != http.StatusNotFound {
		t.Fatalf("cross-user access should return 404, got %d", otherUser.Code)
	}

	for _, badDel := range []string{"?deleteData=", "?deleteData=TRUE", "?deleteData=1", "?deleteData=true&deleteData=false"} {
		if badRes := doAPI(t, srv, http.MethodDelete, "/api/v1/deployments/"+dep.ID+badDel, "u1", ""); badRes.Code != http.StatusBadRequest {
			t.Fatalf("expected 400 for %s, got %d", badDel, badRes.Code)
		}
	}

	delKeep := doAPI(t, srv, http.MethodDelete, "/api/v1/deployments/"+dep.ID+"?deleteData=false", "u1", "")
	if delKeep.Code != http.StatusOK || len(serviceDeleted) > 0 {
		t.Fatalf("deleteData=false failed or deleted data: code=%d serviceDeleted=%v", delKeep.Code, serviceDeleted)
	}
	srv.Close()

	srv2, err := NewServer(mockHost.URL, dataDir)
	if err != nil {
		t.Fatalf("restart NewServer: %v", err)
	}
	defer srv2.Close()
	if listAfterRestart := doAPI(t, srv2, http.MethodGet, "/api/v1/deployments", "u1", ""); strings.Contains(listAfterRestart.Body.String(), dep.ID) {
		t.Fatalf("deleted record resurrected after restart: %s", listAfterRestart.Body.String())
	}

	rec2 := doAPI(t, srv2, http.MethodPost, "/api/v1/deployments", "u1", `{"serialNumbers":["thor-1","thor-2"],"parameters":{"contextLength":131072,"modelProvider":"modelscope"},"stopExisting":true}`)
	if rec2.Code != http.StatusAccepted {
		t.Fatalf("redeploy failed: %d (%s)", rec2.Code, rec2.Body.String())
	}
	var dep2 DeploymentRecord
	_ = json.Unmarshal(rec2.Body.Bytes(), &dep2)
	deadline = time.Now().Add(20 * time.Second)
	for time.Now().Before(deadline) {
		var cur DeploymentRecord
		r2 := doAPI(t, srv2, http.MethodGet, "/api/v1/deployments/"+dep2.ID, "u1", "")
		_ = json.Unmarshal(r2.Body.Bytes(), &cur)
		dep2 = cur
		if dep2.Status == "succeeded" || dep2.Status == "failed" {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	if dep2.Status != "succeeded" {
		t.Fatalf("redeploy did not succeed: %s (%s)", dep2.Status, dep2.Error)
	}
	delDestroy := doAPI(t, srv2, http.MethodDelete, "/api/v1/deployments/"+dep2.ID+"?deleteData=true", "u1", "")
	if delDestroy.Code != http.StatusOK || !serviceDeleted["thor-1:"+config.DefaultServiceName] || !serviceDeleted["thor-2:"+config.WorkerServiceName] {
		t.Fatalf("deleteData=true failed: code=%d serviceDeleted=%v", delDestroy.Code, serviceDeleted)
	}
}

func TestServiceOwnershipRegistrationAndConflictProtection(t *testing.T) {
	_, _, imgID := setupLifecycleTestFixtures(t)

	var (
		mu              sync.Mutex
		ownershipMode   = "ok"
		stopCalls       int
		deployCalls     int
		ownedServices   = map[string]bool{}
		oldServiceAlive = true
	)

	mockHost := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		uid := strings.TrimSpace(r.Header.Get("X-HC-User-ID"))
		parts := strings.Split(strings.Trim(r.URL.Path, "/"), "/")
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/capabilities":
			writeJSON(w, http.StatusOK, HostCapabilities{
				ProtocolVersion:    "1.0",
				ArtifactDownloader: "aria2",
				Capabilities: map[string]bool{
					"artifactDownload":     true,
					"selectiveProcessStop": true,
				},
			})
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/devices":
			writeJSON(w, http.StatusOK, []HostDevice{
				{
					SerialNumber: "thor-1",
					Name:         "Thor 1",
					Model:        "NVIDIA Jetson AGX Thor Developer Kit",
					L4TVersion:   "39.2.0",
					IP:           "192.168.1.141",
					Online:       true,
				},
				{
					SerialNumber: "thor-2",
					Name:         "Thor 2",
					Model:        "NVIDIA Jetson AGX Thor Developer Kit",
					L4TVersion:   "39.2.0",
					IP:           "192.168.1.142",
					Online:       true,
				},
			})
		case len(parts) == 5 && parts[2] == "devices" && parts[4] == "resources":
			avail := int64(118 << 30)
			if parts[3] == "thor-1" && oldServiceAlive {
				avail = int64(10 << 30)
			}
			writeJSON(w, http.StatusOK, HostDeviceResources{
				MemoryTotalBytes:     122 << 30,
				MemoryAvailableBytes: avail,
				VRAMTotalBytes:       122 << 30,
				VRAMAvailableBytes:   avail,
				DiskAvailableBytes:   400 << 30,
				DiskAvailableKnown:   true,
			})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "process" && parts[5] == "status":
			svcs := map[string]HostServiceStatus{}
			if parts[3] == "thor-1" && oldServiceAlive {
				svcs["vllm-old"] = HostServiceStatus{MemoryUsage: 108 << 30}
			}
			writeJSON(w, http.StatusOK, HostProcessStatus{Services: svcs})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "artifacts" && parts[5] == "status":
			writeJSON(w, http.StatusOK, ArtifactStatus{
				Root:  "/ssd/lzc-ai-agent/models/qwen36",
				Ready: true,
			})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "images" && parts[5] == "status":
			writeJSON(w, http.StatusOK, ImageStatusResponse{Image: "local/qwen4-35b-a3b-bf16-thor:0.1.0", ImageID: imgID, Ready: true})
		case r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/optical/prepare":
			writeJSON(w, http.StatusOK, map[string]any{
				"serialNumbers": []string{"thor-1", "thor-2"},
				"txId":          "tx-1",
				"transport":     "tmr",
				"plans":         mockFourRailPlans(),
			})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "services" && parts[5] == "ownership":
			sn := parts[3]
			var req ServiceOwnershipRequest
			_ = json.NewDecoder(r.Body).Decode(&req)
			switch ownershipMode {
			case "ok":
				ownedServices[sn+"|"+uid+"|"+req.PackageID+"|"+req.ServiceID] = true
				writeJSON(w, http.StatusOK, ServiceOwnershipResponse{Registered: true})
			case "legacy404":
				w.WriteHeader(http.StatusNotFound)
				_, _ = w.Write([]byte("404 page not found"))
			case "unbound404":
				writeJSON(w, http.StatusNotFound, map[string]string{"error": "device is not bound"})
			case "unregistered":
				writeJSON(w, http.StatusOK, ServiceOwnershipResponse{Registered: false})
			case "conflict":
				writeJSON(w, http.StatusConflict, map[string]string{"error": "service belongs to another application or user"})
			default:
				http.NotFound(w, r)
			}
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "process" && parts[5] == "stop":
			stopCalls++
			oldServiceAlive = false
			writeJSON(w, http.StatusOK, map[string]any{"stopped": []string{"vllm-old"}})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "services" && parts[5] == "deploy":
			sn := parts[3]
			deployCalls++
			var req DeployServiceRequest
			_ = json.NewDecoder(r.Body).Decode(&req)
			if req.OwnerPackageID != "" && !ownedServices[sn+"|"+uid+"|"+req.OwnerPackageID+"|"+req.ServiceID] {
				writeJSON(w, http.StatusConflict, map[string]string{"error": "service ownership is not registered"})
				return
			}
			writeJSON(w, http.StatusAccepted, map[string]bool{"accepted": true})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "services" && parts[5] == "progress":
			writeJSON(w, http.StatusOK, HostServiceDeployStatus{ServiceID: r.URL.Query().Get("serviceId"), Stage: "health_check", Progress: 98})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "services" && parts[5] == "health":
			writeJSON(w, http.StatusOK, HealthResponse{
				Healthy:    true,
				StatusCode: 200,
				Body:       fmt.Sprintf(`{"data":[{"id":%q}]}`, config.PublicModelID),
			})
		default:
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "unhandled " + r.URL.Path})
		}
	}))
	defer mockHost.Close()

	srv, err := NewServer(mockHost.URL, t.TempDir())
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	defer srv.Close()

	ctx := context.Background()
	for _, tc := range []struct {
		mode    string
		wantErr bool
	}{
		{mode: "ok", wantErr: false},
		{mode: "legacy404", wantErr: false},
		{mode: "unbound404", wantErr: true},
		{mode: "unregistered", wantErr: true},
		{mode: "conflict", wantErr: true},
	} {
		mu.Lock()
		ownershipMode = tc.mode
		mu.Unlock()
		err := srv.registerServiceOwnership(ctx, "thor-1", "u1")
		if tc.wantErr && err == nil {
			t.Fatalf("mode=%s expected error, got nil", tc.mode)
		}
		if !tc.wantErr && err != nil {
			t.Fatalf("mode=%s expected nil error, got %v", tc.mode, err)
		}
	}

	mu.Lock()
	ownershipMode = "conflict"
	ownedServices = map[string]bool{}
	stopCalls = 0
	deployCalls = 0
	oldServiceAlive = true
	mu.Unlock()

	rec := doAPI(t, srv, http.MethodPost, "/api/v1/deployments", "u1", `{"serialNumbers":["thor-1","thor-2"],"parameters":{"contextLength":131072,"modelProvider":"modelscope"},"stopProtected":true,"protectedProcessIds":["vllm-old"]}`)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("expected 202 accepted, got %d (%s)", rec.Code, rec.Body.String())
	}
	var dep DeploymentRecord
	_ = json.Unmarshal(rec.Body.Bytes(), &dep)

	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		r2 := doAPI(t, srv, http.MethodGet, "/api/v1/deployments/"+dep.ID, "u1", "")
		_ = json.Unmarshal(r2.Body.Bytes(), &dep)
		if dep.Status == "failed" || dep.Status == "succeeded" {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if dep.Status != "failed" || !strings.Contains(dep.Error, "service belongs to another application or user") {
		t.Fatalf("expected ownership failure, got status=%s err=%s", dep.Status, dep.Error)
	}

	mu.Lock()
	gotStops, gotDeploys, alive := stopCalls, deployCalls, oldServiceAlive
	ownershipMode = "ok"
	mu.Unlock()
	if gotStops != 0 || gotDeploys != 0 || !alive {
		t.Fatalf("ownership conflict must not stop neighbor workload or call deploy: stopCalls=%d deployCalls=%d alive=%v", gotStops, gotDeploys, alive)
	}

	retryRec := doAPI(t, srv, http.MethodPost, "/api/v1/deployments/"+dep.ID+"/retry", "u1", "")
	if retryRec.Code != http.StatusAccepted {
		t.Fatalf("expected retry 202, got %d (%s)", retryRec.Code, retryRec.Body.String())
	}
	deadline = time.Now().Add(20 * time.Second)
	for time.Now().Before(deadline) {
		var cur DeploymentRecord
		r2 := doAPI(t, srv, http.MethodGet, "/api/v1/deployments/"+dep.ID, "u1", "")
		_ = json.Unmarshal(r2.Body.Bytes(), &cur)
		dep = cur
		if dep.Status == "succeeded" || dep.Status == "failed" {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if dep.Status != "succeeded" {
		t.Fatalf("expected retry to succeed after conflict cleared, got status=%s err=%s", dep.Status, dep.Error)
	}
	mu.Lock()
	finalStops, finalDeploys := stopCalls, deployCalls
	mu.Unlock()
	if finalStops != 1 || finalDeploys != 2 {
		t.Fatalf("expected 1 stop and 2 deploys (rank1+rank0) after retry, got stopCalls=%d deployCalls=%d", finalStops, finalDeploys)
	}
}

func TestConcurrentThorNodesSerializePrepareAndDeployInParallel(t *testing.T) {
	driveBase := t.TempDir()
	t.Setenv("QWEN4_BF16_NETWORK_DRIVE_BASE", driveBase)

	modelContent := []byte("fake-qwen4-bf16-weights")
	modelSum := sha256Hex(modelContent)
	rev := strings.Repeat("a", 40)
	rtRev := strings.Repeat("b", 40)
	thorSha := strings.Repeat("c", 64)
	thorImgID := "sha256:" + strings.Repeat("e", 64)

	modelsManifest := fmt.Sprintf(`{
  "schema": "model-host.runtime-model-manifest.v1",
  "status": "locked",
  "modelId": "qwen4-35b-a3b-bf16",
  "models": [
    {
      "id": "thor-bf16",
      "targets": ["thor"],
      "role": "model",
      "destination": "model",
      "mountTarget": "/model",
      "name": "Qwen4 35B A3B BF16",
      "estimatedBytes": 113675729470,
      "sources": {
        "huggingface": {"repository": "Qwen/Qwen4-35B-A3B", "revision": %q},
        "modelscope": {"repository": "Qwen/Qwen4-35B-A3B", "revision": %q}
      },
      "files": [
        {"path": "model.safetensors", "size": %d, "sha256": %q}
      ]
    }
  ]
}`, rev, rev, len(modelContent), modelSum)

	runtimesManifest := fmt.Sprintf(`{
  "schema": "model-host.runtime-images.v1",
  "status": "locked",
  "targets": {
    "thor": {
      "target": "thor",
      "displayName": "AGX Thor 128GB",
      "image": "local/qwen4-35b-a3b-bf16-thor:0.1.0",
      "imageId": %q,
      "configImageId": %q,
      "runtimeImageSha256": %q,
      "name": "qwen4-35b-a3b-bf16-thor-0.1.0.tar.gz",
      "size": 1024,
      "unpackedSize": 4096,
      "sha256": %q,
      "launchProfile": {
        "engine": "sglang",
        "kvCacheDtype": "bfloat16",
        "maxNumSeqs": 4,
        "maxNumBatchedTokens": 4096
      },
      "sources": {
        "huggingface": {"repository": "manateelazycat/Qwen4-35B-A3B-Runtime", "revision": %q, "path": "thor/runtime.tar.gz"},
        "modelscope": {"repository": "manateelazycat/Qwen4-35B-A3B-Runtime", "revision": %q, "path": "thor/runtime.tar.gz"}
      }
    }
  }
}`, thorImgID, thorImgID, thorSha, thorSha, rtRev, rtRev)

	tmpManifestDir := t.TempDir()
	modelsPath := filepath.Join(tmpManifestDir, "models.json")
	runtimesPath := filepath.Join(tmpManifestDir, "runtimes.json")
	_ = os.WriteFile(modelsPath, []byte(modelsManifest), 0o600)
	_ = os.WriteFile(runtimesPath, []byte(runtimesManifest), 0o600)
	t.Setenv("QWEN4_BF16_MODELS_MANIFEST", modelsPath)
	t.Setenv("QWEN4_BF16_RUNTIMES_MANIFEST", runtimesPath)

	var (
		mu                   sync.Mutex
		activePrepare        int
		maxConcurrentPrepare int
		prepareCalls         int
		uploaded             = map[string]bool{}
		imageLoaded          = map[string]bool{}
		owned                = map[string]bool{}
		deployed             = map[string]bool{}
	)

	mockHost := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/artifacts/prepare" {
			mu.Lock()
			activePrepare++
			prepareCalls++
			if activePrepare > maxConcurrentPrepare {
				maxConcurrentPrepare = activePrepare
			}
			mu.Unlock()

			time.Sleep(100 * time.Millisecond)
			roleDir := filepath.Join(driveBase, strings.Trim(config.NetworkDriveDisplay, "/"), "model")
			_ = os.MkdirAll(roleDir, 0o755)
			_ = os.WriteFile(filepath.Join(roleDir, "model.safetensors"), modelContent, 0o600)

			mu.Lock()
			activePrepare--
			mu.Unlock()
			writeJSON(w, http.StatusAccepted, ArtifactPrepareResponse{JobID: fmt.Sprintf("prep-%d", prepareCalls), Status: "succeeded", Progress: 100})
			return
		}

		mu.Lock()
		defer mu.Unlock()
		uid := strings.TrimSpace(r.Header.Get("X-HC-User-ID"))
		parts := strings.Split(strings.Trim(r.URL.Path, "/"), "/")
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/capabilities":
			writeJSON(w, http.StatusOK, HostCapabilities{
				ProtocolVersion:    "1.0",
				ArtifactDownloader: "aria2",
				Capabilities: map[string]bool{
					"artifactDownload":     true,
					"selectiveProcessStop": true,
				},
			})
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/devices":
			writeJSON(w, http.StatusOK, []HostDevice{
				{SerialNumber: "sn-thor-1", Name: "Thor 1", Model: "NVIDIA Jetson AGX Thor", L4TVersion: "39.2.0", IP: "192.168.1.199", Online: true},
				{SerialNumber: "sn-thor-2", Name: "Thor 2", Model: "NVIDIA Jetson AGX Thor", L4TVersion: "38.4.0", IP: "192.168.1.176", Online: true},
			})
		case len(parts) == 5 && parts[2] == "devices" && parts[4] == "resources":
			writeJSON(w, http.StatusOK, HostDeviceResources{
				MemoryTotalBytes:     122 << 30,
				MemoryAvailableBytes: 118 << 30,
				VRAMTotalBytes:       122 << 30,
				VRAMAvailableBytes:   118 << 30,
				DiskAvailableBytes:   300 << 30,
				DiskAvailableKnown:   true,
			})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "process" && parts[5] == "status":
			writeJSON(w, http.StatusOK, HostProcessStatus{Services: map[string]HostServiceStatus{}})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "artifacts" && parts[5] == "status":
			sn := parts[3]
			writeJSON(w, http.StatusOK, ArtifactStatus{
				Root:  "/ssd/lzc-ai-agent/models/qwen36",
				Ready: uploaded[sn],
			})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "artifacts" && parts[5] == "upload":
			sn := parts[3]
			uploaded[sn] = true
			writeJSON(w, http.StatusOK, map[string]bool{"reused": false})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "images" && parts[5] == "status":
			sn := parts[3]
			writeJSON(w, http.StatusOK, ImageStatusResponse{Image: "local/qwen4-35b-a3b-bf16-thor:0.1.0", ImageID: thorImgID, Ready: imageLoaded[sn]})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "images" && parts[5] == "load":
			sn := parts[3]
			imageLoaded[sn] = true
			writeJSON(w, http.StatusOK, ImageLoadResponse{Status: "succeeded", Loaded: true, Progress: 100})
		case r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/optical/prepare":
			writeJSON(w, http.StatusOK, map[string]any{
				"serialNumbers": []string{"sn-thor-1", "sn-thor-2"},
				"txId":          "tx-pair",
				"transport":     "tmr",
				"plans":         mockFourRailPlans(),
			})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "services" && parts[5] == "ownership":
			sn := parts[3]
			var req ServiceOwnershipRequest
			_ = json.NewDecoder(r.Body).Decode(&req)
			owned[sn+"|"+uid+"|"+req.PackageID+"|"+req.ServiceID] = true
			writeJSON(w, http.StatusOK, ServiceOwnershipResponse{Registered: true})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "services" && parts[5] == "deploy":
			sn := parts[3]
			var req DeployServiceRequest
			_ = json.NewDecoder(r.Body).Decode(&req)
			if !owned[sn+"|"+uid+"|"+req.OwnerPackageID+"|"+req.ServiceID] {
				writeJSON(w, http.StatusConflict, map[string]string{"error": "service ownership is not registered"})
				return
			}
			deployed[sn] = true
			writeJSON(w, http.StatusAccepted, map[string]bool{"accepted": true})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "services" && parts[5] == "progress":
			writeJSON(w, http.StatusOK, HostServiceDeployStatus{ServiceID: config.DefaultServiceName, Stage: "health_check", Progress: 98})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "services" && parts[5] == "health":
			writeJSON(w, http.StatusOK, HealthResponse{
				Healthy:    true,
				StatusCode: 200,
				Body:       fmt.Sprintf(`{"data":[{"id":%q}]}`, config.PublicModelID),
			})
		default:
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "unhandled " + r.URL.Path})
		}
	}))
	defer mockHost.Close()

	srv, err := NewServer(mockHost.URL, t.TempDir())
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	defer srv.Close()

	rec := doAPI(t, srv, http.MethodPost, "/api/v1/deployments", "u1", `{"serialNumbers":["sn-thor-1","sn-thor-2"],"parameters":{"contextLength":65536,"concurrency":8,"modelProvider":"modelscope"}}`)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("expected 202 accepted, got %d (%s)", rec.Code, rec.Body.String())
	}
	var dep DeploymentRecord
	if err := json.Unmarshal(rec.Body.Bytes(), &dep); err != nil {
		t.Fatalf("failed to decode unified dual-Thor DeploymentRecord: %v (%s)", err, rec.Body.String())
	}
	if len(dep.SerialNumbers) != 2 || dep.SerialNumbers[0] != "sn-thor-1" || dep.SerialNumbers[1] != "sn-thor-2" {
		t.Fatalf("expected dual-Thor SerialNumbers=[sn-thor-1 sn-thor-2], got %+v", dep.SerialNumbers)
	}
	if dep.Mode != string(config.ModeFixed) || dep.Concurrency != 8 {
		t.Fatalf("expected mode=%s concurrency=8, got mode=%s concurrency=%d", config.ModeFixed, dep.Mode, dep.Concurrency)
	}

	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		resp := doAPI(t, srv, http.MethodGet, "/api/v1/deployments/"+dep.ID, "u1", "")
		_ = json.Unmarshal(resp.Body.Bytes(), &dep)
		if dep.Status == "succeeded" || dep.Status == "failed" {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if dep.Status != "succeeded" {
		t.Fatalf("dual-Thor deployment failed: status=%s err=%s", dep.Status, dep.Error)
	}

	mu.Lock()
	gotMaxPrepare := maxConcurrentPrepare
	gotDeployed1 := deployed["sn-thor-1"]
	gotDeployed2 := deployed["sn-thor-2"]
	mu.Unlock()
	if gotMaxPrepare > 1 {
		t.Fatalf("concurrent /artifacts/prepare exceeded 1: maxConcurrentPrepare=%d", gotMaxPrepare)
	}
	if !gotDeployed1 || !gotDeployed2 {
		t.Fatalf("expected both Thor devices deployed: thor1=%v thor2=%v", gotDeployed1, gotDeployed2)
	}
}

func mockFourRailPlans() [2][]opticalPlan {
	var plans [2][]opticalPlan
	ifaces := []string{"mgbe0_0", "mgbe1_0", "mgbe2_0", "mgbe3_0"}
	for i, ifc := range ifaces {
		ip0 := fmt.Sprintf("10.24%d.0.1", i)
		ip1 := fmt.Sprintf("10.24%d.0.2", i)
		plans[0] = append(plans[0], opticalPlan{
			Interface: ifc, PeerInterface: ifc, LocalCIDR: ip0 + "/24", PeerIP: ip1, PeerPort: i, MTU: 8966, TCPVerified: true,
		})
		plans[1] = append(plans[1], opticalPlan{
			Interface: ifc, PeerInterface: ifc, LocalCIDR: ip1 + "/24", PeerIP: ip0, PeerPort: i, MTU: 8966, TCPVerified: true,
		})
	}
	return plans
}

func doAPI(t *testing.T, srv *Server, method, path, userID, body string) *httptest.ResponseRecorder {
	t.Helper()
	var buf *bytes.Buffer
	if body != "" {
		buf = bytes.NewBufferString(body)
	} else {
		buf = &bytes.Buffer{}
	}
	req := httptest.NewRequest(method, path, buf)
	if userID != "" {
		req.Header.Set("X-HC-User-ID", userID)
	}
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	return rec
}

func indexOfPrefix(items []string, prefix string) int {
	for i, v := range items {
		if strings.HasPrefix(v, prefix) {
			return i
		}
	}
	return -1
}

func sha256Hex(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

func TestLoadStatePrunesLegacySingleDeviceRecordsAndAllowsDualPodRetry(t *testing.T) {
	setupLifecycleTestFixtures(t)
	dataDir := t.TempDir()

	mockHost := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/devices":
			writeJSON(w, http.StatusOK, []HostDevice{
				{SerialNumber: "sn-thor-1", Name: "Thor-1", Model: "NVIDIA Jetson AGX Thor Developer Kit", L4TVersion: "39.2.0", IP: "192.168.1.10", Online: true},
				{SerialNumber: "sn-thor-2", Name: "Thor-2", Model: "NVIDIA Jetson AGX Thor Developer Kit", L4TVersion: "39.2.0", IP: "192.168.1.11", Online: true},
			})
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/capabilities":
			writeJSON(w, http.StatusOK, HostCapabilities{
				ProtocolVersion: "1.0",
				Capabilities: map[string]bool{
					"artifactDownload":     true,
					"selectiveProcessStop": true,
				},
			})
		default:
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "unhandled " + r.URL.Path})
		}
	}))
	defer mockHost.Close()

	legacyState := persistedState{
		Records: map[string]*persistedRecord{
			"legacy-012-active": {
				DeploymentRecord: DeploymentRecord{
					ID:            "legacy-012-active",
					ModelVersion:  "0.1.2",
					SerialNumber:  "sn-thor-1",
					ContextLength: config.DefaultContextLength,
					Concurrency:   config.DefaultConcurrency,
					ModelProvider: "modelscope",
					Status:        "deploying",
					Stage:         "downloading",
				},
				UserID: "u1",
			},
			"legacy-012-failed": {
				DeploymentRecord: DeploymentRecord{
					ID:            "legacy-012-failed",
					ModelVersion:  "0.1.2",
					SerialNumber:  "sn-thor-2",
					ContextLength: config.DefaultContextLength,
					Concurrency:   config.DefaultConcurrency,
					ModelProvider: "modelscope",
					Status:        "failed",
					Stage:         "failed",
					Error:         "控制器重启导致进行中的部署中断，可点击重试继续复用已有进度",
				},
				UserID: "u1",
			},
			"dual-013-active": {
				DeploymentRecord: DeploymentRecord{
					ID:            "dual-013-active",
					ModelVersion:  "0.1.3",
					SerialNumber:  "sn-thor-1",
					SerialNumbers: []string{"sn-thor-1", "sn-thor-2"},
					ContextLength: config.DefaultContextLength,
					Concurrency:   config.DefaultConcurrency,
					ModelProvider: "modelscope",
					Status:        "deploying",
					Stage:         "downloading",
				},
				UserID: "u1",
			},
		},
		PreservedData: map[string]preservedDataEntry{
			"u1:sn-thor-1": {UserID: "u1", SerialNumber: "sn-thor-1", Target: config.TargetThor, ServiceID: config.DefaultServiceName},
		},
	}
	raw, err := json.Marshal(legacyState)
	if err != nil {
		t.Fatalf("marshal legacyState: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dataDir, defaultStateFile), raw, 0o600); err != nil {
		t.Fatalf("write state: %v", err)
	}

	srv, err := NewServer(mockHost.URL, dataDir)
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	defer srv.Close()

	listResp := doAPI(t, srv, http.MethodGet, "/api/v1/deployments", "u1", "")
	if listResp.Code != http.StatusOK {
		t.Fatalf("GET /deployments failed: %d %s", listResp.Code, listResp.Body.String())
	}
	var records []DeploymentRecord
	if err := json.Unmarshal(listResp.Body.Bytes(), &records); err != nil {
		t.Fatalf("decode /deployments: %v", err)
	}
	if len(records) != 1 || records[0].ID != "dual-013-active" {
		t.Fatalf("expected only dual-013-active after pruning legacy 0.1.2 records, got %+v", records)
	}
	if records[0].Status != "failed" {
		t.Fatalf("expected interrupted dual record marked failed on restart, got %q", records[0].Status)
	}

	persistedRaw, err := os.ReadFile(filepath.Join(dataDir, defaultStateFile))
	if err != nil {
		t.Fatalf("read persisted state: %v", err)
	}
	var persisted persistedState
	if err := json.Unmarshal(persistedRaw, &persisted); err != nil {
		t.Fatalf("decode persisted state: %v", err)
	}
	if len(persisted.Records) != 1 || persisted.Records["dual-013-active"] == nil {
		t.Fatalf("expected pruned state flushed to disk, got %+v", persisted.Records)
	}
	if len(persisted.PreservedData) != 1 {
		t.Fatalf("expected preservedData retained after pruning legacy records, got %+v", persisted.PreservedData)
	}

	retryResp := doAPI(t, srv, http.MethodPost, "/api/v1/deployments/dual-013-active/retry", "u1", "")
	if retryResp.Code != http.StatusAccepted {
		t.Fatalf("expected retry on dual-013-active to return 202, got %d (%s)", retryResp.Code, retryResp.Body.String())
	}
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		r := doAPI(t, srv, http.MethodGet, "/api/v1/deployments/dual-013-active", "u1", "")
		var cur DeploymentRecord
		_ = json.Unmarshal(r.Body.Bytes(), &cur)
		if cur.Status == "failed" || cur.Status == "succeeded" {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
}
