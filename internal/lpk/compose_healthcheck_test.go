package lpk

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"qwen4-bf16-deployer/internal/config"
	"qwen4-bf16-deployer/internal/lpk/overlayassets"
)

func extractHealthcheckPythonScript(t *testing.T, composeYAML string) string {
	t.Helper()
	for _, line := range strings.Split(composeYAML, "\n") {
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, "test:") {
			continue
		}
		raw := strings.TrimSpace(strings.TrimPrefix(trimmed, "test:"))
		var cmd []string
		if err := json.Unmarshal([]byte(raw), &cmd); err != nil {
			t.Fatalf("unmarshal healthcheck test command %q: %v", raw, err)
		}
		if len(cmd) != 4 || cmd[0] != "CMD" || cmd[1] != "python3" || cmd[2] != "-c" {
			t.Fatalf("unexpected healthcheck command shape: %v", cmd)
		}
		return cmd[3]
	}
	t.Fatalf("healthcheck test line missing from compose:\n%s", composeYAML)
	return ""
}

func TestTP2HealthcheckDetectsDeadlockedScheduler(t *testing.T) {
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 not available in test environment")
	}

	rt := RuntimeTargetManifest{
		Target:             config.TargetThor,
		Image:              "local/qwen4-35b-a3b-bf16-thor:0.1.3",
		RuntimeImageSHA256: strings.Repeat("b", 64),
		LaunchProfile: RuntimeLaunchProfile{
			Engine:              config.EngineSGLang,
			MaxNumSeqs:          16,
			MaxNumBatchedTokens: 8192,
		},
	}
	groups := []ModelGroupEntry{{Role: "model", MountTarget: "/model"}}
	settings := deploymentSettings{
		ContextLength: config.DefaultContextLength,
		Concurrency:   config.MaxConcurrency,
		ModelProvider: "modelscope",
	}
	budget := MemoryBudget{GPUMemoryUtilization: 0.72}
	tmrNet := opticalNetwork{
		Interfaces: [2]string{"mgbe0_0", "mgbe0_0"},
		Master:     "10.240.200.1",
		Rails:      4,
		TMRReady:   true,
	}

	composeBytes, err := BuildTP2InferenceCompose(0, tmrNet, config.TargetThor, rt, groups, "/ssd/models/qwen4-bf16", "cache-thor", settings, budget)
	if err != nil {
		t.Fatalf("BuildTP2InferenceCompose failed: %v", err)
	}
	composeStr := string(composeBytes)
	hcScript := extractHealthcheckPythonScript(t, composeStr)

	runProbe := func(healthCode int) (int, string) {
		mux := http.NewServeMux()
		mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"qwen4-35b-a3b-bf16"}]}`))
		})
		mux.HandleFunc("/health_generate", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(healthCode)
			_, _ = w.Write([]byte(`{"status":"simulated"}`))
		})
		srv := httptest.NewServer(mux)
		defer srv.Close()

		addr := strings.TrimPrefix(srv.URL, "http://")
		rewritten := strings.ReplaceAll(hcScript, "127.0.0.1:18146", addr)
		out, cmdErr := exec.Command("python3", "-c", rewritten).CombinedOutput()
		if cmdErr == nil {
			return 0, string(out)
		}
		if ee, ok := cmdErr.(*exec.ExitError); ok {
			return ee.ExitCode(), string(out)
		}
		return -1, string(out)
	}

	if code, out := runProbe(http.StatusServiceUnavailable); code == 0 {
		t.Fatalf("FALSE HEALTHY REPRODUCED: /v1/models returned 200 while /health_generate returned 503, yet healthcheck exited 0 (script=%q, out=%q)", hcScript, out)
	}
	if code, out := runProbe(http.StatusOK); code != 0 {
		t.Fatalf("healthy server should pass healthcheck, got exit=%d out=%q", code, out)
	}
	if !strings.Contains(composeStr, `SGLANG_HEALTH_CHECK_TIMEOUT: "10"`) {
		t.Fatalf("expected SGLANG_HEALTH_CHECK_TIMEOUT: \"10\" in rank 0 env, got:\n%s", composeStr)
	}
}

func extractTP2Entrypoint(t *testing.T, composeYAML string) []string {
	t.Helper()
	for _, line := range strings.Split(composeYAML, "\n") {
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, "entrypoint:") {
			continue
		}
		raw := strings.TrimSpace(strings.TrimPrefix(trimmed, "entrypoint:"))
		var cmd []string
		if err := json.Unmarshal([]byte(raw), &cmd); err != nil {
			t.Fatalf("unmarshal entrypoint %q: %v", raw, err)
		}
		return cmd
	}
	t.Fatalf("entrypoint missing from compose")
	return nil
}

func TestTP2OverlayAssetsAndExtraction(t *testing.T) {
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 not available in test environment")
	}

	embeddedPy, err := overlayassets.Files.ReadFile("tmr_ar.py")
	if err != nil {
		t.Fatalf("read embedded tmr_ar.py: %v", err)
	}
	sourcePy, err := os.ReadFile(filepath.Join("..", "..", "kernels", "sm110_bf16_tp2", "overlay", "tmr_ar.py"))
	if err != nil {
		t.Fatalf("read source tmr_ar.py: %v", err)
	}
	if !bytes.Equal(embeddedPy, sourcePy) {
		t.Fatalf("embedded tmr_ar.py diverges from kernels/sm110_bf16_tp2/overlay/tmr_ar.py")
	}
	embeddedSO, err := overlayassets.Files.ReadFile("tmr_bf16_allreduce.so")
	if err != nil {
		t.Fatalf("read embedded tmr_bf16_allreduce.so: %v", err)
	}

	rt := RuntimeTargetManifest{
		Target: config.TargetThor,
		Image:  "local/qwen4-35b-a3b-bf16-thor:0.1.3",
		LaunchProfile: RuntimeLaunchProfile{
			Engine:              config.EngineSGLang,
			MaxNumSeqs:          16,
			MaxNumBatchedTokens: 8192,
		},
	}
	groups := []ModelGroupEntry{{Role: "model", MountTarget: "/model"}}
	settings := deploymentSettings{ContextLength: config.DefaultContextLength, Concurrency: config.MaxConcurrency, ModelProvider: "modelscope"}
	tmrNet := opticalNetwork{Interfaces: [2]string{"mgbe0_0", "mgbe0_0"}, Master: "10.240.200.1", Rails: 4, TMRReady: true}

	composeBytes, err := BuildTP2InferenceCompose(0, tmrNet, config.TargetThor, rt, groups, "/ssd/models/qwen4-bf16", "cache-thor", settings, MemoryBudget{GPUMemoryUtilization: 0.72})
	if err != nil {
		t.Fatalf("BuildTP2InferenceCompose failed: %v", err)
	}
	ep := extractTP2Entrypoint(t, string(composeBytes))
	if len(ep) < 5 || ep[0] != "python3" || ep[1] != "-c" || ep[3] != "python3" {
		t.Fatalf("unexpected wrapped entrypoint shape: %v", ep[:4])
	}
	if strings.Contains(ep[2], "$") {
		t.Fatalf("entrypoint loader script must not contain '$' (compose interpolation risk)")
	}
	if len(ep[2]) >= 120*1024 {
		t.Fatalf("entrypoint loader script too large for Linux MAX_ARG_STRLEN: %d bytes", len(ep[2]))
	}

	outDir := t.TempDir()
	cmd := exec.Command("python3", "-c", ep[2], "true")
	cmd.Env = append(os.Environ(), "QWEN4_BF16_OVERLAY_DIR="+outDir)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("overlay loader failed: %v\n%s", err, string(out))
	}

	for name, want := range map[string][]byte{
		"tmr_ar.py":             embeddedPy,
		"tmr_bf16_allreduce.so": embeddedSO,
	} {
		gotPath := filepath.Join(outDir, name)
		got, err := os.ReadFile(gotPath)
		if err != nil {
			t.Fatalf("read extracted %s: %v", name, err)
		}
		gotSum := sha256.Sum256(got)
		wantSum := sha256.Sum256(want)
		if hex.EncodeToString(gotSum[:]) != hex.EncodeToString(wantSum[:]) {
			t.Fatalf("extracted %s sha256 mismatch: got %x want %x", name, gotSum, wantSum)
		}
		if name == "tmr_bf16_allreduce.so" {
			st, err := os.Stat(gotPath)
			if err != nil || st.Mode().Perm()&0o111 == 0 {
				t.Fatalf("expected executable mode on %s, got %v err=%v", name, st.Mode().Perm(), err)
			}
		}
	}
}
