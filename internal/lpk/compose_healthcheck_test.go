package lpk

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os/exec"
	"strings"
	"testing"

	"qwen4-bf16-deployer/internal/config"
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
