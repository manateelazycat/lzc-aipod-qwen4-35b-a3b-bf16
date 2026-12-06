package lpk

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"qwen4-bf16-deployer/internal/config"
)

func TestDualSourceAllowlist(t *testing.T) {
	for _, bad := range []struct{ url, provider string }{
		{"https://registry-static.lazycat.cloud/docker/registry/v2/blobs/sha256/ab/abcd/data", "modelscope"},
		{"https://registry.lazycat.cloud/test.tar", "huggingface"},
		{"http://huggingface.co/a/b/resolve/commit/f", "huggingface"},
		{"https://huggingface.co/a/b/resolve/commit/f", "modelscope"},
		{"https://modelscope.cn/models/a/b/resolve/commit/f", "huggingface"},
	} {
		if err := ValidateAllowedSourceURL(bad.url, bad.provider); err == nil {
			t.Fatalf("expected error for %s (%s)", bad.url, bad.provider)
		}
	}

	for _, good := range []struct{ url, provider string }{
		{"https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4/resolve/" + strings.Repeat("a", 40) + "/model.safetensors", "huggingface"},
		{"https://modelscope.cn/models/manateelazycat/Qwen3.6-35B-A3B-NVFP4/resolve/" + strings.Repeat("b", 40) + "/model.safetensors", "modelscope"},
	} {
		if err := ValidateAllowedSourceURL(good.url, good.provider); err != nil {
			t.Fatalf("expected valid URL %s, got err: %v", good.url, err)
		}
	}
}

func TestDualImageIDPreflight(t *testing.T) {
	ociID := "sha256:" + strings.Repeat("1", 64)
	cfgID := "sha256:" + strings.Repeat("2", 64)

	srv := newTestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/model-host/v1/devices/sn-1/images/status" {
			var req ImageStatusRequest
			_ = json.NewDecoder(r.Body).Decode(&req)
			if req.ImageID == cfgID {
				writeJSON(w, http.StatusOK, ImageStatusResponse{Image: req.Image, ImageID: cfgID, Ready: true})
				return
			}
			writeJSON(w, http.StatusOK, ImageStatusResponse{Image: req.Image, Ready: false})
			return
		}
		writeJSON(w, http.StatusNotFound, map[string]string{"error": "not found"})
	}))

	rt := RuntimeTargetManifest{
		Target:        config.TargetOrinJP6,
		Image:         "local/qwen4-35b-a3b-bf16-orin-jp6:0.1.0",
		ImageID:       ociID,
		ConfigImageID: cfgID,
	}
	ready, matched, err := srv.deviceRuntimeImageReady(t.Context(), "sn-1", "u1", rt)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !ready || matched != cfgID {
		t.Fatalf("expected match on configImageId %s, got ready=%v matched=%q", cfgID, ready, matched)
	}
}

func TestMultiEngineComposeGenerationAndSanitization(t *testing.T) {
	groups := []ModelGroupEntry{{Role: "model", MountTarget: "/model"}}
	settings := deploymentSettings{ContextLength: 131072, Concurrency: 8, ModelProvider: "modelscope"}

	// 1. vLLM with native MTP (no /draft mount required) + mamba-ssm-cache-dtype
	vllmRT := RuntimeTargetManifest{
		Target:             config.TargetThor,
		Image:              "local/qwen4-35b-a3b-bf16-thor:0.1.0",
		RuntimeImageSHA256: strings.Repeat("a", 64),
		LaunchProfile: RuntimeLaunchProfile{
			Engine:               config.EngineVLLM,
			Quantization:         "modelopt",
			KVCacheDtype:         "auto",
			MambaSSMCacheDtype:   "bfloat16",
			MaxNumSeqs:           8,
			MaxNumBatchedTokens:  8192,
			SpeculativeMethod:    "mtp",
			NumSpeculativeTokens: 2,
			EnablePrefixCaching:  true,
			ReasoningParser:      "qwen3",
			ToolCallParser:       "qwen3_coder",
			LimitMMPerPrompt:     `{"image": 4, "video": 0}`,
			MountHostPtxas:       true,
			ExtraEnv:             map[string]string{"VLLM_MARLIN_USE_ATOMIC_ADD": "1"},
		},
	}
	budget := ComputeMemoryBudget(config.TargetThor, 122<<30, 131072, nil)
	vllmCompose, err := BuildInferenceCompose(config.TargetThor, vllmRT, groups, "/ssd/lzc-ai-agent/models/qwen36", "cache-thor", settings, budget)
	if err != nil {
		t.Fatalf("vllm BuildInferenceCompose error: %v", err)
	}
	vs := string(vllmCompose)
	for _, want := range []string{
		`pull_policy: never`,
		`AIPOD_METRICS_PORT: "18146"`,
		`VLLM_MARLIN_USE_ATOMIC_ADD: "1"`,
		`--served-model-name","qwen4-35b-a3b-bf16"`,
		`--gpu-memory-utilization","0.825"`,
		`--quantization","modelopt"`,
		`--mamba-ssm-cache-dtype","bfloat16"`,
		`\"method\":\"mtp\",\"num_speculative_tokens\":2`,
		`/usr/local/cuda/bin/ptxas:/usr/local/cuda/bin/ptxas:ro`,
	} {
		if !strings.Contains(vs, want) {
			t.Fatalf("vllm compose missing %q:\n%s", want, vs)
		}
	}

	// 2. SGLang
	sgRT := RuntimeTargetManifest{
		Target: config.TargetThor,
		Image:  "local/qwen4-35b-a3b-bf16-thor:0.1.0",
		LaunchProfile: RuntimeLaunchProfile{
			Engine:               config.EngineSGLang,
			Quantization:         "modelopt_fp4",
			MaxNumSeqs:           8,
			MaxNumBatchedTokens:  8192,
			SpeculativeMethod:    "EAGLE",
			NumSpeculativeTokens: 2,
			ReasoningParser:      "qwen3",
			ToolCallParser:       "qwen25",
		},
	}
	sgCompose, err := BuildInferenceCompose(config.TargetThor, sgRT, groups, "/ssd/models/qwen36", "cache-sg", settings, budget)
	if err != nil {
		t.Fatalf("sglang BuildInferenceCompose error: %v", err)
	}
	if !strings.Contains(string(sgCompose), `sglang.launch_server`) || !strings.Contains(string(sgCompose), `--enable-metrics`) {
		t.Fatalf("unexpected sglang compose:\n%s", string(sgCompose))
	}

	// 3. llama.cpp with GGUF + mmproj + draft-mtp
	llamaRT := RuntimeTargetManifest{
		Target: config.TargetOrinJP6,
		Image:  "local/qwen4-35b-a3b-bf16-orin-jp6:0.1.0",
		LaunchProfile: RuntimeLaunchProfile{
			Engine:               config.EngineLlamaCpp,
			MaxNumSeqs:           8,
			ModelFile:            "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
			MMProjFile:           "mmproj-F16.gguf",
			SpeculativeMethod:    "draft-mtp",
			NumSpeculativeTokens: 2,
			ExtraArgs:            []string{"-b", "4096", "-ub", "1024"},
		},
	}
	orinBudget := ComputeMemoryBudget(config.TargetOrinJP6, 61<<30, 131072, nil)
	llamaCompose, err := BuildInferenceCompose(config.TargetOrinJP6, llamaRT, groups, "/ssd/models/qwen36", "cache-orin", settings, orinBudget)
	if err != nil {
		t.Fatalf("llamacpp BuildInferenceCompose error: %v", err)
	}
	ls := string(llamaCompose)
	for _, want := range []string{
		`"/runtime/llama-server","-m","/model/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"`,
		`"--mmproj","/model/mmproj-F16.gguf"`,
		`"--kv-unified","--jinja","--metrics","--reasoning-format","deepseek"`,
		`"--spec-type","draft-mtp","--spec-draft-n-max","2","-b","4096","-ub","1024"`,
		`"/runtime/healthcheck","http://127.0.0.1:18146/v1/models","qwen4-35b-a3b-bf16"`,
	} {
		if !strings.Contains(ls, want) {
			t.Fatalf("llamacpp compose missing %q:\n%s", want, ls)
		}
	}

	// 4. Log/error sanitization
	raw := "failed launching registry.lazycat.cloud/catdogai/qwen36:dev with --quantization modelopt at /ssd/lzc-ai-agent/models/qwen36 and https://user:pass@huggingface.co/a?token=secret"
	clean := SanitizePublicText(raw)
	for _, secret := range []string{"registry.lazycat.cloud", "--quantization", "/ssd/lzc-ai-agent", "token=secret", "user:pass"} {
		if strings.Contains(clean, secret) {
			t.Fatalf("SanitizePublicText leaked %q: %s", secret, clean)
		}
	}
}

func TestBuildPiAgentConfig(t *testing.T) {
	cfg := BuildPiAgentConfig(DeploymentRecord{
		ContextLength: 131072,
		APIURL:        "https://qwen36.example.heiyu.space/api",
	})
	providers := cfg["providers"].(map[string]any)
	prov := providers["qwen4-35b-a3b-bf16"].(map[string]any)
	if prov["baseUrl"] != "https://qwen36.example.heiyu.space/api/v1" {
		t.Fatalf("unexpected baseUrl: %v", prov["baseUrl"])
	}
	compat := prov["compat"].(map[string]any)
	if compat["thinkingFormat"] != "chat-template" {
		t.Fatalf("expected thinkingFormat=chat-template, got %v", compat["thinkingFormat"])
	}
	if compat["supportsReasoningEffort"] != true {
		t.Fatalf("expected supportsReasoningEffort=true, got %v", compat["supportsReasoningEffort"])
	}
	kwargs, ok := compat["chatTemplateKwargs"].(map[string]any)
	if !ok || kwargs["enable_thinking"] == nil {
		t.Fatalf("expected chatTemplateKwargs.enable_thinking, got %#v", compat["chatTemplateKwargs"])
	}
}

func newTestServer(t *testing.T, handler http.Handler) *Server {
	t.Helper()
	ts := httptest.NewServer(handler)
	t.Cleanup(ts.Close)
	srv, err := NewServer(ts.URL, t.TempDir())
	if err != nil {
		t.Fatalf("NewServer failed: %v", err)
	}
	t.Cleanup(srv.Close)
	return srv
}

func TestEmbeddedManifestsLockedAndMemoryBudgets(t *testing.T) {
	m, err := LoadManifests()
	if err != nil {
		t.Fatalf("LoadManifests failed: %v", err)
	}
	thorRT, ok := m.Runtimes.Targets[config.TargetThor]
	if !ok {
		t.Fatalf("missing thor runtime target")
	}
	if thorRT.LaunchProfile.Quantization != "" {
		t.Fatalf("expected thor quantization empty (full BF16), got %q", thorRT.LaunchProfile.Quantization)
	}
	if thorRT.LaunchProfile.MambaSSMCacheDtype != "bfloat16" {
		t.Fatalf("expected thor mambaSsmCacheDtype=bfloat16, got %q", thorRT.LaunchProfile.MambaSSMCacheDtype)
	}

	for _, target := range []string{config.TargetThor} {
		if err := m.ValidateTargetLocked(target); err != nil {
			t.Fatalf("%s ValidateTargetLocked failed: %v", target, err)
		}
		rt, exists := m.Runtimes.Targets[target]
		if !exists {
			t.Fatalf("missing runtime target %s", target)
		}
		if !validPrefixedImageID(rt.ImageID) || !validPrefixedImageID(rt.ConfigImageID) {
			t.Fatalf("%s invalid image IDs: imageId=%q configImageId=%q", target, rt.ImageID, rt.ConfigImageID)
		}
		if !validSHA256Hex(rt.SHA256) || !validSHA256Hex(rt.RuntimeImageSHA256) || rt.Size <= 0 {
			t.Fatalf("%s invalid archive digest/size: size=%d sha=%q", target, rt.Size, rt.SHA256)
		}
		groups := m.GroupsForTarget(target)
		if len(groups) == 0 {
			t.Fatalf("%s has no model groups", target)
		}
		for _, g := range groups {
			if len(g.Files) == 0 {
				t.Fatalf("%s group %s has no locked files", target, g.ID)
			}
			for _, f := range g.Files {
				if f.Size <= 0 || !validSHA256Hex(f.SHA256) {
					t.Fatalf("%s group %s file %s invalid: size=%d sha=%q", target, g.ID, f.Path, f.Size, f.SHA256)
				}
			}
		}
		// Verify real compose generation succeeds from locked manifest
		settings := deploymentSettings{ContextLength: config.DefaultContextLength, Concurrency: config.MaxConcurrency, ModelProvider: "modelscope"}
		budget := ComputeMemoryBudget(target, 122<<30, config.DefaultContextLength, m)
		if _, err := BuildInferenceCompose(target, rt, groups, "/ssd/models/qwen4-bf16", "cache-"+target, settings, budget); err != nil {
			t.Fatalf("%s BuildInferenceCompose failed: %v", target, err)
		}
	}

	// Verify memory budgets on Thor 128 GiB (122 GiB usable)
	budgetCases := []struct {
		name        string
		target      string
		deviceBytes int64
		ctx         int
	}{
		{"thor-t5000-64k", config.TargetThor, 122 << 30, 65536},
		{"thor-t5000-131k", config.TargetThor, 122 << 30, 131072},
		{"thor-t5000-3m", config.TargetThor, 122 << 30, 3145728},
	}
	for _, tc := range budgetCases {
		b := ComputeMemoryBudget(tc.target, tc.deviceBytes, tc.ctx, m)
		if b.TotalCapacityTooSmall {
			t.Fatalf("%s unexpected TotalCapacityTooSmall: %s (required=%d, sysSafety=%d, device=%d)",
				tc.name, b.CapacityError, b.RequiredBytes, b.SystemSafetyBytes, tc.deviceBytes)
		}
	}
}
