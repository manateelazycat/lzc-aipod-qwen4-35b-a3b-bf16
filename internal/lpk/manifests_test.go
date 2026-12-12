package lpk

import (
	"encoding/json"
	"fmt"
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
		`--gpu-memory-utilization","0.62"`,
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

		tmrNet := opticalNetwork{
			Interfaces: [2]string{"mgbe0_0", "mgbe0_0"},
			Master:     "10.240.1.1",
			Rails:      4,
			TMRReady:   true,
		}
		groupsWithDraft := append([]ModelGroupEntry(nil), groups...)
		hasDraft := false
		for _, g := range groupsWithDraft {
			if g.Role == "draft" {
				hasDraft = true
				break
			}
		}
		if !hasDraft {
			groupsWithDraft = append(groupsWithDraft, ModelGroupEntry{
				Role:        "draft",
				MountTarget: "/dflash2",
			})
		}
		for rank := 0; rank <= 1; rank++ {
			tp2Compose, err := BuildTP2InferenceCompose(rank, tmrNet, target, rt, groupsWithDraft, "/ssd/models/qwen4-bf16", "cache-"+target, settings, budget)
			if err != nil {
				t.Fatalf("rank %d BuildTP2InferenceCompose(TMR) failed: %v", rank, err)
			}
			ts := string(tp2Compose)
			for _, want := range []string{
				`NCCL_NET_PLUGIN: "/opt/tmr/libnccl-net-tmr.so"`,
				`QWEN4_TMR_ROCE_AR: "1"`,
				`/opt/tmr:/opt/tmr:ro`,
				`/dev/mgbe_zc:/dev/mgbe_zc`,
				`"--tp","2","--nnodes","2","--node-rank","` + fmt.Sprintf("%d", rank) + `"`,
				`"--dist-init-addr","10.240.1.1:29500"`,
				`"--max-running-requests","16"`,
				`"/ssd/models/qwen4-bf16/draft:/dflash2:ro"`,
				`PYTHONPATH: "/opt/qwen4-bf16/overlay"`,
				`QWEN4_THOR_DFLASH_HOT_VOCAB: "/opt/qwen4-bf16/hot131k.json"`,
			} {
				if !strings.Contains(ts, want) {
					t.Fatalf("rank %d TMR compose missing %q:\n%s", rank, want, ts)
				}
			}
			if rank == 0 && !strings.Contains(ts, "healthcheck:") {
				t.Fatalf("rank 0 compose missing healthcheck")
			}
			if rank == 1 && strings.Contains(ts, "healthcheck:") {
				t.Fatalf("rank 1 worker compose must not include healthcheck")
			}
		}

		tcpNet := tmrNet
		tcpNet.TMRReady = false
		tcpCompose, err := BuildTP2InferenceCompose(0, tcpNet, target, rt, groups, "/ssd/models/qwen4-bf16", "cache-"+target, settings, budget)
		if err != nil {
			t.Fatalf("BuildTP2InferenceCompose(TCP fallback) failed: %v", err)
		}
		if strings.Contains(string(tcpCompose), "NCCL_NET_PLUGIN") || !strings.Contains(string(tcpCompose), `QWEN4_TMR_ROCE_AR: "0"`) {
			t.Fatalf("TCP fallback compose did not disable TMR properly:\n%s", string(tcpCompose))
		}
	}

	// Verify memory budgets on Thor 128 GiB (122 GiB usable)
	budgetCases := []struct {
		name        string
		target      string
		deviceBytes int64
		ctx         int
		wantUtilMin float64
		wantUtilMax float64
	}{
		{"thor-t5000-64k", config.TargetThor, 122 << 30, 65536, 0.619, 0.65},
		{"thor-t5000-131k", config.TargetThor, 122 << 30, 131072, 0.619, 0.65},
		{"thor-t5000-3m", config.TargetThor, 122 << 30, 3145728, 0.82, 0.826},
		{"thor-t5000-real-3m", config.TargetThor, 131921547264, 3145728, 0.82, 0.826},
	}
	for _, tc := range budgetCases {
		b := ComputeMemoryBudget(tc.target, tc.deviceBytes, tc.ctx, m)
		if b.TotalCapacityTooSmall {
			t.Fatalf("%s unexpected TotalCapacityTooSmall: %s (required=%d, sysSafety=%d, device=%d)",
				tc.name, b.CapacityError, b.RequiredBytes, b.SystemSafetyBytes, tc.deviceBytes)
		}
		if b.GPUMemoryUtilization < tc.wantUtilMin || b.GPUMemoryUtilization > tc.wantUtilMax {
			t.Fatalf("%s unexpected GPUMemoryUtilization=%.4f (want %.3f..%.3f)",
				tc.name, b.GPUMemoryUtilization, tc.wantUtilMin, tc.wantUtilMax)
		}
	}

	// Verify BF16/NVFP4 uncensored TP=2 variant locking, group isolation, and lower memory footprint
	if err := m.ValidateTargetAndVariantLocked(config.TargetThor, config.VariantBF16Uncensored); err != nil {
		t.Fatalf("bf16-uncensored ValidateTargetAndVariantLocked failed: %v", err)
	}
	if err := m.ValidateTargetAndVariantLocked(config.TargetThor, config.VariantNVFP4Uncensored); err != nil {
		t.Fatalf("nvfp4-uncensored ValidateTargetAndVariantLocked failed: %v", err)
	}
	bf16Groups := m.GroupsForTargetAndVariant(config.TargetThor, config.VariantBF16)
	bf16UCGroups := m.GroupsForTargetAndVariant(config.TargetThor, config.VariantBF16Uncensored)
	nvfp4Groups := m.GroupsForTargetAndVariant(config.TargetThor, config.VariantNVFP4Uncensored)
	if len(bf16Groups) != 2 {
		t.Fatalf("expected 2 bf16 groups (model+draft), got %d", len(bf16Groups))
	}
	if len(bf16UCGroups) != 3 {
		t.Fatalf("expected 3 bf16-uncensored groups (model+draft+adapter), got %d", len(bf16UCGroups))
	}
	if len(nvfp4Groups) != 3 {
		t.Fatalf("expected 3 nvfp4-uncensored groups (model-nvfp4+draft+adapter), got %d", len(nvfp4Groups))
	}
	bf16Budget3M := ComputeMemoryBudgetForVariant(config.TargetThor, 122<<30, 3145728, config.VariantBF16, m)
	bf16UCBudget3M := ComputeMemoryBudgetForVariant(config.TargetThor, 122<<30, 3145728, config.VariantBF16Uncensored, m)
	if bf16UCBudget3M.TotalCapacityTooSmall || bf16UCBudget3M.RequiredBytes != bf16Budget3M.RequiredBytes {
		t.Fatalf("expected bf16-uncensored 3M budget equal to bf16 (%d), got %+v", bf16Budget3M.RequiredBytes, bf16UCBudget3M)
	}
	if bf16UC4M := ComputeMemoryBudgetForVariant(config.TargetThor, 122<<30, config.MaxContextLength, config.VariantBF16Uncensored, m); !bf16UC4M.TotalCapacityTooSmall {
		t.Fatalf("expected bf16-uncensored 4M on 122 GiB Thor rejected via TotalCapacityTooSmall")
	}
	nvfp4Budget3M := ComputeMemoryBudgetForVariant(config.TargetThor, 122<<30, 3145728, config.VariantNVFP4Uncensored, m)
	if nvfp4Budget3M.TotalCapacityTooSmall {
		t.Fatalf("nvfp4-uncensored 3M unexpectedly marked too small: %s", nvfp4Budget3M.CapacityError)
	}
	if nvfp4Budget3M.RequiredBytes >= bf16Budget3M.RequiredBytes {
		t.Fatalf("expected nvfp4-uncensored 3M required (%d) < bf16 3M required (%d)", nvfp4Budget3M.RequiredBytes, bf16Budget3M.RequiredBytes)
	}
	nvfp4Budget128K := ComputeMemoryBudgetForVariant(config.TargetThor, 122<<30, 131072, config.VariantNVFP4Uncensored, m)
	if nvfp4Budget128K.GPUMemoryUtilization < 0.399 || nvfp4Budget128K.GPUMemoryUtilization > 0.50 {
		t.Fatalf("unexpected nvfp4-uncensored 128K gpuUtil=%.4f", nvfp4Budget128K.GPUMemoryUtilization)
	}
	// Verify hardware-calibrated NVFP4 floors and 3M KV pool coverage (>= 0.54 for >= 3.15M tokens)
	if nvfp4Budget3M.WeightsBytes < 24<<30 {
		t.Fatalf("expected calibrated nvfp4 WeightsBytes >= 24 GiB, got %d", nvfp4Budget3M.WeightsBytes)
	}
	if nvfp4Budget3M.DraftBytes < 2200<<20 {
		t.Fatalf("expected calibrated nvfp4 DraftBytes >= 2200 MiB, got %d", nvfp4Budget3M.DraftBytes)
	}
	if nvfp4Budget3M.GPUMemoryUtilization < 0.54 || nvfp4Budget3M.GPUMemoryUtilization > 0.60 {
		t.Fatalf("expected calibrated nvfp4 3M gpuUtil in [0.54, 0.60] for 3.37M KV pool, got %.4f", nvfp4Budget3M.GPUMemoryUtilization)
	}
	if nvfp4Budget3M.RequiredBytes < 70<<30 || nvfp4Budget3M.RequiredBytes > 80<<30 {
		t.Fatalf("expected calibrated nvfp4 3M required in [70, 80] GiB, got %s", formatBytesGiB(nvfp4Budget3M.RequiredBytes))
	}
	for _, tc := range []struct {
		name        string
		ctx         int
		wantUtilMin float64
		wantUtilMax float64
	}{
		{"nvfp4-16k", config.MinContextLength, 0.399, 0.45},
		{"nvfp4-1m", 1048576, 0.399, 0.48},
		{"nvfp4-3m", 3145728, 0.54, 0.60},
		{"nvfp4-4m", config.MaxContextLength, 0.62, 0.68},
	} {
		b := ComputeMemoryBudgetForVariant(config.TargetThor, 122<<30, tc.ctx, config.VariantNVFP4Uncensored, m)
		if b.TotalCapacityTooSmall {
			t.Fatalf("%s unexpectedly marked too small: %s", tc.name, b.CapacityError)
		}
		if b.GPUMemoryUtilization < tc.wantUtilMin || b.GPUMemoryUtilization > tc.wantUtilMax {
			t.Fatalf("%s gpuUtil=%.4f outside [%.3f, %.3f]", tc.name, b.GPUMemoryUtilization, tc.wantUtilMin, tc.wantUtilMax)
		}
	}
	nvfp4Budget4M := ComputeMemoryBudgetForVariant(config.TargetThor, 122<<30, config.MaxContextLength, config.VariantNVFP4Uncensored, m)
	if nvfp4Budget4M.RequiredBytes < 82<<30 || nvfp4Budget4M.RequiredBytes > 90<<30 {
		t.Fatalf("expected calibrated nvfp4 4M required in [82, 90] GiB, got %s", formatBytesGiB(nvfp4Budget4M.RequiredBytes))
	}
	if bf16Budget4M := ComputeMemoryBudgetForVariant(config.TargetThor, 122<<30, config.MaxContextLength, config.VariantBF16, m); !bf16Budget4M.TotalCapacityTooSmall {
		t.Fatalf("expected bf16 4M on 122 GiB Thor rejected via TotalCapacityTooSmall")
	}
	if smallNVFP4 := ComputeMemoryBudgetForVariant(config.TargetThor, 64<<30, 131072, config.VariantNVFP4Uncensored, m); !smallNVFP4.TotalCapacityTooSmall {
		t.Fatalf("expected 64 GiB device rejected for nvfp4-uncensored TP=2")
	}

	// Verify cache directory reuse (bf16 <-> bf16-uncensored) & isolation from nvfp4-uncensored
	bf16RT, _ := m.RuntimeTargetForTargetAndVariant(config.TargetThor, config.VariantBF16)
	bf16UCRT, _ := m.RuntimeTargetForTargetAndVariant(config.TargetThor, config.VariantBF16Uncensored)
	nvfp4RT, _ := m.RuntimeTargetForTargetAndVariant(config.TargetThor, config.VariantNVFP4Uncensored)
	bf16Cache := BuildCacheDirectoryName(config.TargetThor, bf16RT, nil, deploymentSettings{ContextLength: config.DefaultContextLength, Concurrency: 16, ModelVariant: config.VariantBF16})
	bf16UCCache := BuildCacheDirectoryName(config.TargetThor, bf16UCRT, nil, deploymentSettings{ContextLength: config.DefaultContextLength, Concurrency: 16, ModelVariant: config.VariantBF16Uncensored})
	nvfp4Cache := BuildCacheDirectoryName(config.TargetThor, nvfp4RT, nil, deploymentSettings{ContextLength: config.DefaultContextLength, Concurrency: 16, ModelVariant: config.VariantNVFP4Uncensored})
	if bf16UCCache != bf16Cache {
		t.Fatalf("expected bf16-uncensored to share prewarm cache with bf16 (%q), got %q", bf16Cache, bf16UCCache)
	}
	if bf16Cache == nvfp4Cache || !strings.Contains(nvfp4Cache, config.VariantNVFP4Uncensored) {
		t.Fatalf("expected isolated cache dirs for bf16 (%q) vs nvfp4 (%q)", bf16Cache, nvfp4Cache)
	}

	// Verify locked dual-source TP=2 warm caches match bf16, bf16-uncensored (shared fingerprint), and nvfp4-uncensored (3M & 4M)
	if len(m.Caches.Caches) != 3 {
		t.Fatalf("expected 3 locked caches in caches.json, got %d", len(m.Caches.Caches))
	}
	for _, prov := range []string{"huggingface", "modelscope"} {
		ceBF16, afBF16, err := m.MatchingWarmCache(config.TargetThor, prov, bf16RT, config.DefaultContextLength, 16)
		if err != nil || ceBF16 == nil || afBF16 == nil {
			t.Fatalf("MatchingWarmCache(bf16, %s) failed: ce=%v af=%v err=%v", prov, ceBF16, afBF16, err)
		}
		ceBF16UC, afBF16UC, err := m.MatchingWarmCache(config.TargetThor, prov, bf16UCRT, config.DefaultContextLength, 16)
		if err != nil || ceBF16UC == nil || afBF16UC == nil {
			t.Fatalf("MatchingWarmCache(bf16-uncensored, %s) failed: ce=%v af=%v err=%v", prov, ceBF16UC, afBF16UC, err)
		}
		if ceBF16.Fingerprint != ceBF16UC.Fingerprint || afBF16.SHA256 != afBF16UC.SHA256 {
			t.Fatalf("expected bf16 and bf16-uncensored (%s) to resolve identical warm cache, got %q vs %q", prov, ceBF16.Fingerprint, ceBF16UC.Fingerprint)
		}
		for _, ctxLen := range []int{config.DefaultContextLength, config.MaxContextLength} {
			ceNV, afNV, err := m.MatchingWarmCache(config.TargetThor, prov, nvfp4RT, ctxLen, 16)
			if err != nil || ceNV == nil || afNV == nil {
				t.Fatalf("MatchingWarmCache(nvfp4-uncensored, %s, ctx=%d) failed: ce=%v af=%v err=%v", prov, ctxLen, ceNV, afNV, err)
			}
			if ceNV.Fingerprint == ceBF16.Fingerprint {
				t.Fatalf("expected distinct warm-cache fingerprint for nvfp4-uncensored vs bf16")
			}
		}
	}

	// Verify NVFP4 rank 1 worker & TCP fallback compose generation
	nvfp4Settings := deploymentSettings{ContextLength: config.DefaultContextLength, Concurrency: 16, ModelProvider: "modelscope", ModelVariant: config.VariantNVFP4Uncensored}
	tcpOnlyNet := opticalNetwork{Interfaces: [2]string{"mgbe0_0", "mgbe0_0"}, Master: "10.240.1.1", Rails: 4, TMRReady: false}
	workerTCP, err := BuildTP2InferenceCompose(1, tcpOnlyNet, config.TargetThor, nvfp4RT, nvfp4Groups, "/ssd/models/qwen4-tp2", nvfp4Cache, nvfp4Settings, nvfp4Budget3M)
	if err != nil {
		t.Fatalf("BuildTP2InferenceCompose(nvfp4 rank1 TCP fallback) failed: %v", err)
	}
	ws := string(workerTCP)
	if strings.Contains(ws, "healthcheck:") || strings.Contains(ws, "NCCL_NET_PLUGIN") || strings.Contains(ws, "/dev/mgbe_zc") || !strings.Contains(ws, `QWEN4_TMR_ROCE_AR: "0"`) || !strings.Contains(ws, config.WorkerServiceName+":") {
		t.Fatalf("unexpected nvfp4 rank1 TCP fallback compose:\n%s", ws)
	}

	// Verify ValidateTargetAndVariantLocked rejects invalid variant and missing variant runtime
	if err := m.ValidateTargetAndVariantLocked(config.TargetThor, "invalid-variant"); err == nil {
		t.Fatalf("expected ValidateTargetAndVariantLocked to reject unknown variant")
	}
	stripped := *m
	stripped.Runtimes.Targets = map[string]RuntimeTargetManifest{config.TargetThor: bf16RT}
	if _, ok := stripped.RuntimeTargetForTargetAndVariant(config.TargetThor, config.VariantNVFP4Uncensored); ok {
		t.Fatalf("expected RuntimeTargetForTargetAndVariant to return ok=false when variant runtime is missing")
	}
	if err := stripped.ValidateTargetAndVariantLocked(config.TargetThor, config.VariantNVFP4Uncensored); err == nil {
		t.Fatalf("expected ValidateTargetAndVariantLocked to reject missing nvfp4 runtime target")
	}

	// Verify descriptor exposes modelVariant parameter and both runtime images
	srv := newTestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, []any{})
	}))
	req := httptest.NewRequest(http.MethodGet, "/api/v1/descriptor", nil)
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("descriptor returned %d", rec.Code)
	}
	var desc Descriptor
	if err := json.Unmarshal(rec.Body.Bytes(), &desc); err != nil {
		t.Fatalf("unmarshal descriptor: %v", err)
	}
	foundVariantParam := false
	for _, p := range desc.Parameters {
		if p.ID == "modelVariant" {
			foundVariantParam = true
			if len(p.Options) != 3 || p.Options[0].Value != config.VariantBF16 || p.Options[1].Value != config.VariantBF16Uncensored || p.Options[2].Value != config.VariantNVFP4Uncensored {
				t.Fatalf("unexpected modelVariant options: %+v", p.Options)
			}
		}
	}
	if !foundVariantParam {
		t.Fatalf("descriptor missing modelVariant parameter")
	}
	if _, ok := desc.RuntimeImages[config.TargetThor+"-"+config.VariantBF16Uncensored]; !ok {
		t.Fatalf("descriptor missing thor-bf16-uncensored runtimeImage")
	}
	if _, ok := desc.RuntimeImages[config.TargetThor+"-"+config.VariantNVFP4Uncensored]; !ok {
		t.Fatalf("descriptor missing thor-nvfp4-uncensored runtimeImage")
	}
}
