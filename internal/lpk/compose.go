package lpk

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"qwen4-bf16-deployer/internal/config"
	"qwen4-bf16-deployer/internal/lpk/overlayassets"
)

func BuildCacheDirectoryName(target string, rt RuntimeTargetManifest, matchedCache *RuntimeCacheEntry, settings deploymentSettings) string {
	if matchedCache != nil && validSHA256Hex(matchedCache.Fingerprint) {
		return strings.ToLower(matchedCache.Fingerprint)
	}
	idPrefix := "unpinned"
	if len(rt.RuntimeImageSHA256) >= 12 {
		idPrefix = strings.ToLower(rt.RuntimeImageSHA256[:12])
	} else if len(rt.SHA256) >= 12 {
		idPrefix = strings.ToLower(rt.SHA256[:12])
	}
	if v := strings.ToLower(strings.TrimSpace(settings.ModelVariant)); v != "" && v != config.DefaultModelVariant && v != config.VariantBF16Uncensored {
		return fmt.Sprintf("cold-%s-%s-%s-%d-%d", target, v, idPrefix, settings.ContextLength, settings.Concurrency)
	}
	return fmt.Sprintf("cold-%s-%s-%d-%d", target, idPrefix, settings.ContextLength, settings.Concurrency)
}

func BuildInferenceCompose(target string, rt RuntimeTargetManifest, groups []ModelGroupEntry, modelRoot, cacheDir string, settings deploymentSettings, budget MemoryBudget) ([]byte, error) {
	modelRoot = strings.TrimSpace(modelRoot)
	if modelRoot == "" || modelRoot == "/" || !filepath.IsAbs(modelRoot) || strings.ContainsAny(modelRoot, "\r\n\x00:") {
		return nil, errors.New("算力舱模型存储根目录无效")
	}
	cacheDir = strings.TrimSpace(cacheDir)
	if cacheDir == "" || cacheDir == "." || cacheDir == ".." || filepath.Base(cacheDir) != cacheDir || strings.ContainsAny(cacheDir, "\\/\r\n\x00:") {
		return nil, errors.New("运行缓存目录名称无效")
	}
	if strings.TrimSpace(rt.Image) == "" {
		return nil, fmt.Errorf("目标 %s 缺少运行镜像名称", target)
	}
	if err := validateContextLengthValue(settings.ContextLength); err != nil {
		return nil, err
	}

	lp := rt.LaunchProfile
	engine := strings.ToLower(strings.TrimSpace(lp.Engine))
	if engine == "" {
		engine = config.EngineVLLM
	}

	maxBatched := lp.MaxNumBatchedTokens
	if maxBatched <= 0 {
		maxBatched = 8192
	}
	maxSeqs := settings.Concurrency
	if maxSeqs <= 0 {
		maxSeqs = lp.MaxNumSeqs
	}
	if maxSeqs <= 0 {
		maxSeqs = config.MaxConcurrency
	}
	mmLimit := strings.TrimSpace(lp.LimitMMPerPrompt)
	if mmLimit == "" {
		mmLimit = `{"image": 4, "video": 0}`
	}
	gpuUtil := budget.GPUMemoryUtilization
	if gpuUtil <= 0.1 || gpuUtil > 0.95 {
		gpuUtil = 0.80
	}

	var args []string
	switch engine {
	case config.EngineVLLM:
		args = buildVLLMArgs(lp, groups, settings.ContextLength, maxSeqs, maxBatched, gpuUtil, mmLimit)
	case config.EngineSGLang:
		args = buildSGLangArgs(lp, settings.ContextLength, maxSeqs, maxBatched, gpuUtil)
	case config.EngineLlamaCpp:
		var err error
		args, err = buildLlamaCppArgs(lp, groups, settings.ContextLength, maxSeqs)
		if err != nil {
			return nil, err
		}
	default:
		return nil, fmt.Errorf("不支持的推理引擎 %q", lp.Engine)
	}

	var out strings.Builder
	out.WriteString("services:\n")
	fmt.Fprintf(&out, "  %s:\n", config.DefaultServiceName)
	fmt.Fprintf(&out, "    image: %s\n", rt.Image)
	out.WriteString("    pull_policy: never\n")
	out.WriteString("    restart: \"on-failure:3\"\n")
	out.WriteString("    stop_grace_period: 45s\n")
	out.WriteString("    network_mode: host\n")
	out.WriteString("    init: true\n")
	if target == config.TargetThor {
		out.WriteString("    gpus: all\n")
	} else {
		out.WriteString("    runtime: nvidia\n")
	}
	out.WriteString("    ipc: host\n")
	out.WriteString("    shm_size: 8gb\n")
	out.WriteString("    ulimits:\n      memlock: -1\n      stack: 67108864\n")

	wrappedArgs, err := buildTP2OverlayEntrypoint(args)
	if err != nil {
		return nil, err
	}
	cmdJSON, _ := json.Marshal(wrappedArgs)
	fmt.Fprintf(&out, "    entrypoint: %s\n", cmdJSON)

	out.WriteString("    volumes:\n")
	for _, g := range groups {
		targetPath := g.MountTarget
		if targetPath == "" {
			targetPath = "/" + g.Role
		}
		mountSpec, _ := json.Marshal(filepath.Join(modelRoot, g.Role) + ":" + targetPath + ":ro")
		fmt.Fprintf(&out, "      - %s\n", mountSpec)
	}
	fmt.Fprintf(&out, "      - ${LZC_AGENT_CACHE_DIR}/%s/cache:/root/.cache\n", cacheDir)
	fmt.Fprintf(&out, "      - ${LZC_AGENT_CACHE_DIR}/%s/triton:/root/.triton\n", cacheDir)
	fmt.Fprintf(&out, "      - ${LZC_AGENT_CACHE_DIR}/%s/nv:/root/.nv\n", cacheDir)
	if lp.MountHostPtxas {
		out.WriteString("      - /usr/local/cuda/bin/ptxas:/usr/local/cuda/bin/ptxas:ro\n")
	}

	out.WriteString("    environment:\n")
	fmt.Fprintf(&out, "      AIPOD_METRICS_PORT: %q\n", strconv.Itoa(config.DefaultAPIPort))
	fmt.Fprintf(&out, "      PORT: %q\n", strconv.Itoa(config.DefaultAPIPort))
	out.WriteString("      HF_HUB_OFFLINE: \"1\"\n")
	out.WriteString("      TRANSFORMERS_OFFLINE: \"1\"\n")
	out.WriteString("      TRITON_CACHE_DIR: /root/.triton\n")
	out.WriteString("      CUDA_CACHE_PATH: /root/.nv\n")
	out.WriteString("      VLLM_NO_USAGE_STATS: \"1\"\n")
	out.WriteString("      OMP_NUM_THREADS: \"8\"\n")
	if engine == config.EngineSGLang {
		out.WriteString("      SGLANG_HEALTH_CHECK_TIMEOUT: \"10\"\n")
	}
	if lp.MountHostPtxas {
		out.WriteString("      TRITON_PTXAS_PATH: /usr/local/cuda/bin/ptxas\n")
		out.WriteString("      TRITON_PTXAS_BLACKWELL_PATH: /usr/local/cuda/bin/ptxas\n")
	}
	extraEnv := make(map[string]string, len(lp.ExtraEnv)+8)
	if target == config.TargetThor && engine == config.EngineSGLang {
		applyThorSGLangSafeEnvDefaults(extraEnv)
	}
	for k, v := range lp.ExtraEnv {
		extraEnv[k] = v
	}
	if len(extraEnv) > 0 {
		keys := make([]string, 0, len(extraEnv))
		for k := range extraEnv {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			fmt.Fprintf(&out, "      %s: %q\n", k, extraEnv[k])
		}
	}

	var hcArgs []string
	hcInterval, hcTimeout, hcRetries := "10s", "10s", 18
	switch engine {
	case config.EngineLlamaCpp:
		hcArgs = []string{"CMD", "/runtime/healthcheck", fmt.Sprintf("http://127.0.0.1:%d/v1/models", config.DefaultAPIPort), config.PublicModelID}
	case config.EngineSGLang:
		hcScript := fmt.Sprintf(
			"import json,urllib.request; d=json.load(urllib.request.urlopen('http://127.0.0.1:%d/v1/models',timeout=5)); assert any(m.get('id')=='%s' for m in d.get('data',[])); r=urllib.request.urlopen('http://127.0.0.1:%d/health_generate',timeout=12); assert r.status==200",
			config.DefaultAPIPort, config.PublicModelID, config.DefaultAPIPort,
		)
		hcArgs = []string{"CMD", "python3", "-c", hcScript}
		hcInterval, hcTimeout, hcRetries = "15s", "15s", 12
	default:
		hcScript := fmt.Sprintf(
			"import json,urllib.request; d=json.load(urllib.request.urlopen('http://127.0.0.1:%d/v1/models',timeout=5)); assert any(m.get('id')=='%s' for m in d.get('data',[]))",
			config.DefaultAPIPort, config.PublicModelID,
		)
		hcArgs = []string{"CMD", "python3", "-c", hcScript}
	}
	hcJSON, _ := json.Marshal(hcArgs)
	fmt.Fprintf(&out, "    healthcheck:\n      test: %s\n      interval: %s\n      timeout: %s\n      retries: %d\n      start_period: 20m\n", hcJSON, hcInterval, hcTimeout, hcRetries)

	return []byte(out.String()), nil
}

func BuildTP2InferenceCompose(rank int, network opticalNetwork, target string, rt RuntimeTargetManifest, groups []ModelGroupEntry, modelRoot, cacheDir string, settings deploymentSettings, budget MemoryBudget) ([]byte, error) {
	if rank < 0 || rank > 1 {
		return nil, fmt.Errorf("无效的分布式节点 rank %d", rank)
	}
	modelRoot = strings.TrimSpace(modelRoot)
	if modelRoot == "" || modelRoot == "/" || !filepath.IsAbs(modelRoot) || strings.ContainsAny(modelRoot, "\r\n\x00:") {
		return nil, errors.New("算力舱模型存储根目录无效")
	}
	cacheDir = strings.TrimSpace(cacheDir)
	if cacheDir == "" || cacheDir == "." || cacheDir == ".." || filepath.Base(cacheDir) != cacheDir || strings.ContainsAny(cacheDir, "\\/\r\n\x00:") {
		return nil, errors.New("运行缓存目录名称无效")
	}
	if strings.TrimSpace(rt.Image) == "" {
		return nil, fmt.Errorf("目标 %s 缺少运行镜像名称", target)
	}
	if strings.TrimSpace(network.Master) == "" || strings.TrimSpace(network.Interfaces[rank]) == "" {
		return nil, errors.New("双机光口通信主地址或网卡接口无效")
	}
	if err := validateContextLengthValue(settings.ContextLength); err != nil {
		return nil, err
	}

	lp := rt.LaunchProfile
	maxBatched := lp.MaxNumBatchedTokens
	if maxBatched <= 0 {
		maxBatched = 8192
	}
	maxSeqs := settings.Concurrency
	if maxSeqs <= 0 {
		maxSeqs = lp.MaxNumSeqs
	}
	if maxSeqs <= 0 {
		maxSeqs = config.DefaultConcurrency
	}
	gpuUtil := budget.GPUMemoryUtilization
	if gpuUtil <= 0.1 || gpuUtil > 0.95 {
		gpuUtil = 0.825
	}

	distInitAddr := fmt.Sprintf("%s:%d", network.Master, config.MasterPort)
	isNVFP4 := strings.EqualFold(strings.TrimSpace(settings.ModelVariant), config.VariantNVFP4Uncensored)
	modelMount := "/model"
	for _, g := range groups {
		if (g.Role == "model" || strings.HasPrefix(g.Role, "model-")) && strings.TrimSpace(g.MountTarget) != "" {
			modelMount = strings.TrimSpace(g.MountTarget)
			break
		}
	}
	args := buildSGLangTP2Args(lp, modelMount, rank, distInitAddr, settings.ContextLength, maxSeqs, maxBatched, gpuUtil)

	serviceName := config.DefaultServiceName
	if rank == 1 {
		serviceName = config.WorkerServiceName
	}

	var out strings.Builder
	out.WriteString("services:\n")
	fmt.Fprintf(&out, "  %s:\n", serviceName)
	fmt.Fprintf(&out, "    image: %s\n", rt.Image)
	out.WriteString("    pull_policy: never\n")
	out.WriteString("    restart: \"on-failure:3\"\n")
	out.WriteString("    stop_grace_period: 45s\n")
	out.WriteString("    network_mode: host\n")
	out.WriteString("    init: true\n")
	out.WriteString("    gpus: all\n")
	out.WriteString("    ipc: host\n")
	out.WriteString("    shm_size: 16gb\n")
	if network.TMRReady {
		out.WriteString("    cap_add: [IPC_LOCK, NET_RAW]\n")
		out.WriteString("    devices:\n      - \"/dev/mgbe_zc:/dev/mgbe_zc\"\n")
	}
	out.WriteString("    ulimits:\n      memlock: -1\n      stack: 67108864\n")

	var wrappedArgs []string
	var err error
	if isNVFP4 {
		wrappedArgs, err = buildTP2NVFP4OverlayEntrypoint(args)
	} else {
		wrappedArgs, err = buildTP2OverlayEntrypoint(args)
	}
	if err != nil {
		return nil, err
	}
	cmdJSON, _ := json.Marshal(wrappedArgs)
	fmt.Fprintf(&out, "    entrypoint: %s\n", cmdJSON)

	out.WriteString("    volumes:\n")
	for _, g := range groups {
		targetPath := g.MountTarget
		if targetPath == "" {
			targetPath = "/" + g.Role
		}
		mountSpec, _ := json.Marshal(filepath.Join(modelRoot, g.Role) + ":" + targetPath + ":ro")
		fmt.Fprintf(&out, "      - %s\n", mountSpec)
	}
	if network.TMRReady {
		out.WriteString("      - /opt/tmr:/opt/tmr:ro\n")
	}
	fmt.Fprintf(&out, "      - ${LZC_AGENT_CACHE_DIR}/%s/cache:/root/.cache\n", cacheDir)
	fmt.Fprintf(&out, "      - ${LZC_AGENT_CACHE_DIR}/%s/triton:/root/.triton\n", cacheDir)
	fmt.Fprintf(&out, "      - ${LZC_AGENT_CACHE_DIR}/%s/nv:/root/.nv\n", cacheDir)
	if lp.MountHostPtxas {
		out.WriteString("      - /usr/local/cuda:/usr/local/cuda-host:ro\n")
	}

	env := map[string]string{
		"AIPOD_METRICS_PORT":              strconv.Itoa(config.DefaultAPIPort),
		"PORT":                            strconv.Itoa(config.DefaultAPIPort),
		"HF_HUB_OFFLINE":                  "1",
		"TRANSFORMERS_OFFLINE":            "1",
		"TRITON_CACHE_DIR":                "/root/.triton",
		"CUDA_CACHE_PATH":                 "/root/.nv",
		"VLLM_NO_USAGE_STATS":             "1",
		"GLOO_SOCKET_IFNAME":              network.Interfaces[rank],
		"NCCL_SOCKET_IFNAME":              network.Interfaces[rank],
		"NCCL_ALGO":                       "Ring",
		"NCCL_PROTO":                      "Simple",
		"NCCL_BUFFSIZE":                   "33554432",
		"NCCL_MAX_NCHANNELS":              "1",
		"NCCL_MIN_NCHANNELS":              "1",
		"NCCL_DEBUG":                      "WARN",
		"TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
		"SGLANG_HEALTH_CHECK_TIMEOUT":     "10",
	}
	if target == config.TargetThor {
		applyThorSGLangSafeEnvDefaults(env)
	}
	if isNVFP4 {
		env["PYTHONPATH"] = "/opt/qwen4-tp2/overlay"
		env["QWEN4_BF16_OVERLAY_DIR"] = "/opt/qwen4-tp2/overlay"
	} else {
		env["PYTHONPATH"] = "/opt/qwen4-bf16/overlay"
		env["QWEN4_BF16_OVERLAY_DIR"] = "/opt/qwen4-bf16/overlay"
		env["QWEN4_THOR_DFLASH_HOT_VOCAB"] = "/opt/qwen4-bf16/hot131k.json"
	}
	if lp.MountHostPtxas {
		env["CUDA_HOME"] = "/usr/local/cuda-host"
		env["PATH"] = "/usr/local/cuda-host/bin:/opt/sglang/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
		env["TRITON_PTXAS_PATH"] = "/usr/local/cuda-host/bin/ptxas"
		env["TRITON_PTXAS_BLACKWELL_PATH"] = "/usr/local/cuda-host/bin/ptxas"
	}
	for k, v := range lp.ExtraEnv {
		env[k] = v
	}
	if network.TMRReady {
		env["NCCL_NET_PLUGIN"] = "/opt/tmr/libnccl-net-tmr.so"
		env["QWEN4_TMR_ROCE_AR"] = "1"
		env["LD_LIBRARY_PATH"] = "/opt/tmr:/usr/local/cuda-host/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64"
	} else {
		delete(env, "NCCL_NET_PLUGIN")
		env["QWEN4_TMR_ROCE_AR"] = "0"
		env["LD_LIBRARY_PATH"] = "/usr/local/cuda-host/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64"
	}

	out.WriteString("    environment:\n")
	keys := make([]string, 0, len(env))
	for k := range env {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		fmt.Fprintf(&out, "      %s: %q\n", k, env[k])
	}

	if rank == 0 {
		hcScript := fmt.Sprintf(
			"import json,urllib.request; d=json.load(urllib.request.urlopen('http://127.0.0.1:%d/v1/models',timeout=5)); assert any(m.get('id')=='%s' for m in d.get('data',[])); r=urllib.request.urlopen('http://127.0.0.1:%d/health_generate',timeout=12); assert r.status==200",
			config.DefaultAPIPort, config.PublicModelID, config.DefaultAPIPort,
		)
		hcArgs := []string{"CMD", "python3", "-c", hcScript}
		hcJSON, _ := json.Marshal(hcArgs)
		fmt.Fprintf(&out, "    healthcheck:\n      test: %s\n      interval: 15s\n      timeout: 15s\n      retries: 12\n      start_period: 20m\n", hcJSON)
	}

	return []byte(out.String()), nil
}

func buildSGLangTP2Args(lp RuntimeLaunchProfile, modelMount string, rank int, distInitAddr string, contextLength, maxSeqs, maxBatched int, gpuUtil float64) []string {
	if strings.TrimSpace(modelMount) == "" {
		modelMount = "/model"
	}
	args := []string{
		"python3", "-m", "sglang.launch_server",
		"--model-path", modelMount,
		"--served-model-name", config.PublicModelID,
		"--host", "0.0.0.0",
		"--port", strconv.Itoa(config.DefaultAPIPort),
		"--tp", "2",
		"--nnodes", "2",
		"--node-rank", strconv.Itoa(rank),
		"--dist-init-addr", distInitAddr,
		"--context-length", strconv.Itoa(contextLength),
		"--max-running-requests", strconv.Itoa(maxSeqs),
		"--chunked-prefill-size", strconv.Itoa(maxBatched),
		"--mem-fraction-static", fmt.Sprintf("%.3g", gpuUtil),
		"--enable-metrics",
	}
	if mmLimit := strings.TrimSpace(lp.LimitMMPerPrompt); mmLimit != "" && !hasCLIArg(lp.ExtraArgs, "--limit-mm-data-per-request") {
		args = append(args, "--limit-mm-data-per-request", mmLimit)
	}
	if lp.Quantization != "" {
		args = append(args, "--quantization", lp.Quantization)
	}
	if lp.KVCacheDtype != "" && lp.KVCacheDtype != "auto" {
		args = append(args, "--kv-cache-dtype", lp.KVCacheDtype)
	}
	if lp.ReasoningParser != "" {
		args = append(args, "--reasoning-parser", lp.ReasoningParser)
	}
	if lp.ToolCallParser != "" {
		args = append(args, "--tool-call-parser", lp.ToolCallParser)
	}
	if lp.SpeculativeMethod != "" && lp.NumSpeculativeTokens > 0 {
		args = append(args,
			"--speculative-algorithm", strings.ToUpper(lp.SpeculativeMethod),
			"--speculative-num-draft-tokens", strconv.Itoa(lp.NumSpeculativeTokens),
		)
	}
	args = append(args, lp.ExtraArgs...)
	return args
}

func hasCLIArg(args []string, flags ...string) bool {
	for _, arg := range args {
		trimmed := strings.TrimSpace(arg)
		for _, flag := range flags {
			if trimmed == flag || strings.HasPrefix(trimmed, flag+"=") {
				return true
			}
		}
	}
	return false
}

func buildVLLMArgs(lp RuntimeLaunchProfile, groups []ModelGroupEntry, contextLength, maxSeqs, maxBatched int, gpuUtil float64, mmLimit string) []string {
	args := []string{
		"python3", "-m", "vllm.entrypoints.openai.api_server",
		"--model", "/model",
		"--served-model-name", config.PublicModelID,
		"--host", "0.0.0.0",
		"--port", strconv.Itoa(config.DefaultAPIPort),
		"--max-model-len", strconv.Itoa(contextLength),
		"--max-num-seqs", strconv.Itoa(maxSeqs),
		"--max-num-batched-tokens", strconv.Itoa(maxBatched),
		"--gpu-memory-utilization", fmt.Sprintf("%.3g", gpuUtil),
		"--limit-mm-per-prompt", mmLimit,
	}
	if lp.Quantization != "" {
		args = append(args, "--quantization", lp.Quantization)
	}
	if lp.KVCacheDtype != "" && lp.KVCacheDtype != "auto" {
		args = append(args, "--kv-cache-dtype", lp.KVCacheDtype)
	}
	if lp.MambaSSMCacheDtype != "" {
		args = append(args, "--mamba-ssm-cache-dtype", lp.MambaSSMCacheDtype)
	}
	if lp.EnablePrefixCaching {
		args = append(args, "--enable-prefix-caching")
	}
	if lp.ReasoningParser != "" {
		args = append(args, "--reasoning-parser", lp.ReasoningParser)
	}
	if lp.ToolCallParser != "" {
		args = append(args, "--enable-auto-tool-choice", "--tool-call-parser", lp.ToolCallParser)
	}
	if lp.EnforceEager {
		args = append(args, "--enforce-eager")
	}
	if lp.SpeculativeMethod != "" && lp.NumSpeculativeTokens > 0 {
		specCfg := map[string]any{
			"method":                 lp.SpeculativeMethod,
			"num_speculative_tokens": lp.NumSpeculativeTokens,
		}
		// External draft models (e.g., eagle3/dflash) mount under /draft; native mtp uses /model weights directly.
		if !strings.EqualFold(lp.SpeculativeMethod, "mtp") {
			for _, g := range groups {
				if g.Role == "draft" {
					mount := g.MountTarget
					if mount == "" {
						mount = "/draft"
					}
					specCfg["model"] = mount
				}
			}
		}
		rawSpec, _ := json.Marshal(specCfg)
		args = append(args, "--speculative-config", string(rawSpec))
	}
	args = append(args, lp.ExtraArgs...)
	return args
}

func buildSGLangArgs(lp RuntimeLaunchProfile, contextLength, maxSeqs, maxBatched int, gpuUtil float64) []string {
	args := []string{
		"python3", "-m", "sglang.launch_server",
		"--model-path", "/model",
		"--served-model-name", config.PublicModelID,
		"--host", "0.0.0.0",
		"--port", strconv.Itoa(config.DefaultAPIPort),
		"--context-length", strconv.Itoa(contextLength),
		"--max-running-requests", strconv.Itoa(maxSeqs),
		"--chunked-prefill-size", strconv.Itoa(maxBatched),
		"--mem-fraction-static", fmt.Sprintf("%.3g", gpuUtil),
		"--enable-metrics",
	}
	if lp.Quantization != "" {
		args = append(args, "--quantization", lp.Quantization)
	}
	if lp.KVCacheDtype != "" && lp.KVCacheDtype != "auto" {
		args = append(args, "--kv-cache-dtype", lp.KVCacheDtype)
	}
	if lp.ReasoningParser != "" {
		args = append(args, "--reasoning-parser", lp.ReasoningParser)
	}
	if lp.ToolCallParser != "" {
		args = append(args, "--tool-call-parser", lp.ToolCallParser)
	}
	if lp.SpeculativeMethod != "" && lp.NumSpeculativeTokens > 0 {
		args = append(args,
			"--speculative-algorithm", strings.ToUpper(lp.SpeculativeMethod),
			"--speculative-num-draft-tokens", strconv.Itoa(lp.NumSpeculativeTokens),
		)
	}
	args = append(args, lp.ExtraArgs...)
	return args
}

func buildLlamaCppArgs(lp RuntimeLaunchProfile, groups []ModelGroupEntry, contextLength, maxSeqs int) ([]string, error) {
	modelFile := strings.TrimSpace(lp.ModelFile)
	mmprojFile := strings.TrimSpace(lp.MMProjFile)
	if modelFile == "" {
		for _, g := range groups {
			for _, f := range g.Files {
				lower := strings.ToLower(f.Path)
				if strings.HasSuffix(lower, ".gguf") {
					if strings.Contains(lower, "mmproj") {
						if mmprojFile == "" {
							mmprojFile = filepath.Base(f.Path)
						}
					} else if modelFile == "" {
						modelFile = filepath.Base(f.Path)
					}
				}
			}
		}
	}
	if modelFile == "" {
		return nil, errors.New("llama.cpp 运行配置缺少主 GGUF 模型文件名")
	}
	args := []string{
		"/runtime/llama-server",
		"-m", "/model/" + modelFile,
		"--alias", config.PublicModelID,
		"--host", "0.0.0.0",
		"--port", strconv.Itoa(config.DefaultAPIPort),
		"-c", strconv.Itoa(contextLength),
		"-np", strconv.Itoa(maxSeqs),
		"-ngl", "999",
		"-fa", "on",
		"--kv-unified",
		"--jinja",
		"--metrics",
		"--reasoning-format", "deepseek",
	}
	if mmprojFile != "" {
		args = append(args, "--mmproj", "/model/"+mmprojFile)
	}
	if lp.SpeculativeMethod != "" && lp.NumSpeculativeTokens > 0 {
		args = append(args,
			"--spec-type", lp.SpeculativeMethod,
			"--spec-draft-n-max", strconv.Itoa(lp.NumSpeculativeTokens),
		)
	}
	args = append(args, lp.ExtraArgs...)
	return args, nil
}

func encodeOverlayFileSpec(name string, mode string) (string, error) {
	return encodeOverlayFileSpecAs(name, name, mode)
}

func encodeOverlayFileSpecAs(srcName, dstName, mode string) (string, error) {
	raw, err := overlayassets.Files.ReadFile(srcName)
	if err != nil {
		return "", fmt.Errorf("read embedded overlay %s: %w", srcName, err)
	}
	sum := sha256.Sum256(raw)
	var buf bytes.Buffer
	gz, err := gzip.NewWriterLevel(&buf, gzip.BestCompression)
	if err != nil {
		return "", err
	}
	gz.ModTime = time.Unix(0, 0).UTC()
	if _, err := gz.Write(raw); err != nil {
		return "", err
	}
	if err := gz.Close(); err != nil {
		return "", err
	}
	return fmt.Sprintf("(%q,%s,%q,%q)", dstName, mode, hex.EncodeToString(sum[:]), base64.StdEncoding.EncodeToString(buf.Bytes())), nil
}

func applyThorSGLangSafeEnvDefaults(env map[string]string) {
	for _, k := range []string{
		"SGLANG_OPT_DFLASH_AUX_GRAPH",
		"SGLANG_OPT_DFLASH_AUX_OVERLAP",
		"SGLANG_OPT_DFLASH_COMMIT_METADATA",
		"SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY",
		"SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH",
		"SGLANG_OPT_FLASHINFER_DRAFT_HOST_INDPTR",
		"SGLANG_OPT_FLASHINFER_VERIFY_HOST_PLAN",
		"TRTLLM_ENABLE_PDL",
	} {
		env[k] = "0"
	}
}

func buildTP2OverlayEntrypoint(args []string) ([]string, error) {
	scSpec, err := encodeOverlayFileSpecAs("sitecustomize_bf16_tp2.py", "sitecustomize.py", "0o644")
	if err != nil {
		return nil, err
	}
	guardSpec, err := encodeOverlayFileSpec("qwen4_think_guard.py", "0o644")
	if err != nil {
		return nil, err
	}
	pySpec, err := encodeOverlayFileSpec("tmr_ar.py", "0o644")
	if err != nil {
		return nil, err
	}
	soSpec, err := encodeOverlayFileSpec("tmr_bf16_allreduce.so", "0o755")
	if err != nil {
		return nil, err
	}
	return buildOverlayLoaderEntrypoint("/opt/qwen4-bf16/overlay", []string{scSpec, guardSpec, pySpec, soSpec}, args)
}

func buildTP2NVFP4OverlayEntrypoint(args []string) ([]string, error) {
	scSpec, err := encodeOverlayFileSpecAs("sitecustomize_nvfp4_tp2.py", "sitecustomize.py", "0o644")
	if err != nil {
		return nil, err
	}
	guardSpec, err := encodeOverlayFileSpec("qwen4_think_guard.py", "0o644")
	if err != nil {
		return nil, err
	}
	pySpec, err := encodeOverlayFileSpec("tmr_ar.py", "0o644")
	if err != nil {
		return nil, err
	}
	soSpec, err := encodeOverlayFileSpec("tmr_bf16_allreduce.so", "0o755")
	if err != nil {
		return nil, err
	}
	return buildOverlayLoaderEntrypoint("/opt/qwen4-tp2/overlay", []string{scSpec, guardSpec, pySpec, soSpec}, args)
}

func buildOverlayLoaderEntrypoint(defaultDir string, specs []string, args []string) ([]string, error) {
	loaderPy := fmt.Sprintf(
		"import base64,gzip,hashlib,os,sys\n"+
			"d=os.environ.get('QWEN4_BF16_OVERLAY_DIR',%q)\n"+
			"os.makedirs(d,exist_ok=True)\n"+
			"for n,m,s,b in [%s]:\n"+
			" raw=gzip.decompress(base64.b64decode(b))\n"+
			" assert hashlib.sha256(raw).hexdigest()==s,n\n"+
			" p=os.path.join(d,n);t=p+'.tmp'\n"+
			" f=open(t,'wb');f.write(raw);f.close()\n"+
			" os.chmod(t,m);os.replace(t,p)\n"+
			"os.execvp(sys.argv[1],sys.argv[1:])",
		defaultDir, strings.Join(specs, ","),
	)
	if strings.Contains(loaderPy, "$") {
		return nil, errors.New("overlay loader contains '$' which triggers compose interpolation")
	}
	out := make([]string, 0, 3+len(args))
	out = append(out, "python3", "-c", loaderPy)
	out = append(out, args...)
	return out, nil
}
