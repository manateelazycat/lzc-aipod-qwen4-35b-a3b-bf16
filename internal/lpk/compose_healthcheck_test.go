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

	embeddedSC, err := overlayassets.Files.ReadFile("sitecustomize_bf16_tp2.py")
	if err != nil {
		t.Fatalf("read embedded sitecustomize_bf16_tp2.py: %v", err)
	}
	embeddedGuard, err := overlayassets.Files.ReadFile("qwen4_think_guard.py")
	if err != nil {
		t.Fatalf("read embedded qwen4_think_guard.py: %v", err)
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
		"sitecustomize.py":      embeddedSC,
		"qwen4_think_guard.py":  embeddedGuard,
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

func TestTP2NVFP4UncensoredComposeAndOverlayExtraction(t *testing.T) {
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 not available in test environment")
	}
	m, err := LoadManifests()
	if err != nil {
		t.Fatalf("LoadManifests: %v", err)
	}
	rt, ok := m.RuntimeTargetForTargetAndVariant(config.TargetThor, config.VariantNVFP4Uncensored)
	if !ok {
		t.Fatalf("missing runtime target for %s", config.VariantNVFP4Uncensored)
	}
	groups := m.GroupsForTargetAndVariant(config.TargetThor, config.VariantNVFP4Uncensored)
	settings := deploymentSettings{
		ContextLength: config.DefaultContextLength,
		Concurrency:   config.MaxConcurrency,
		ModelProvider: "modelscope",
		ModelVariant:  config.VariantNVFP4Uncensored,
	}
	budget := ComputeMemoryBudgetForVariant(config.TargetThor, 122<<30, settings.ContextLength, settings.ModelVariant, m)
	tmrNet := opticalNetwork{Interfaces: [2]string{"mgbe0_0", "mgbe0_0"}, Master: "10.240.200.1", Rails: 4, TMRReady: true}

	composeBytes, err := BuildTP2InferenceCompose(0, tmrNet, config.TargetThor, rt, groups, "/ssd/models/qwen4-tp2", "cache-nvfp4", settings, budget)
	if err != nil {
		t.Fatalf("BuildTP2InferenceCompose(nvfp4-uncensored) failed: %v", err)
	}
	cs := string(composeBytes)
	for _, want := range []string{
		`image: local/qwen4-35b-a3b-thor:0.3.3`,
		`"--model-path","/models/nvfp4"`,
		`"--speculative-draft-model-path","/dflash2"`,
		`"/ssd/models/qwen4-tp2/model-nvfp4:/models/nvfp4:ro"`,
		`"/ssd/models/qwen4-tp2/draft:/dflash2:ro"`,
		`"/ssd/models/qwen4-tp2/adapter:/models/adapter:ro"`,
		`PYTHONPATH: "/opt/qwen4-tp2/overlay"`,
		`QWEN4_BF16_OVERLAY_DIR: "/opt/qwen4-tp2/overlay"`,
		`QWEN4_TMR_ROCE_AR: "1"`,
		`QWEN4_TMR_ROCE_AR_MAX_BYTES: "67108864"`,
		`QWEN4_THOR_DUAL_VERIFY: "1"`,
		`QWEN4_THOR_ATTN_EDIT_BASIS_PATH: "/models/adapter/qwen4-thor-attn-uc-basis.safetensors"`,
		`QWEN4_THOR_ATTN_EDIT_ALPHA: "1.42"`,
		`QWEN4_THOR_ATTN_EDIT_TAPER: "0.18"`,
		`QWEN4_THOR_DENSE_PRECISION_MODE: "fp8_no_gdn_in"`,
		`QWEN4_THOR_LMHEAD_LORA_PATH: "/models/adapter/qwen4-thor-lmhead-multilingual.safetensors"`,
		`SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH: "0"`,
		`SGLANG_OPT_DFLASH_COMMIT_METADATA: "0"`,
		`SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY: "0"`,
		`TRTLLM_ENABLE_PDL: "0"`,
	} {
		if !strings.Contains(cs, want) {
			t.Fatalf("nvfp4-uncensored compose missing %q:\n%s", want, cs)
		}
	}
	if strings.Contains(cs, `--limit-mm-data-per-request`) {
		t.Fatalf("nvfp4-uncensored compose must not cap multimodal images with --limit-mm-data-per-request:\n%s", cs)
	}
	if strings.Contains(cs, `hot131k.json`) {
		t.Fatalf("nvfp4-uncensored compose must not reference BF16 hot131k.json:\n%s", cs)
	}

	ep := extractTP2Entrypoint(t, cs)
	if strings.Contains(ep[2], "$") {
		t.Fatalf("nvfp4 overlay loader must not contain '$'")
	}
	if len(ep[2]) >= 120*1024 {
		t.Fatalf("nvfp4 overlay loader script too large: %d bytes", len(ep[2]))
	}

	outDir := t.TempDir()
	cmd := exec.Command("python3", "-c", ep[2], "true")
	cmd.Env = append(os.Environ(), "QWEN4_BF16_OVERLAY_DIR="+outDir)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("nvfp4 overlay loader failed: %v\n%s", err, string(out))
	}

	embeddedSC, err := overlayassets.Files.ReadFile("sitecustomize_nvfp4_tp2.py")
	if err != nil {
		t.Fatalf("read embedded sitecustomize_nvfp4_tp2.py: %v", err)
	}
	embeddedGuard, err := overlayassets.Files.ReadFile("qwen4_think_guard.py")
	if err != nil {
		t.Fatalf("read embedded qwen4_think_guard.py: %v", err)
	}
	embeddedPy, err := overlayassets.Files.ReadFile("tmr_ar.py")
	if err != nil {
		t.Fatalf("read embedded tmr_ar.py: %v", err)
	}
	embeddedSO, err := overlayassets.Files.ReadFile("tmr_bf16_allreduce.so")
	if err != nil {
		t.Fatalf("read embedded tmr_bf16_allreduce.so: %v", err)
	}
	for name, want := range map[string][]byte{
		"sitecustomize.py":      embeddedSC,
		"qwen4_think_guard.py":  embeddedGuard,
		"tmr_ar.py":             embeddedPy,
		"tmr_bf16_allreduce.so": embeddedSO,
	} {
		got, err := os.ReadFile(filepath.Join(outDir, name))
		if err != nil {
			t.Fatalf("read extracted %s: %v", name, err)
		}
		if sha256.Sum256(got) != sha256.Sum256(want) {
			t.Fatalf("extracted %s sha256 mismatch", name)
		}
	}

	// Execute real Python behavioral test of TP=2 sharded lm_head LoRA slicing, scaling, delegation, and bounds guards.
	pyTest := `
import importlib.util, os, sys, types

class _FakeTensor:
    def __init__(self, rows, dtype="bf16", device="cuda:0", cols=None):
        self.rows = [list(r) for r in rows]
        self.dtype = dtype
        self.device = device
        self._cols = cols if cols is not None else (len(self.rows[0]) if self.rows else 0)
    @property
    def shape(self):
        return (len(self.rows), self._cols)
    def to(self, device=None, dtype=None):
        return _FakeTensor(self.rows, dtype=dtype or self.dtype, device=device or self.device, cols=self._cols)
    def float(self):
        return _FakeTensor([[float(x) for x in r] for r in self.rows], dtype="fp32", device=self.device, cols=self._cols)
    def __getitem__(self, s):
        return _FakeTensor(self.rows[s], dtype=self.dtype, device=self.device, cols=self._cols)
    def __add__(self, other):
        return _FakeTensor([[a + b for a, b in zip(r1, r2)] for r1, r2 in zip(self.rows, other.rows)], dtype=self.dtype, device=self.device, cols=self._cols)
    def mul_(self, scalar):
        self.rows = [[x * scalar for x in r] for r in self.rows]
        return self
    def copy_(self, other):
        # copy into self's backing rows slice via parent reference if slice, handled by _SliceView below
        for i in range(len(self.rows)):
            self.rows[i][:] = other.rows[i]
        return self

class _WeightTensor(_FakeTensor):
    def __getitem__(self, s):
        view = _FakeTensor([], dtype=self.dtype, device=self.device, cols=self._cols)
        view.rows = self.rows[s]
        return view

fake_torch = types.ModuleType("torch")
fake_torch.float32 = "fp32"
def _matmul(b, a):
    out = []
    for br in b.rows:
        row = []
        for c in range(len(a.rows[0])):
            row.append(sum(br[k] * a.rows[k][c] for k in range(len(br))))
        out.append(row)
    return _FakeTensor(out, dtype="fp32", device=b.device)
fake_torch.matmul = _matmul
sys.modules["torch"] = fake_torch

lora_a_data = _FakeTensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
lora_b_data = _FakeTensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]])

class _FakeSafeOpen:
    def __init__(self, path, framework="pt", device="cpu"):
        self.path = path
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def keys(self):
        return ["model.lm_head.lora_A.weight", "model.lm_head.lora_B.weight"]
    def get_tensor(self, k):
        return lora_a_data if "lora_A" in k else lora_b_data

fake_st = types.ModuleType("safetensors")
fake_st.safe_open = _FakeSafeOpen
sys.modules["safetensors"] = fake_st

orig_calls = []
fake_nvfp4 = types.ModuleType("nvfp4_dense")
fake_nvfp4._log = lambda msg: None
fake_nvfp4._float_env = lambda k, d: float(os.environ.get(k, str(d)))
def _orig_merge(lm_head):
    orig_calls.append(lm_head)
    return True
fake_nvfp4._maybe_merge_lmhead_lora = _orig_merge
sys.modules["nvfp4_dense"] = fake_nvfp4

os.environ["QWEN4_TMR_ROCE_AR"] = "0"
os.environ["QWEN4_THOR_SHARDED_VERIFY"] = "0"
os.environ["QWEN4_THOR_SHARDED_DRAFT"] = "0"
lora_file = os.path.join(os.environ["QWEN4_BF16_OVERLAY_DIR"], "dummy_lora.safetensors")
open(lora_file, "wb").write(b"ok")
os.environ["QWEN4_THOR_LMHEAD_LORA_PATH"] = lora_file
os.environ["QWEN4_THOR_LMHEAD_LORA_SCALE"] = "0.5"

sc_path = os.path.join(os.environ["QWEN4_BF16_OVERLAY_DIR"], "sitecustomize.py")
spec = importlib.util.spec_from_file_location("_test_sc", sc_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

# 1. TP=1 delegates to original merge function
lm1 = types.SimpleNamespace(tp_size=1, weight=types.SimpleNamespace(data=_WeightTensor([[0.0, 0.0, 0.0]])))
assert fake_nvfp4._maybe_merge_lmhead_lora(lm1) is True
assert len(orig_calls) == 1

# 2. TP=2 rank 0 merges rows [0:3] with scale=0.5 and leaves padding row [3] untouched
w0 = _WeightTensor([[10.0, 10.0, 10.0] for _ in range(4)])
lm_r0 = types.SimpleNamespace(
    tp_size=2,
    weight=types.SimpleNamespace(data=w0),
    shard_indices=types.SimpleNamespace(org_vocab_start_index=0, num_org_elements=3),
)
assert fake_nvfp4._maybe_merge_lmhead_lora(lm_r0) is True
# row0 delta = 0.5*([1,0]@A) = [0.5, 1.0, 1.5], row1 = [2.0, 2.5, 3.0], row2 = [2.5, 3.5, 4.5]
assert w0.rows[0] == [10.5, 11.0, 11.5], w0.rows[0]
assert w0.rows[1] == [12.0, 12.5, 13.0], w0.rows[1]
assert w0.rows[2] == [12.5, 13.5, 14.5], w0.rows[2]
assert w0.rows[3] == [10.0, 10.0, 10.0], w0.rows[3]

# 3. TP=2 rank 1 merges rows [3:6] with scale=0.5
w1 = _WeightTensor([[0.0, 0.0, 0.0] for _ in range(3)])
lm_r1 = types.SimpleNamespace(
    tp_size=2,
    weight=types.SimpleNamespace(data=w1),
    shard_indices=types.SimpleNamespace(org_vocab_start_index=3, num_org_elements=3),
)
assert fake_nvfp4._maybe_merge_lmhead_lora(lm_r1) is True
assert w1.rows[0] == [1.0, 2.0, 3.0], w1.rows[0]
assert w1.rows[1] == [4.0, 5.0, 6.0], w1.rows[1]
assert w1.rows[2] == [5.0, 7.0, 9.0], w1.rows[2]

# 4. Out-of-bounds, zero, and negative shard sizes raise ValueError
for bad_start, bad_num in ((4, 4), (-1, 2), (1, 0), (1, -1)):
    w_bad = _WeightTensor([[0.0, 0.0, 0.0] for _ in range(4)])
    lm_bad = types.SimpleNamespace(
        tp_size=2,
        weight=types.SimpleNamespace(data=w_bad),
        shard_indices=types.SimpleNamespace(org_vocab_start_index=bad_start, num_org_elements=bad_num),
    )
    try:
        fake_nvfp4._maybe_merge_lmhead_lora(lm_bad)
        raise AssertionError(f"expected ValueError for shard start={bad_start} num={bad_num}")
    except ValueError as exc:
        assert "shard bounds invalid" in str(exc), f"unexpected error: {exc}"
`
	pyCmd := exec.Command("python3", "-c", pyTest)
	pyCmd.Env = append(os.Environ(), "QWEN4_BF16_OVERLAY_DIR="+outDir)
	if out, err := pyCmd.CombinedOutput(); err != nil {
		t.Fatalf("sitecustomize_nvfp4_tp2.py TP=2 LoRA behavioral test failed: %v\n%s", err, string(out))
	}

	// Verify all 4 MetaPathFinders (lazy nvfp4_dense, TMR AR/AG, ShardedVerify + ShardedDraft chaining on logits_processor) fire together.
	pyFindersTest := `
import importlib.util, os, sys, tempfile, types

with tempfile.TemporaryDirectory() as tmp:
    def write_mod(rel, src):
        full = os.path.join(tmp, rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as f:
            f.write(src)

    for pkg in (
        "sglang/__init__.py",
        "sglang/srt/__init__.py",
        "sglang/srt/distributed/__init__.py",
        "sglang/srt/layers/__init__.py",
        "sglang/srt/speculative/__init__.py",
    ):
        write_mod(pkg, "")

    write_mod("nvfp4_dense.py", "def _log(m): pass\ndef _float_env(k, d): return float(d)\ndef _maybe_merge_lmhead_lora(lm): return True\n")
    write_mod("sglang/srt/runtime_context.py", "import types\ndef get_spec(): return types.SimpleNamespace(speculative_eagle_topk=1, speculative_use_rejection_sampling=False)\n")
    write_mod("sglang/srt/distributed/parallel_state.py", "class GroupCoordinator:\n    def all_reduce(self, x): return x\n    def _all_gather_into_tensor(self, o, x): pass\ndef get_tensor_model_parallel_group(): return None\n")
    write_mod("sglang/srt/layers/logits_processor.py", "def _runtime_optimized_vocab_shards_enabled(): return False\nclass LogitsProcessor:\n    def _get_logits(self, *a, **k): return None\n")
    write_mod("sglang/srt/speculative/eagle_worker_common.py", "_SHARDED_VERIFY_TARGET_MODEL_CLASSES = frozenset()\n")
    write_mod("sglang/srt/speculative/eagle_draft_extend_cuda_graph_runner.py", "class EAGLEDraftExtendCudaGraphRunner:\n    def execute(self, fb, si): return None\n")
    write_mod("sglang/srt/speculative/eagle_megakernel.py", "class EagleDraftRuntime:\n    def extend_tokens(self, *, runner, batch, stock, active=True): return (None, None, None)\n")
    write_mod("sglang/srt/speculative/dflash_worker_v2.py", """class DFlashWorkerV2:
    def __init__(self):
        self.device = "cuda:0"
        self._thor_dual_has_prev = False
        self._thor_dual_ema = 3.6
        self._thor_dual_prev_w = 8
        self._thor_dual_prev_bs = 1
        self._thor_dual_cap_hits = 0
        self._thor_dual_stats_cpu = [0, 0, 0]
        self._thor_force_w8 = False
        self.seen_force_w8 = []
    def forward_batch_generation(self, batch, on_publish=None, grammar_barrier=None, pp_proxy_tensors=None):
        self.seen_force_w8.append(self._thor_force_w8)
        self._thor_dual_has_prev = True
        return "ok"
DFlashWorkerV2.forward_batch_generation._thor_dual_verify = True
class _DflashDraftSampler:
    def __init__(self, *, weight, block_size, num_org, org_vocab_start, max_bs, tp_group=None):
        self.weight = weight
        self.block_size = block_size
        self.num_org = num_org
        self.org_vocab_start = org_vocab_start
        self.tp_group = tp_group
        self.tp_size = tp_group.world_size if tp_group else 1
        self.out = [0] * (max_bs * (block_size - 1))
    def __call__(self, hidden_states, input_ids=None):
        return None
""")

    events = []
    class _FakeEvent:
        def record(self, stream): events.append(("record", stream))
        def synchronize(self): events.append(("sync",))
    class _FakeBuf:
        def __init__(self, shape, dtype="i32", device="cuda:0"):
            self.shape = tuple(shape)
            self.dtype = dtype
            self.device = device
    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"
    fake_torch.float32 = "fp32"
    fake_torch.int32 = "i32"
    fake_torch.int64 = "i64"
    fake_torch.empty = lambda shape, dtype=None, device=None: _FakeBuf(shape, dtype=dtype, device=device)
    fake_torch.cuda = types.SimpleNamespace(Event=_FakeEvent, current_stream=lambda dev=None: "stream0")
    fake_torch.compiler = types.SimpleNamespace(is_compiling=lambda: False)
    sys.modules["torch"] = fake_torch

    sys.path.insert(0, tmp)
    os.environ["QWEN4_TMR_ROCE_AR"] = "1"
    os.environ["QWEN4_TMR_ROCE_AR_MAX_BYTES"] = "67108864"
    os.environ["QWEN4_TMR_SLOT_BYTES"] = "8388608"
    os.environ["QWEN4_THOR_DUAL_VERIFY"] = "1"
    os.environ["QWEN4_THOR_SHARDED_VERIFY"] = "1"
    os.environ["QWEN4_THOR_SHARDED_DRAFT"] = "1"

    sc_path = os.path.join(os.environ["QWEN4_BF16_OVERLAY_DIR"], "sitecustomize.py")
    spec = importlib.util.spec_from_file_location("_test_sc_finders", sc_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    import nvfp4_dense
    import sglang.srt.distributed.parallel_state as ps
    import sglang.srt.layers.logits_processor as lp
    import sglang.srt.speculative.eagle_worker_common as ewc
    import sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner as runner
    import sglang.srt.speculative.eagle_megakernel as mk
    import sglang.srt.speculative.dflash_worker_v2 as dw

    assert getattr(nvfp4_dense._maybe_merge_lmhead_lora, "_tp2_patched", False)
    assert getattr(ps.GroupCoordinator.all_reduce, "_tmr_roce_patched", False)
    assert lp._runtime_optimized_vocab_shards_enabled() is True
    assert getattr(lp.LogitsProcessor._get_logits, "_sharded_draft_patched", False)
    assert "Qwen4ExpForConditionalGeneration" in ewc._SHARDED_VERIFY_TARGET_MODEL_CLASSES
    assert getattr(runner.EAGLEDraftExtendCudaGraphRunner.execute, "_sharded_draft_patched", False)
    assert getattr(mk.EagleDraftRuntime.extend_tokens, "_sharded_draft_patched", False)
    assert getattr(dw.DFlashWorkerV2.forward_batch_generation, "_tp2_dual_sync_patched", False)
    assert getattr(dw._DflashDraftSampler.__call__, "_tp2_packed_ag_patched", False)

    # Verify Dual-Verify CUDA event sync runs between consecutive decode steps
    worker = dw.DFlashWorkerV2()
    worker.forward_batch_generation(None)
    assert events == [("record", "stream0")], events
    worker.forward_batch_generation(None)
    assert events == [("record", "stream0"), ("sync",), ("record", "stream0")], events

    # Verify TP=2 Dual-Verify low-BS threshold + hysteresis tuning (high_bs=6, low_down=2.2, low_up=2.5)
    for bs, ema, prev_w, want_force in (
        (1, 3.1, 8, True),   # low-BS moderate accept keeps W=8 on TP=2
        (1, 1.8, 8, False),  # low-BS poor accept (<2.2) drops to W=4
        (1, 2.3, 4, False),  # hysteresis keeps W=4 until ema >= 2.5
        (1, 2.6, 4, True),   # hysteresis exits W=4 back to W=8
        (8, 3.8, 8, False),  # high-BS (>=6) delegates to upstream threshold
    ):
        w_chk = dw.DFlashWorkerV2()
        w_chk._thor_dual_has_prev = False
        w_chk._thor_dual_ema = ema
        w_chk._thor_dual_prev_w = prev_w
        b_chk = types.SimpleNamespace(batch_size=lambda _bs=bs: _bs)
        w_chk.forward_batch_generation(b_chk)
        assert w_chk.seen_force_w8[-1] is want_force, (bs, ema, prev_w, w_chk.seen_force_w8[-1], want_force)

    # Verify TMR AllReduce allows 32 MiB prefill tensors while AllGather clamps to 8 MiB slot_bytes
    tmr_calls = []
    class _FakeTmrState:
        rank = 0
        slot_bytes = 8388608
        def all_reduce(self, x):
            tmr_calls.append(("ar", x.numel() * x.element_size()))
            return x
        def all_gather_into_tensor(self, o, x):
            tmr_calls.append(("ag", x.numel() * x.element_size()))
    sys.modules["tmr_ar"] = types.SimpleNamespace(get_or_init=lambda g: _FakeTmrState())
    class _FakeGroup(ps.GroupCoordinator):
        world_size = 2
        rank_in_group = 0
        unique_name = "tp"
        device_group = "pg"
    grp = _FakeGroup()
    class _Tensor:
        def __init__(self, nbytes):
            self._n = nbytes // 2
        is_cuda = True
        dtype = "bf16"
        def numel(self): return self._n
        def element_size(self): return 2
        def is_contiguous(self): return True
    grp.all_reduce(_Tensor(33554432))
    assert tmr_calls == [("ar", 33554432)], tmr_calls
    grp._all_gather_into_tensor(_Tensor(16777216), _Tensor(8388608))
    assert tmr_calls == [("ar", 33554432), ("ag", 8388608)], tmr_calls
    # >8 MiB all_gather must NOT hit tmr_ar (would raise ValueError) and must delegate safely
    grp._all_gather_into_tensor(_Tensor(33554432), _Tensor(16777216))
    assert tmr_calls == [("ar", 33554432), ("ag", 8388608)], tmr_calls
`
	pyFindersCmd := exec.Command("python3", "-c", pyFindersTest)
	pyFindersCmd.Env = append(os.Environ(), "QWEN4_BF16_OVERLAY_DIR="+outDir)
	if out, err := pyFindersCmd.CombinedOutput(); err != nil {
		t.Fatalf("sitecustomize_nvfp4_tp2.py MetaPathFinder chaining test failed: %v\n%s", err, string(out))
	}
}

func TestTP2BF16UncensoredComposeAndOverlayExtraction(t *testing.T) {
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 not available in test environment")
	}
	m, err := LoadManifests()
	if err != nil {
		t.Fatalf("LoadManifests: %v", err)
	}
	rt, ok := m.RuntimeTargetForTargetAndVariant(config.TargetThor, config.VariantBF16Uncensored)
	if !ok {
		t.Fatalf("missing runtime target for %s", config.VariantBF16Uncensored)
	}
	groups := m.GroupsForTargetAndVariant(config.TargetThor, config.VariantBF16Uncensored)
	settings := deploymentSettings{
		ContextLength: config.BF16MaxContextLength,
		Concurrency:   config.MaxConcurrency,
		ModelProvider: "modelscope",
		ModelVariant:  config.VariantBF16Uncensored,
	}
	budget := ComputeMemoryBudgetForVariant(config.TargetThor, 122<<30, settings.ContextLength, settings.ModelVariant, m)
	tmrNet := opticalNetwork{Interfaces: [2]string{"mgbe0_0", "mgbe0_0"}, Master: "10.240.200.1", Rails: 4, TMRReady: true}

	composeBytes, err := BuildTP2InferenceCompose(0, tmrNet, config.TargetThor, rt, groups, "/ssd/models/qwen4-tp2", "cache-bf16", settings, budget)
	if err != nil {
		t.Fatalf("BuildTP2InferenceCompose(bf16-uncensored) failed: %v", err)
	}
	cs := string(composeBytes)
	for _, want := range []string{
		`image: local/qwen4-35b-a3b-bf16-thor:0.1.3`,
		`"--model-path","/model"`,
		`"--speculative-draft-model-path","/dflash2"`,
		`"/ssd/models/qwen4-tp2/model:/model:ro"`,
		`"/ssd/models/qwen4-tp2/draft:/dflash2:ro"`,
		`"/ssd/models/qwen4-tp2/adapter:/models/adapter:ro"`,
		`PYTHONPATH: "/opt/qwen4-bf16/overlay"`,
		`QWEN4_BF16_OVERLAY_DIR: "/opt/qwen4-bf16/overlay"`,
		`QWEN4_THOR_DFLASH_HOT_VOCAB: "/opt/qwen4-bf16/hot131k.json"`,
		`QWEN4_THOR_UC_MODE: "static"`,
		`QWEN4_THOR_ATTN_EDIT_BASIS_PATH: "/models/adapter/qwen4-thor-attn-uc-basis.safetensors"`,
		`QWEN4_THOR_ATTN_EDIT_ALPHA: "1.42"`,
		`QWEN4_THOR_ATTN_EDIT_TAPER: "0.18"`,
		`QWEN4_THOR_LMHEAD_LORA_PATH: "/models/adapter/qwen4-thor-lmhead-multilingual.safetensors"`,
		`QWEN4_THOR_NVFP4_DENSE: "0"`,
		`SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH: "0"`,
		`TRTLLM_ENABLE_PDL: "0"`,
	} {
		if !strings.Contains(cs, want) {
			t.Fatalf("bf16-uncensored compose missing %q:\n%s", want, cs)
		}
	}
	if strings.Contains(cs, `--limit-mm-data-per-request`) {
		t.Fatalf("bf16-uncensored compose must not include --limit-mm-data-per-request:\n%s", cs)
	}
	ep := extractTP2Entrypoint(t, cs)
	if strings.Contains(ep[2], "$") {
		t.Fatalf("bf16-uncensored overlay loader must not contain '$'")
	}
	if len(ep[2]) >= 120*1024 {
		t.Fatalf("bf16-uncensored overlay loader script too large: %d bytes", len(ep[2]))
	}
}
