package config

const (
	PackageID            = "cloud.lazycat.aipod.qwen4-35b-a3b-bf16"
	Version              = "0.1.1"
	PublicServiceName    = "Qwen 4 35B A3B TP2"
	PublicModelID        = "qwen4-35b-a3b-bf16"
	DefaultServiceName   = "qwen4-35b-a3b-bf16"
	DefaultAPIPort       = 18146
	DefaultAPIKey        = "local"
	DefaultPort          = 8080
	DefaultBackend       = "http://host.lzcapp:40794"
	DeviceModelNamespace = "qwen4-35b-a3b-bf16/models"
	ArtifactNamespace    = "cloud.lazycat.aipod.qwen4-35b-a3b-bf16/models"
	NetworkDriveDisplay  = "/AI 模型/Qwen4 35B A3B BF16/"

	TargetThor    = "thor"
	TargetOrinJP7 = "orin-jp7"
	TargetOrinJP6 = "orin-jp6"

	EngineVLLM     = "vllm"
	EngineSGLang   = "sglang"
	EngineLlamaCpp = "llamacpp"

	MinContextLength     = 16384
	MaxContextLength     = 3145728
	DefaultContextLength = 3145728
	ContextLengthStep    = 1024
	MaxConcurrency       = 4
	DefaultModelProvider = "modelscope"

	// Upstream source identity pinned to immutable commit.
	UpstreamRepository = "Qwen/Qwen4-35B-A3B"
	UpstreamRevision   = "849378c8db0d4537b7c6731738147378729d8920"
	UpstreamLicense    = "Apache-2.0"
)
