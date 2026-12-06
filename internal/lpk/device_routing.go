package lpk

import (
	"fmt"
	"strings"

	"qwen4-bf16-deployer/internal/config"
)

const (
	// Minimum physical RAM threshold for full-precision BF16 Qwen4-35B-A3B (~105.9 GiB weights; requires 128GB Thor T5000).
	MinSupportedTotalMemoryBytes = 112 << 30
)

func IsSupportedHardwareModel(model, platform string) bool {
	m := strings.ToLower(strings.TrimSpace(model + " " + platform))
	if strings.Contains(m, "thor") || strings.Contains(m, "t5000") {
		if strings.Contains(m, "t4000") || strings.Contains(m, "64gb") {
			return false
		}
		return true
	}
	return false
}

func ClassifyDeviceTarget(dev HostDevice) (string, error) {
	m := strings.ToLower(strings.TrimSpace(dev.Model + " " + dev.Platform))
	l4t := normalizeL4TVersion(dev.L4TVersion)

	if strings.Contains(m, "thor") || strings.Contains(m, "t5000") {
		if strings.Contains(m, "t4000") || strings.Contains(m, "64gb") {
			return "", fmt.Errorf("设备型号 %q 内存不足以运行满血 BF16 权重，仅支持 128GB AGX Thor (T5000)", dev.Model)
		}
		if l4t == "" || strings.HasPrefix(l4t, "38.4.") || strings.HasPrefix(l4t, "39.") {
			return config.TargetThor, nil
		}
		return "", fmt.Errorf("Thor 设备系统版本 %q 不受支持，仅支持 JetPack 7.1 (L4T 38.4.x) 与 JetPack 7.2+ (L4T 39.x)", dev.L4TVersion)
	}

	return "", fmt.Errorf("算力舱型号 %q 不受支持，Qwen4-35B-A3B 满血 BF16 仅支持 128GB AGX Thor (T5000)", dev.Model)
}

func normalizeL4TVersion(raw string) string {
	v := strings.TrimSpace(strings.ToLower(raw))
	v = strings.TrimPrefix(v, "l4t")
	v = strings.TrimPrefix(v, "r")
	return strings.TrimSpace(v)
}
