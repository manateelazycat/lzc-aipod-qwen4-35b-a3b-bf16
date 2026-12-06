package lpk

import (
	"encoding/json"
	"testing"

	"qwen4-bf16-deployer/internal/config"
)

func TestHostDeviceFlexiblePlatformUnmarshal(t *testing.T) {
	rawObj := `{"serialNumber":"1420225016421","name":"orin-jp6","model":"NVIDIA Jetson AGX Orin","l4tVersion":"36.4.3","platform":{"arch":"agxorin","jetpackVersion":"6.2.1","jetpackMajor":6,"jetpackMinor":2,"target":"agxorin-jp6"},"ip":"192.168.1.224","online":true}`
	var d1 HostDevice
	if err := json.Unmarshal([]byte(rawObj), &d1); err != nil {
		t.Fatalf("object platform unmarshal failed: %v", err)
	}
	if d1.Platform != "agxorin-jp6" {
		t.Fatalf("expected agxorin-jp6, got %q", d1.Platform)
	}
	if _, err := ClassifyDeviceTarget(d1); err == nil {
		t.Fatalf("expected Orin to be rejected for full-precision BF16")
	}

	rawStr := `{"serialNumber":"1422326009786","name":"thor-2","model":"NVIDIA Jetson AGX Thor","l4tVersion":"39.2.0","platform":"thor-jp7","ip":"192.168.1.141","online":true}`
	var d2 HostDevice
	if err := json.Unmarshal([]byte(rawStr), &d2); err != nil {
		t.Fatalf("string platform unmarshal failed: %v", err)
	}
	if d2.Platform != "thor-jp7" {
		t.Fatalf("expected thor-jp7, got %q", d2.Platform)
	}
	if target, err := ClassifyDeviceTarget(d2); err != nil || target != config.TargetThor {
		t.Fatalf("unexpected classify: target=%q err=%v", target, err)
	}
}

func TestClassifyDeviceTarget(t *testing.T) {
	tests := []struct {
		name    string
		dev     HostDevice
		want    string
		wantErr bool
	}{
		{
			name: "thor jp7.2",
			dev:  HostDevice{SerialNumber: "s1", Model: "NVIDIA Jetson AGX Thor Developer Kit", L4TVersion: "39.2.0"},
			want: config.TargetThor,
		},
		{
			name: "thor jp7.1 t5000",
			dev:  HostDevice{SerialNumber: "s1b", Model: "AGX Thor T5000", L4TVersion: "38.4.0"},
			want: config.TargetThor,
		},
		{
			name:    "thor jp7.1 t4000 rejected",
			dev:     HostDevice{SerialNumber: "s2", Model: "AGX Thor T4000", L4TVersion: "38.4.0"},
			wantErr: true,
		},
		{
			name:    "orin jp7 rejected",
			dev:     HostDevice{SerialNumber: "s3", Model: "NVIDIA Jetson AGX Orin", L4TVersion: "39.2.1"},
			wantErr: true,
		},
		{
			name:    "orin jp6 rejected",
			dev:     HostDevice{SerialNumber: "s4", Model: "NVIDIA Jetson AGX Orin", L4TVersion: "36.4.3"},
			wantErr: true,
		},
		{
			name:    "unknown x86 rejected",
			dev:     HostDevice{SerialNumber: "s7", Model: "Generic x86_64"},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ClassifyDeviceTarget(tc.dev)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got target %q", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got != tc.want {
				t.Fatalf("got %q, want %q", got, tc.want)
			}
		})
	}
}

func TestMemoryBudgetAndCapacity(t *testing.T) {
	smallBudget := ComputeMemoryBudget(config.TargetThor, 64<<30, 65536, nil)
	if !smallBudget.TotalCapacityTooSmall {
		t.Fatal("expected 64 GiB device to be rejected for total capacity")
	}

	thorBudget := ComputeMemoryBudget(config.TargetThor, 122<<30, 65536, nil)
	if thorBudget.TotalCapacityTooSmall {
		t.Fatalf("expected Thor 122GB 64K to fit, got: %s", thorBudget.CapacityError)
	}
}
